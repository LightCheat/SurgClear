"""Pure historical summaries. The path column is an identity assertion, never an input path."""
import math
import re
from collections import defaultdict
from statistics import StatisticsError, correlation, fmean, median

from .contracts import SCHEMA_VERSION

_COUNTS = ("rounds", "calls", "tokens", "generated")
_MEASURES = ("wall_s", "inference_s", "sim_s", *_COUNTS)
_NOTES = [
    "phase125/metrics.py:254–261 从单场指标提取模型轮数、工具次数、token、仿真秒和耗时。",
    "closed_loop/policy.py:157–184 在最初同步后开始计时，包括提示构建、长度检查、输入处理、生成与末次同步，命令解码在计时外。",
    "closed_loop/rollout.py:105–112,285–365 累加每轮 latency_s。轨迹墙钟还包括初始化、交互、评分、清理等。差额无法拆分为视觉、物理、工具或 I/O，推理计时也无法换算 GPU 利用率。",
    "phase125/runner.py:355–435 在轨迹外验证回放，done.replay_s 单列。事件跨度含加载、验证、提交等；sim_s 为仿真时钟。三者都不叠加到轨迹墙钟。",
    "复用 A 的轨迹耗时来自既有基线，不计为本次新运行。A 无 main 回放证据，合计回放仅含有记录的新场景。",
]
_SUGGESTIONS = [
    "在空闲机固定模型、场景、生成参数和种子，先对照原实现与分段计时版，测提示、预填充、解码、同步的每轮延迟与插桩开销，核对输出和轨迹。",
    "若提示处理占比显著，比较静态前缀预处理复用开关。要求输入 token、图像和动作一致，对比每轮时延、单场墙钟、峰值内存和成功率。",
    "若生成主导，在同模型同输入下对照解码实现，按生成长度分层比较首 token 延迟、每输出 token 耗时及端到端墙钟，并检验动作与安全指标。",
]


def _number(value, *, integer=False):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    # Even two million rows of this magnitude leave ample room for finite sums.
    if not 0 <= number <= 1e100 or (integer and not number.is_integer()):
        return None
    return int(number) if integer else number


def _key(row):
    model, arm, seed = (str(row.get(k, "")) for k in ("model", "arm", "seed"))
    if (not row.get("model") or not re.fullmatch(r"[a-zA-Z0-9_-]+", model) or arm not in ("A", "F", "T", "FT")
            or not re.fullmatch(r"0|[1-9][0-9]*", seed)):
        return None
    return model, arm, seed


def _unique(rows, label, issues):
    """Collapse identical duplicates, discard conflicting identities in full."""
    data, conflicts = {}, set()
    for line, row in enumerate(rows, 1):
        key = _key(row)
        if not key:
            issues.append(f"{label} 记录 {line} 标识无效，排除")
        elif key in data:
            if data[key] != row:
                conflicts.add(key)
            reason = "冲突，整键排除" if key in conflicts else "重复，仅计一次"
            issues.append(f"{label} 记录 {line} {key} {reason}")
        else:
            data[key] = row
    return {k: v for k, v in data.items() if k not in conflicts}


def _measure(row, field, key, issues):
    value = _number(row.get(field), integer=field in _COUNTS)
    if value is None:
        issues.append(f"{key} {field} 缺失、负数或无效，排除该指标：{str(row.get(field))[:60]}")
    return value


def _summary(rows):
    result = {"count": len(rows), "valid_counts": {}}
    for field in (*_MEASURES, "replay_s"):
        values = [r[field] for r in rows if r[field] is not None]
        result[field] = sum(values) if values else None
        result["valid_counts"][field] = len(values)
    walls = sorted(r["wall_s"] for r in rows if r["wall_s"] is not None)
    paired = [r for r in rows if r["paired"]]
    wall = math.fsum(r["wall_s"] for r in paired)
    inference = math.fsum(r["inference_s"] for r in paired)
    result.update(
        paired_count=len(paired),
        paired_wall_s=wall if paired else None,
        paired_inference_s=inference if paired else None,
        inference_ratio=inference / wall if wall else None,
        residual_s=wall - inference if paired else None,
        median_wall_s=median(walls) if walls else None,
        p95_wall_s=walls[math.ceil(len(walls) * 0.95) - 1] if walls else None,
        replay_count=result["valid_counts"]["replay_s"],
    )
    return result


def _relation(rows):
    """One vote per scene, never reconstruct rounds from scene totals."""
    points = sorted(
        tuple(r[k] / r["rounds"] for k in ("tokens", "generated", "inference_s"))
        for r in rows if r["paired"] and r["rounds"] and r["tokens"] is not None
        and r["generated"] is not None
    )

    def pearson(column):
        try:
            r = correlation([p[column] for p in points], [p[2] for p in points])
            return r if math.isfinite(r) else None
        except (StatisticsError, ArithmeticError):
            return None

    n, bands = len(points), []
    for i in range(3):
        part = points[i*n//3:(i+1)*n//3]
        if part:
            bands.append(dict(n=len(part), input_per_round=fmean(p[0] for p in part),
                              output_per_round=fmean(p[1] for p in part),
                              inference_s_per_round=fmean(p[2] for p in part)))
    return dict(n=n, input_r=pearson(0), output_r=pearson(1), bands=bands,
                method="新场景各占一票，输入、输出 token 和推理秒分别除以模型轮数；计算与每轮推理秒的 Pearson 相关，按每轮输入升序等频分三组列均值。样本不足或无变异时相关为 null。",
                limits="输出长度、模型、实验组、难度和轮数可能混杂，场景均值不能恢复逐轮分布或确定因果。")


def _span(main, count, issues):
    times = []
    for kind in ("start", "complete"):
        markers = [r for r in main if r.get("event") == kind]
        if len(markers) != 1:
            issues.append(f"main {kind} 标记数为 {len(markers)}，跨度不可判定")
            return None
        if markers[0].get("total") != count:
            issues.append(f"main {kind} 总量与新轨迹数不符")
        times.append(_number(markers[0].get("time")))
    if None in times or times[1] < times[0]:
        issues.append("main 时间无效或倒序")
        return None
    return times[1] - times[0]


def analyze(rows, events, context_rows):
    """Summarize decoded scenes, raw events and context costs without any I/O."""
    issues = []
    main = [e for e in events if e.get("stage") == "main"]
    starts = _unique([e for e in main if e.get("event") == "start_case"], "start_case", issues)
    dones = _unique([e for e in main if e.get("event") == "done"], "done", issues)
    context = _unique(context_rows, "context", issues)
    valid = {}
    for key, row in _unique(rows, "scenes", issues).items():
        model, arm, seed = key
        expected = (f"outputs/closed_loop/v0_02/main/{model}/{seed}" if arm == "A" else
                    f"outputs/phase12_5/v1/main/{model}/{arm}/{seed}")
        if row.get("path") != expected:
            issues.append(f"{key} 路径与标识冲突，排除该场景")
            continue
        item = {field: _measure(row, field, key, issues) for field in _MEASURES}
        wall, inf = item["wall_s"], item["inference_s"]
        if wall == 0:
            issues.append(f"{key} 墙钟为零，不纳入占比")
        if wall is not None and inf is not None and inf > wall:
            issues.append(f"{key} 推理 {inf} 超过墙钟 {wall}，不纳入占比及差额")
        if item["rounds"] == 0:
            issues.append(f"{key} 轮数为零，不纳入每轮关系")
        item["paired"] = wall is not None and inf is not None and 0 < wall and inf <= wall
        item["replay_s"] = None
        valid[key] = item
        if arm == "A":
            continue
        if key in context and _number(context[key].get("rounds"), integer=True) != item["rounds"]:
            issues.append(f"{key} context 轮数冲突")
        if key in dones:
            done = dones[key]
            item["replay_s"] = _measure(done, "replay_s", key, issues)
            if _number(done.get("seconds")) != wall or _number(done.get("rounds")) != item["rounds"]:
                issues.append(f"{key} done 墙钟或轮数冲突，以场景表为准")
            if key in starts:
                begin, end = _number(starts[key].get("time")), _number(done.get("time"))
                if begin is None or end is None or end < begin:
                    issues.append(f"{key} start_case/done 时间缺失或冲突")

    fresh = {k: v for k, v in valid.items() if k[1] != "A"}
    for label, data in (("start_case", starts), ("done", dones), ("context", context)):
        for key in sorted(fresh.keys() - data.keys()):
            issues.append(f"{key} 缺少 {label}")
        for key in sorted(data.keys() - fresh.keys()):
            issues.append(f"{key} 多余 {label}，未关联有效新场景")

    def grouped(dataset, columns):
        bins = defaultdict(list)
        for key, item in dataset.items():
            bins["/".join(key[i] for i in columns)].append(item)
        return {name: _summary(group) for name, group in sorted(bins.items())}

    return dict(
        schema_version=SCHEMA_VERSION, source="12.5",
        all=_summary(list(valid.values())), new=_summary(list(fresh.values())),
        reuse=_summary([v for k, v in valid.items() if k[1] == "A"]),
        by_model=grouped(valid, (0,)), by_arm=grouped(valid, (1,)),
        new_by_model=grouped(fresh, (0,)), by_model_arm=grouped(valid, (0, 1)),
        excluded=len(rows) - len(valid), ignored_events=len(events)-len(main),
        event_span_s=_span(main, len(fresh), issues), event_start_case_count=len(starts),
        event_done_count=len(dones), context_count=len(context),
        issues=issues, relation=_relation(fresh.values()),
        quantiles="单场墙钟中位数偶数取中间两项均值，P95 取升序第 ceil(0.95×n) 项。",
        missing="各项累计只纳入该项有效值，valid_counts 给出分母，无值返回 null。比例和差额只用推理与墙钟同时有效且墙钟为正、推理不超墙钟的 paired_count 条，按总和之比计算。",
        timing_notes=_NOTES.copy(), suggestions=_SUGGESTIONS.copy(),
    )
