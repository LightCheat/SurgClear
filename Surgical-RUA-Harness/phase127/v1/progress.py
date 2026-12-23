"""Offline event replay. No timing samples are supplied by the task plan."""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from statistics import fmean, median

from .contracts import Event, KINDS, SCHEMA_VERSION

_METHOD = (
    "串行基线：按阶段、组、拆分取最近 10 个正时长 start_case→done 的中位数，"
    "不足 3 个改用截至当时全局最近 10 个，仍少于 3 个则未知。"
    "只计首个有配对起点的成功任务，不采缓存、提交补记、重试中断或孤立完成。"
    "在途任务按中位数减已耗时，若已达到中位数则该组剩余未知。事件内实际发生的加载、回放和提交计入；"
    "任务间空隙、未来重试与最终收尾不另估。按计划余量预测，未观测的缓存可能高估耗时。"
)
_SCOPE = ("start", "complete", "release_after_commit", "independent_load",
          "panel_complete", "model_ready")
_DONE = ("done", "cache_hit", "commit")
_DIMS = ("stage", "group", "split", "task_id")


def _timestamp(value):
    if type(value) not in (int, float) or not 0 <= value <= 1e100:
        raise ValueError("时间必须是有效秒数")
    return value


def _key(row):
    parts = tuple(row.get(k) for k in _DIMS)
    if not all(isinstance(k, str) and k for k in parts):
        raise ValueError("任务标识缺失")
    return parts


def _normalize(row, t) -> Event | None:
    """Translate native 12.5, synthetic 12.6, or canonical rows."""
    kind = row.get("event")
    kind = {"dev_start": "start_case", "dev_done": "done"}.get(kind, kind)
    if "time" in row and row.get("stage") != "main":
        return None
    if kind not in KINDS:
        raise ValueError("未知事件类型")
    attempt = row.get("attempt", 1)
    if type(attempt) is not int or attempt < 1:
        raise ValueError("尝试号无效")
    if "time" in row:
        source, stage, split = "12.5", "main", "main"
        task_id = row.get("seed")
        group = f"{row['model']}/{row['arm']}" if row.get("model") and row.get("arm") else ""
    else:
        source = row.get("source", "synthetic-12.6" if "utc_s" in row else "standard")
        stage = row.get("stage") or row.get("phase") or row.get("task") or "dev"
        group, split = row.get("group", ""), row.get("split", "")
        task_id = row.get("task_id", row.get("n", row.get("seed")))
        args = row.get("args")
        if not group and kind == "release_after_commit" and isinstance(args, list) and args:
            group = args[0]
    if not all(isinstance(k, str) for k in (source, stage, group, split)):
        raise ValueError("来源或分组无效")
    if kind in _SCOPE:
        task_id = "@scope"
    elif type(task_id) not in (int, str) or not group or not split or not str(task_id):
        raise ValueError("缺少分组、拆分或任务标识")
    return Event(source=source, stage=stage, group=group, split=split, task_id=str(task_id),
                 event=kind, time_s=t, attempt=attempt)


def _timeline(events, cutoff, issues):
    batch = []
    for i, row in enumerate(events, 1):
        try:
            t = _timestamp(row.get("time", row.get("utc_s", row.get("time_s"))))
            if cutoff is not None and t > cutoff:
                continue
            event = _normalize(row, t)
            if event is not None:
                batch.append((event, "attempt" in row))
        except (ValueError, TypeError) as exc:
            issues.append(f"事件 {i} 排除：{exc}")
    # Resolve equal timestamps in lifecycle order. Ties across tasks have no duration.
    priority = {"start": 0, "start_case": 1, "complete": 4, "panel_complete": 4,
                "release_after_commit": 3}
    batch.sort(key=lambda pair: (pair[0]["time_s"], priority.get(pair[0]["event"], 2)))
    # Native retries lack attempt numbers. Increment once per distinct start
    # without overriding an explicit older attempt on a delayed completion.
    attempts, last_start = Counter(), {}
    for event, explicit in batch:
        if event["event"] not in _SCOPE:
            key = _key(event)
            if explicit:
                attempts[key] = max(attempts[key], event["attempt"])
            else:
                if event["event"] == "start_case" and last_start.get(key) != event["time_s"]:
                    attempts[key] += 1
                    last_start[key] = event["time_s"]
                event["attempt"] = max(1, attempts[key])
        yield event


@dataclass
class _Task:
    state: str = "pending"
    attempt: int = 0
    started: float | None = None
    cached: bool = False
    evidence: str | None = None
    failures: int = 0

    def apply(self, event, issues):
        """Return a duration only for the first successful, paired attempt."""
        t, number, kind = event["time_s"], event["attempt"], event["event"]
        if self.state == "done":
            issues.append(f"{_key(event)} 已完成，忽略重复或冲突的 {kind}")
            return None
        if number < self.attempt:
            issues.append(f"{_key(event)} 忽略过期尝试 {number}")
            return None
        if kind == "start_case" and number == self.attempt and self.state == "running":
            issues.append(f"{_key(event)} 忽略同次重复开始")
            return None
        if number > self.attempt:
            self.started = None
        self.attempt = number
        self.evidence = kind
        if kind == "start_case":
            self.state, self.started = "running", t
        elif kind in _DONE:
            self.state, self.cached = "done", kind == "cache_hit"
            if kind == "done":
                if self.started is not None and t > self.started:
                    return t - self.started
                issues.append(f"{_key(event)} 无有效配对时长，不用于预测")
        else:
            self.state = kind
            self.started = None
            self.failures += int(kind == "failed")
        return None


def _counts(tasks, known):
    counts = Counter(task.state for task in tasks)
    total = len(tasks) if known else None
    return dict(total=total, done=counts["done"], running=counts["running"],
                pending=counts["pending"] if known else None, failed=counts["failed"],
                skipped=counts["skipped"], unknown=counts["unknown"],
                cached=sum(task.cached for task in tasks),
                committed=sum(task.evidence == "commit" for task in tasks),
                attempts=sum(task.attempt for task in tasks),
                failed_attempts=sum(task.failures for task in tasks),
                fraction=counts["done"]/total if total else None)


class _Ledger:
    def __init__(self, plan, issues):
        self.known = plan is not None
        self.tasks = {}
        self.issues = issues
        for row in plan or []:
            key = _key(row)
            if key in self.tasks:
                raise ValueError("重复的计划标识")
            self.tasks[key] = _Task()
        self.seen = set()
        self.markers = []
        self.samples = []
        self.by_group = defaultdict(list)
        self.finished = 0

    def observe(self, event):
        kind = event["event"]
        identity = tuple(event.values())
        if identity in self.seen:
            self.issues.append(f"忽略重复事件 {kind} @ {event['time_s']}")
            return
        self.seen.add(identity)
        if kind in _SCOPE:
            self.markers.append(event)
            if kind in ("release_after_commit", "panel_complete", "complete"):
                for (stage, group, split, _), task in self.tasks.items():
                    if stage != event["stage"] or (event["group"] and event["group"] != group):
                        continue
                    if event["split"] and event["split"] != split:
                        continue
                    if task.state == "running" or (kind != "release_after_commit" and task.state == "pending"):
                        task.state, task.started = "unknown", None
            return
        key = _key(event)
        if key not in self.tasks and self.known:
            self.issues.append(f"计划外任务 {key}，排除")
            return
        task = self.tasks.setdefault(key, _Task())
        previous = task.state
        duration = task.apply(event, self.issues)
        if task.state == "done" and previous != "done":
            self.finished += 1
        if duration is not None:
            self.samples.append(duration)
            self.by_group[key[:3]].append(duration)

    def snapshot(self, cutoff):
        """Only state at or before cutoff is available to this estimator."""
        stats = _counts(self.tasks.values(), self.known)
        bins = defaultdict(dict)
        for key, task in self.tasks.items():
            bins[key[:3]][key[3]] = task
        groups = []
        for dims, tasks in sorted(bins.items()):
            group = dict(zip(_DIMS[:3], dims))
            group.update(_counts(tasks.values(), self.known))
            times = self.by_group[dims][-10:]
            source = "group"
            if len(times) < 3:
                times, source = self.samples[-10:], "global"
            seconds = median(times) if len(times) >= 3 else None
            reason, eta = None, None
            if not self.known:
                reason = "任务总量未知"
            elif group["unknown"] or group["failed"] or group["skipped"]:
                reason = "存在缺失明细、失败或跳过，剩余工作未知"
            elif group["total"] == group["done"]:
                eta = 0.0
            elif seconds is None:
                reason = "完整任务样本不足 3 个"
            else:
                residuals = [seconds - (cutoff - task.started)
                             for task in tasks.values() if task.state == "running"]
                if any(t <= 0 for t in residuals):
                    reason = "在途耗时已达到历史中位数，剩余未知"
                else:
                    eta = seconds * group["pending"] + sum(residuals)
            group.update(eta_s=eta, eta_reason=reason, samples=len(times),
                         sample_source=source, median_s=seconds,
                         tasks=[dict(task_id=k, state=v.state, attempt=v.attempt, evidence=v.evidence)
                                for k, v in sorted(tasks.items())])
            groups.append(group)
        reason = next((g["eta_reason"] for g in groups if g["eta_reason"]), None)
        if not self.known or not self.tasks:
            reason = "无计划或空计划"
        eta = None if reason else math.fsum(g["eta_s"] for g in groups)
        return dict(schema_version=SCHEMA_VERSION, as_of_s=cutoff, **stats,
                    eta_s=eta, eta_reason=reason, samples=len(self.samples),
                    groups=groups, markers=list(self.markers), issues=list(self.issues),
                    method=_METHOD,
                    limits="完成数是可见证据下界，running 仅指最近有起点但尚无终态。进程回收、加载、组完成不补计逐场完成。samples 为全部可用配对数，分组列出估计窗口和来源。")


def summarize(events, plan, as_of_s):
    """Summarize the inclusive prefix by event timestamp."""
    cutoff = _timestamp(as_of_s)
    ledger = _Ledger(plan, [])
    for event in _timeline(events, cutoff, ledger.issues):
        ledger.observe(event)
    return ledger.snapshot(cutoff)


def backtest(events, plan):
    """Take predictions at crossings, and attach the held-out outcome only afterwards."""
    ledger = _Ledger(plan, [])
    total = len(ledger.tasks)
    thresholds = (0.25, 0.50, 0.75, 0.90)
    points = []
    end, last_done = None, None
    if total:
        ordered = _timeline(events, None, ledger.issues)
        for t, batch in groupby(ordered, key=lambda e: e["time_s"]):
            old_count = ledger.finished
            for event in batch:
                ledger.observe(event)
                if event["event"] == "complete" and event["stage"] == "main":
                    end = t
            if ledger.finished > old_count:
                last_done = t
            while len(points) < len(thresholds):
                target = thresholds[len(points)]
                if ledger.finished < math.ceil(target * total):
                    break
                current = ledger.snapshot(t)
                points.append(dict(fraction=target, as_of_s=t, predicted_s=current["eta_s"],
                                   samples=current["samples"]))
                if current["eta_reason"]:
                    ledger.issues.append(f"{target:.0%} {current['eta_reason']}")
    if not total or ledger.finished != total:
        end = None
        ledger.issues.append("无完整计划或逐场完成证据，实际剩余未知")
    elif end is None or end < last_done:
        end = last_done
        ledger.issues.append("缺少有效 complete，终点退回最后一条任务完成证据")
    errors = []
    for point in points:
        actual = end - point["as_of_s"] if end is not None else None
        predicted = point["predicted_s"]
        error = None
        if actual is not None and predicted is not None:
            error = abs(predicted - actual)
            errors.append(error)
        point.update(actual_s=actual, abs_error_s=error)
    if not errors:
        ledger.issues.append("无可配对的预测及实际值，MAE 未知")
    return dict(schema_version=SCHEMA_VERSION, points=points,
                mae_s=fmean(errors) if errors else None, valid_predictions=len(errors),
                method=_METHOD, issues=ledger.issues)
