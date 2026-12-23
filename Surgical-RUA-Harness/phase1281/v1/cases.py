"""Post-hoc fork analysis. Never imported by policy or used to choose actions."""

from collections import defaultdict
from itertools import combinations
from statistics import mean, median

from .common import P, OUT, load, lines, sig, require
from .metrics import tool, refused

FOCUS = {12630014: "同帧定位循环", 12630015: "低清除率", 12630019: "高清除率未收尾"}
ORDER = {"branch": ("D", "D1", "D2"), "fresh": ("A", "D", "D1", "D2")}
OUTCOME = {
    "model_completed": "声明完成",
    "model_unable": "报告无法完成",
    "request_limit": "请求耗尽",
    "repeated_without_change": "重复循环",
    "safety_stop": "保护停机",
    "invalid_decisions": "无效决策",
    "round_limit": "轮数耗尽",
    "time_limit": "时间耗尽",
}
RESULT = {
    "both": "均严格完成",
    "neither": "均未严格完成",
    "lost": "丢失成功",
    "gained": "新增成功",
}


def _action(a):
    # Report explanations may vary without a new physical action or status.
    if a is None:
        return "no_decision"
    c = a["command"]
    if c and c.get("finish"):
        return ("finish", c["status"])
    return c


def _brief(a):
    if a is None:
        return "无后续决策"
    return tool(a) or (a["command"] or {}).get("status", "无效输出")


def _public(a):
    if a is None:
        return None
    return {
        k: a[k]
        for k in (
            "round",
            "command",
            "feedback",
            "executed",
            "frame_before",
            "frame_after",
            "image",
            "start_s",
            "end_s",
        )
    }


def _view(a, checksums):
    msgs = a["messages"]
    header = 3 if a["round"] > 1 else 2
    hist = msgs[header:]
    refs = [
        part["image"]
        for m in msgs
        if isinstance(m["content"], list)
        for part in m["content"]
        if part["type"] == "image"
    ]
    rgb = [checksums[r] for r in refs]
    meta = a["context_audit"]
    # Tool names, pair hashes, image identity and order reflect retained messages,
    # not merely the names of messages the cropper reports having removed.
    names = []
    for m in hist:
        if m["role"] == "tool":
            names.append(m["name"])
        if m["role"] == "user":
            names.append("invalid")
    return dict(
        prompt=sig([msgs, rgb]),
        history=sig([hist, rgb]),
        tokens=a["output"]["input_tokens"],
        header=msgs[header - 1]["content"],
        notes=meta.get("notes", []),
        extra_tokens=meta.get("extra_tokens", 0),
        retained=names,
        images=refs,
        image_sha256=rgb,
        removed=meta.get("removed_turns", []),
        remaining_requests=240 - a["requests_before"],
        remaining_rounds=257 - a["round"],
    )


def _read(stage, r):
    g, n, k = r["group"], r["seed"], r["k"]
    path = (P / "runs" if stage == "branch" and g == "D" else OUT / stage) / g / str(n)
    checksums = load(path / "complete.json")["files"]
    ds = list(lines(path / "decisions.jsonl"))
    post = list(lines(path / "post.jsonl"))
    initial = load(path / "initial.json")
    require(len(ds) == r["rounds"] and len(post) == r["executed"], "incomplete source")
    pivot = ds[k - 1]["requests_after"] if k else 0
    cut = next((post[x["step"] - 1] for x in reversed(ds[:k]) if x["executed"]), None)
    require(
        abs((cut["sucked"] if cut else 0.0) / initial["initial_ml"] - r["at_clearance"])
        < 1e-10,
        "pivot",
    )
    home = not cut or cut["tcp"][2] >= initial["home_z"] - 0.00015
    meta = ds[k]["context_audit"]
    pub = meta.get("progress") or {}
    gaps = [
        name
        for name, ok in zip(
            ("关泵", "撤离", "复查"), (r["at_off"], r["at_retreat"], r["at_review"])
        )
        if not ok
    ]
    evidence = r["review"] and r["active_off"] and r["retreat"]
    events = []
    for i, d in enumerate(ds, 1):
        reasons = []
        if d["executed"]:
            t = d["step"] - 1
            now = post[t]
            prev = post[t - 1] if t else {}
            gain = now["sucked"] - prev.get("sucked", 0.0)
            if now["pump"] != prev.get("pump", False):
                reasons.append("开泵" if now["pump"] else "关泵")
            if gain > 1e-10:
                reasons.append("新增吸走量")
            if tool(d) == "retreat" and d["feedback"].get("ok"):
                reasons.append("撤离")
            if tool(d) == "detect_blood" and d["feedback"].get("ok"):
                reasons.append("检测")
        else:
            gain = 0.0
        if refused(d):
            reasons.append("拒绝")
        if i == r["first_motion_round"]:
            reasons.append("首次有效任务运动")
        if i == r["post90_round"]:
            reasons.append("首次达90%")
        if i == r["trigger_k"]:
            reasons.append("触发")
        if i == r["rounds"]:
            reasons.append("停止")
        if i > k and reasons:
            events.append(
                dict(
                    round=i,
                    kind=reasons,
                    command=d["command"],
                    error=d["feedback"].get("error"),
                    frame=d["frame_after"],
                    gain_ml=gain,
                    stop=d["stop"],
                )
            )
    group = dict(
        group=g,
        strict=r["strict"],
        reason=r["reason"],
        clearance=r["clearance"],
        k=k,
        requests_used=pivot,
        at_home=home,
        at_progress_retreat=pub.get("retreated"),
        missing_fields=gaps,
        at_review=r["at_review"],
        evidence=evidence,
        reopened=any("开泵" in e["kind"] for e in events),
        missing=bool(gaps),
        filled=bool(gaps and evidence),
        missing_home=not home,
        restored_home=not home and r["home"],
        motion=r["first_motion_round"] is not None,
        gain=r["first_gain_round"] is not None,
        first_gain_round=r["first_gain_round"],
        first_motion_round=r["first_motion_round"],
        suffix_rounds=r["suffix_rounds"],
        suffix_gain_ml=r["suffix_gain_ml"],
        suffix_gain_pp=r["suffix_gain_ratio"] * 100,
        limit=r["request_limit"],
        loop=r["repeated"],
        wrong=r["wrong"],
        claim=r["claim"],
        evidence_gap=r["evidence_gap"],
        safety_stop=r["safety_stop"],
        suffix_rejections=r["suffix_rejections"],
        suffix_repeat_rounds=r["suffix_repeat_rounds"],
        trigger_k=r["trigger_k"],
        trigger_kind=r["trigger_kind"],
    )
    group["renewed"] = group["reopened"] and evidence
    group["text"] = _explain(group)
    return dict(
        ds=ds, events=events, view=[_view(d, checksums) for d in ds], group=group
    )


def _explain(g):
    notes = []
    if g["motion"]:
        notes.append(f"第{g['first_motion_round']}轮首次有效运动")
    if g["gain"]:
        notes.append(
            f"第{g['first_gain_round']}轮起新增吸走{g['suffix_gain_ml']:.5f} mL"
        )
    else:
        notes.append("未再吸到血" if g["k"] else "未吸到血")
    if g["suffix_rejections"]:
        notes.append(f"运动被拒{g['suffix_rejections']}次")
    if g["suffix_repeat_rounds"]:
        notes.append(f"同帧定位重复{g['suffix_repeat_rounds']}轮")
    if g["restored_home"]:
        notes.append("回到安全高度")
    if g["renewed"] and g["k"]:
        notes.append("再次开泵后补齐三项证据")
    elif not g["evidence"]:
        notes.append("末泵段证据不齐")
    end = (
        "严格完成"
        if g["strict"]
        else "误报完成"
        if g["wrong"]
        else "缺证完成"
        if g["evidence_gap"]
        else OUTCOME.get(g["reason"], g["reason"])
    )
    notes.append(f"用{g['suffix_rounds']}轮{end}，最终清除{100 * g['clearance']:.2f}%")
    return "，".join(notes) + "。"


def _compare(left, right, k):
    """Separate messages, retained history, action semantics and final status."""
    a, b = left["group"], right["group"]
    g, h = a["group"], b["group"]
    n = min(len(left["ds"]), len(right["ds"]))
    different = [
        i + 1
        for i, (x, y) in enumerate(zip(left["ds"], right["ds"]))
        if _action(x) != _action(y)
    ]
    f = (
        different[0]
        if different
        else (n + 1 if len(left["ds"]) != len(right["ds"]) else None)
    )
    matched = f if f and f <= n else n
    pairs = list(zip(left["view"], right["view"]))
    changes = [
        j + 1
        for j, (x, y) in enumerate(pairs[:matched])
        if x["history"] != y["history"]
    ]
    contexts = [
        j + 1 for j, (x, y) in enumerate(pairs[:matched]) if x["prompt"] != y["prompt"]
    ]
    context = {}
    for j in sorted(
        {
            r
            for r in (
                f,
                k + 1,
                changes[0] if changes else None,
                contexts[0] if contexts else None,
            )
            if r and r <= n
        }
    ):
        context[str(j)] = {g: left["view"][j - 1], h: right["view"][j - 1]}
    # At first divergence retain preceding full public response and exact actions.
    prior, actions, events = {}, {}, {}
    if f:
        for arm, src in ((g, left), (h, right)):
            prior[arm] = _public(src["ds"][f - 2]) if f > 1 else None
            actions[arm] = _public(src["ds"][f - 1]) if f <= len(src["ds"]) else None
            events[arm] = [x for x in src["events"] if x["round"] >= f]
    label = ["neither", "gained", "lost", "both"][
        int(a["strict"]) * 2 + int(b["strict"])
    ]
    desc = f"{g}→{h}，{RESULT[label]}。"
    if f:
        x, y = _brief(actions[g]), _brief(actions[h])
        desc += (
            f"第{f}轮" + (f"均为{x}，参数不同" if x == y else f"由{x}变为{y}") + "。"
        )
    else:
        desc += "动作及终止状态一致。"
    if changes:
        desc += f"至首次动作分歧或共同末轮，历史内容有{len(changes)}轮不同，始于第{changes[0]}轮。"
    return dict(
        before=g,
        after=h,
        result=label,
        first_round=f,
        first_prompt_round=contexts[0] if contexts else None,
        first_history_round=changes[0] if changes else None,
        history_changes=len(changes),
        history_rounds=changes,
        matched_through=matched,
        prior=prior,
        context=context,
        actions=actions,
        events=events,
        text=desc,
    )


def _summary(stage, n, arms):
    ref = arms.get("D", next(iter(arms.values())))
    k = ref["k"]
    require(
        all(
            x["k"] == k
            and x["state"] == ref["state"]
            and abs(x["at_clearance"] - ref["at_clearance"]) < 1e-9
            for x in arms.values()
        ),
        "mismatched comparison",
    )
    loaded = {g: _read(stage, arms[g]) for g in ORDER[stage] if g in arms}
    groups = {g: y["group"] for g, y in loaded.items()}
    pairs = [_compare(loaded[g], loaded[h], k) for g, h in combinations(loaded, 2)]
    title = FOCUS.get(n) if stage == "branch" else None
    trigger = None
    if k:
        d = loaded.get("D", next(iter(loaded.values())))["ds"]
        trigger = _public(d[k - 1])
        trigger["period"] = (
            int(ref["trigger_kind"][1:])
            if ref["trigger_kind"].startswith("L")
            else None
        )
        text = f"第{k}轮触发{ref['trigger_kind']}，已清除{100 * ref['at_clearance']:.2f}%。"
        if trigger["period"]:
            p = trigger["period"]
            seq = [x["command"]["arguments"]["target_id"] for x in d[k - p : k]]
            trigger["targets"] = seq
            text += f"帧{trigger['frame_after']}上{p}次定位序列已连续重复两遍。"
        if not groups.get("D", next(iter(groups.values())))["at_home"]:
            text += "此时末端尚未回到要求高度。"
    else:
        text = f"新场景 {n} 从初态生成。"
    text += " ".join(f"{g} {a['text']}" for g, a in groups.items())
    return dict(
        seed=n,
        category=ref["category"],
        k=k,
        trigger=trigger,
        at90=ref["at90"] if k else None,
        at_clearance=ref["at_clearance"] if k else None,
        original_strict=arms.get("D", {}).get("strict"),
        focus=title,
        text=text,
        groups=groups,
        pairs=pairs,
    )


def _strata(items):
    bins = defaultdict(list)
    for case in items:
        if case["original_strict"] is None:
            continue
        for group, arm in case["groups"].items():
            bins[(case["at90"], case["original_strict"], group)].append(
                (case["seed"], arm)
            )
    rows = []
    for (at, ok, g), entries in sorted(bins.items()):
        seeds = [n for n, _ in entries]
        arms = [y for _, y in entries]
        counts = {
            field: sum(y[field] for y in arms)
            for field in (
                "motion",
                "gain",
                "strict",
                "missing",
                "filled",
                "evidence",
                "missing_home",
                "restored_home",
                "reopened",
                "renewed",
                "limit",
                "loop",
                "claim",
                "wrong",
                "evidence_gap",
                "safety_stop",
            )
        }
        rows.append(
            dict(
                at90=at,
                original_strict=ok,
                group=g,
                n=len(entries),
                seeds=seeds,
                **counts,
                mean_gain_ml=mean(x["suffix_gain_ml"] for x in arms),
                mean_gain_pp=mean(x["suffix_gain_pp"] for x in arms),
                median_suffix_rounds=median(x["suffix_rounds"] for x in arms),
            )
        )
    return rows


def build(summary):
    """Comparisons are per scene. No missing counterpart is treated as a failure."""
    result = {}
    for stage, arms in ORDER.items():
        groups = defaultdict(dict)
        for r in summary.get(stage, ()):
            group, n = r["group"], r["seed"]
            require(
                group in arms and group not in groups[n],
                "unexpected or duplicate record",
            )
            groups[n][group] = r
        result[stage] = [
            _summary(stage, n, by_group) for n, by_group in sorted(groups.items())
        ]
    result["strata"] = _strata(result["branch"])
    result["notes"] = [
        "分支按第 k 轮反馈返回之后的真实清除率分层，结果标签来自历史 D 终态。增量从第 k+1 轮计，所有真值仅用于离线评价。",
        "有效运动要求绝对或相对任务运动成功且实际累计路径增加超过 1e−10 m。有效吸引要求单步新增吸走量超过 1e−10 mL。",
        "三项证据按原评分时序统计主动关泵、开泵后成功撤离、末段关泵后新帧复查。历史上已撤离仍可能再次进入工作区，当前高度与过往撤离证据分列。时序证据齐全也不保证物理达标或正式结束。",
        "动作比较采用解析后的工具名称及完整参数，结束仅比较状态。历史差异只统计至首次动作分歧当轮或共同末轮，比较保留的历史调用、反馈和实际 RGB 文件指纹。记忆文字与历史裁剪同时变化时只能评价整套输入的效果。",
        "同帧定位重复按满足周期判据的决策轮计，窗口可重叠。后续关键事件只用于追踪可核验的执行结果，不能据此确定生成决策的原因。",
    ]
    return result
