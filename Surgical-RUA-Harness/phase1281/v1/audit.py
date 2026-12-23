"""Independent CPU-only ledger and attribution checks. Old logs are read-only."""

import csv
from collections import Counter
from pathlib import Path

from .common import ROOT, P, SEEDS, require, load, lines, sha, record
from .metrics import scene, trigger, paired


def history():
    """Reconstruct first signal before linking to outcomes. Prefix lengths are never labels."""
    triggers = {
        str(n): trigger(list(lines(P / "runs" / "D" / str(n) / "interactions.jsonl")))
        for n in SEEDS
    }
    with (P / "index.csv").open(encoding="utf-8-sig") as f:
        entries = list(csv.DictReader(f))
    require(
        len(entries) == len({(r["group"], r["seed"]) for r in entries}) == 150,
        "P ledger",
    )
    ref = load(P / "review/final.json")
    require(
        ref["verified"] and sha(P / "index.csv") == ref["files"]["index.csv"],
        "old review",
    )
    rows = []
    for item in entries:
        g = item["group"]
        if g not in ("A", "D"):
            continue
        path = ROOT / item["folder"]
        seed = int(item["seed"])
        require(
            path.resolve().is_relative_to(
                (
                    ROOT / "outputs/phase12_6/v1/development/new/R1"
                    if g == "A"
                    else P / "runs" / "D"
                ).resolve()
            )
            and path.name == str(seed),
            "history path",
        )
        require(
            sha(path / "complete.json") == item["marker"]
            and item["same_guard"] == item["verified"] == "True",
            "history marker",
        )
        rows.append(scene(path, g, seed))
    a = [r for r in rows if r["group"] == "A"]
    d = [r for r in rows if r["group"] == "D"]
    h = [r for r in d if triggers[str(r["seed"])]["k"]]
    paired_ad = paired(a, d)

    def avg(k):
        return sum(r[k] for r in d) / len(d)

    limits = [r["clearance_rejections"] for r in d if r["request_limit"]]
    summary = dict(
        strict={g: sum(r["strict"] for r in rows if r["group"] == g) for g in "AD"},
        paired=paired_ad,
        triggered=len(h),
        kinds=dict(Counter(r["trigger_kind"] for r in h)),
        d_suffix_rounds=sum(r["rounds"] - r["trigger_k"] for r in h),
        d_suffix_inference_s=sum(
            sum(
                row["latency_s"]
                for row in lines(P / f"runs/D/{r['seed']}/interactions.jsonl")
                if row["round"] > r["trigger_k"]
            )
            for r in h
        ),
        d_failures=dict(Counter(r["reason"] for r in d if not r["strict"])),
        triggered_failures=sum(not r["strict"] for r in h),
        failed_reached=sum(r["reached"] and not r["strict"] for r in d),
        clearance_rejections=limits,
        clearance=avg("clearance"),
        rounds=avg("rounds"),
        total_wall_s=avg("total_wall_s"),
    )
    return dict(triggers=triggers, rows=rows, summary=summary)


def _canonical_prompt(d, group, t, charged):
    """Prove extra memory was generated from a causal projection. Peel it for D checks."""
    if group == "A":
        return d
    c = d["context_audit"]
    if group == "D" or t.k is None:
        require(
            not any(
                k in c for k in ("signals", "trigger_k", "trigger_kind", "extra_tokens")
            ),
            "unexpected signal",
        )
        return d
    delta = t.render(group, 240 - charged, 257 - d["round"], compact=True)
    require(
        c["trigger_k"] == t.k
        and c["trigger_kind"] == t.kind
        and c["signals"] == t.snapshot(),
        "signal drift",
    )
    require(
        c["extra_tokens"] == c["feedback_tokens"] - c["progress_tokens"] > 0,
        "added cost",
    )
    msgs = d["messages"].copy()
    require(
        len(c["notes"]) == 3
        and c["notes"][-1] == delta
        and msgs[2]["content"].endswith("\n" + delta),
        "note drift",
    )
    require("\n" not in delta, "multiline")
    msgs[2] = dict(msgs[2], content=msgs[2]["content"].removesuffix("\n" + delta))
    return dict(d, messages=msgs, context_audit=dict(c, notes=c["notes"][:2]))


def audit_case(path, group, k=0):
    from phase128.v1.audit import decode, check_prompt, _pair, clean_text
    from phase128.v1.baseline import signature
    from phase128.v1.memory import Progress
    from rua_agent.tool_executor import ToolExecutor
    from trajectory_collection.trajectory_schema import public
    from .signals import Tracker

    p = Path(path)
    m = load(p / "metrics.json")
    seed = m["seed"]
    legacy = m["group"] == "R1" and group == "A"
    ref = record(seed)
    require(
        group in ("A", "D", "D1", "D2") and (not k or group in ("D1", "D2", "D")), "arm"
    )
    require(
        ref["initial"] == load(p / "initial.json")
        and ref["scene"] == load(p / "scenario.yaml"),
        "reset",
    )
    row = scene(p, group, seed, k)
    score = load(p / "score.json")
    clean = load(p / "cleanup.json")
    require(
        all(m[field] == val for field, val in score.items())
        and not clean["after"]["pump"]
        and m["watchdog_calls"] == [x["name"] for x in clean["actions"]],
        "cleanup changed score",
    )
    replay = load(p / "replay.json")
    safety = load(p / "safety.json")
    require(
        replay["verified"]
        and replay["same_guard"]
        and replay["calls"] == m["tool_calls"]
        and safety["clock_ok"]
        and replay["substeps"]
        == safety["states"]
        == safety["expected"] + sum(e["kind"] == "rollback" for e in safety["events"]),
        "replay",
    )
    require(
        not m["flags"].get("live_contact")
        and not m["hidden_oracle_target"]
        and not row["collision"],
        "unsafe contact or oracle",
    )
    trace = list(lines(p / "trajectory.jsonl"))
    ev = list(lines(p / "evaluation.jsonl"))
    post = list(lines(p / "post.jsonl"))
    atoms = list(lines(p / "interactions.jsonl"))
    ds = atoms if legacy else list(lines(p / "decisions.jsonl"))
    require(
        len(trace) == len(ev) == len(post) == m["tool_calls"]
        and 1 <= len(ds) == m["model_rounds"] <= 256,
        "length",
    )
    n = charged = invalid = errors = 0
    time = 0.0
    photos = []
    history = []
    cycles = []
    progress = Progress() if group != "A" else None
    track = Tracker()

    def invoke(name, args, _):
        item = trace[n]
        require(
            item["step_id"] == n + 1
            and item["scenario_seed"] == seed
            and item["tool_call"] == dict(name=name, arguments=args),
            "step",
        )
        raw = {
            key: v
            for key, v in item["tool_response"].items()
            if key not in ("rgb_path", "depth_path", "mask_path")
        }
        require(public(raw) == raw, "non-public reply")
        return raw

    ex = ToolExecutor(invoke)
    for i, (d, a) in enumerate(zip(ds, atoms, strict=True), 1):
        require(
            i == d["round"] == a["round"]
            and d["start_s"] == time
            and d["frame_before"] == ex.observation.frame,
            "boundary",
        )
        require(d["stop"] == (m["reason"] if i == len(ds) else None), "stop")
        if group in ("D1", "D2"):
            require(
                bool(d.get("replayed_prefix")) == (i <= k)
                and (i > k or d["latency_s"] == 0.0),
                "duplicate prefix generation",
            )
        cmd = d["command"]
        cost = int(bool(cmd and not cmd.get("finish")))
        require(
            not d.get("composite")
            and decode(d["output"]) == cmd
            and public(d["feedback"]) == d["feedback"],
            "decision",
        )
        require(
            all(
                d[x] == a[x]
                for x in (
                    "image",
                    "command",
                    "feedback",
                    "executed",
                    "frame_before",
                    "frame_after",
                    "start_s",
                    "end_s",
                    "output",
                    "messages",
                    "latency_s",
                    "context_audit",
                    "stop",
                    "step",
                )
            ),
            "atom",
        )
        if not legacy:
            require(
                d["group"] in ((group, "D") if i <= k else (group,))
                and d["seed"] == seed
                and a["source"] == "model"
                and a["decision_id"] == d["decision_id"] == i
                and a["substep_index"] == 1
                and a["step_id"] == a["step"]
                and a["requests_before"] == d["requests_before"] == charged
                and a["charged"] == cost
                and a["requests_after"] == d["requests_after"] == charged + cost,
                "billing",
            )
        clean_text(d["messages"], seed)
        original = _canonical_prompt(d, group, track, charged)
        check_prompt(
            original,
            seed,
            "A" if group == "A" else "D",
            history,
            photos,
            None,
            progress,
        )
        charged += cost
        require(charged <= 240 and time <= a["end_s"] <= 75.0000001, "budget")
        if cost:
            reply, _, sent = ex.execute(cmd, i)
            require(sent == a["executed"] and reply == a["feedback"], "atom execution")
        else:
            require(not a["executed"], "non-tool executed")
        valid = bool((not cost and d["feedback"].get("finished")) or a["executed"])
        if not legacy:
            require(
                d["valid"] == valid
                and d["step_ids"] == ([a["step"]] if a["executed"] else []),
                "validity",
            )
        if a["executed"]:
            step, e, q = trace[n], ev[n], post[n]
            n += 1
            require(
                a["step"] == n == e["step_id"]
                and a["start_s"] == step["sim_time"]
                and a["end_s"] == step["end_time"] == e["sim_time"] == q["sim_s"],
                "clock",
            )
            require(
                e["suction_ml"] == q["sucked"]
                and e["remaining_ml"] == q["remaining"]
                and not e["oracle_decision"],
                "telemetry",
            )
            require(a["image"] == step["tool_response"].get("rgb_path"), "frame source")
        else:
            require(
                a["step"] is None and a["end_s"] == time and not a["image"],
                "unsent change",
            )
        if a["image"]:
            require(
                a["image"] == f"rgb/{len(photos) + 1:06d}.png"
                and (p / a["image"]).is_file(),
                "frame path",
            )
            photos.append(a["image"])
        require(a["frame_after"] == ex.observation.frame, "stale")
        time = a["end_s"]
        history.append(_pair(d, False))
        if progress:
            pub = {
                x: a[x]
                for x in (
                    "decision_id",
                    "substep_index",
                    "step_id",
                    "command",
                    "feedback",
                    "executed",
                    "frame_before",
                    "frame_after",
                    "start_s",
                    "end_s",
                )
            }
            progress.update_progress(
                pub,
                dict(
                    remaining_rounds=256 - i,
                    remaining_requests=240 - charged,
                    remaining_sim_s=round(max(75 - time, 0), 7),
                ),
            )
            track.update(pub, terminal=bool(a["stop"]))
        invalid = 0 if valid else invalid + 1
        errors += int(not valid)
        cycles.append(signature([cmd, d["feedback"], d["start_s"], time]))
        period = next(
            (
                j
                for j in range(1, 9)
                if i >= 4 * j and cycles[-4 * j :] == cycles[-j:] * 4
            ),
            0,
        )
        require(d["repeated_period"] == period, "cycle")
        if d["stop"] not in (
            "model_completed",
            "model_unable",
            "time_limit",
            "safety_stop",
        ):
            expected = (
                "invalid_decisions"
                if invalid >= 3
                else "repeated_without_change"
                if period
                else "request_limit"
                if charged >= 240
                else "round_limit"
                if i >= 256
                else None
            )
            require(expected == d["stop"], "termination priority")
    if progress:
        require(
            (row["trigger_k"], row["trigger_kind"]) == (track.k, track.kind),
            "online signal mismatch",
        )
    require(
        n == len(trace) and m["invalid"] == errors and m["requests"] == charged,
        "counter",
    )
    require(
        m["model_finish"]
        == (ds[-1]["command"] if ds[-1]["feedback"].get("finished") else None),
        "finish",
    )
    return dict(
        verified=True,
        same_guard=True,
        ok=True,
        group=group,
        seed=seed,
        k=k,
        row=row,
        frames=len(photos),
        requests=charged,
        max_input=max(d["output"]["input_tokens"] for d in ds),
        executed=n,
        rounds=len(ds),
        strict=row["strict"],
    )
