"""Offline event accounting. No access to the controller or policy objects."""

import itertools
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from trajectory_collection.trajectory_schema import load
from trajectory_collection.trajectory_schema import rows as read_lines

EPS = 1e-10
THRESHOLD = 0.90
QUERIES = ("check_collision", "get_tcp_pose", "check_motion_status")
COMPOSITES = (
    "observe_and_detect",
    "move_and_report",
    "suction_for_duration",
    "retreat_and_verify",
)
LANDMARKS = ("post90", "post_gain", "post_pump")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _tool(x):
    return (x["command"] or {}).get("name")


def _valid(x, name):
    return _tool(x) == name and x["executed"] and x["feedback"].get("ok", True)


def _model(x):
    return x.get("source", "model") == "model"


def _review(atoms, after, model_only=False):
    """Require a new successful capture and same-frame detection past atom index after."""
    if after is None:
        return False
    seen = set()
    for x in atoms[after + 1 :]:
        if model_only and not _model(x):
            continue
        if _valid(x, "observe_scene") and x["image"]:
            seen.add((x["frame_after"], x["end_s"]))
        if (
            _valid(x, "detect_blood")
            and x["frame_before"] == x["frame_after"] == x["feedback"].get("frame_id")
            and (x["frame_after"], x["start_s"]) in seen
        ):
            return True
    return False


def _suffix(atoms, decisions, gain, index):
    """Charge subsequent substeps but never part of the pivot generation."""
    if index is None:
        return dict.fromkeys(
            (
                "round",
                "substep",
                "step",
                "rounds",
                "executed",
                "inference_s",
                "gain_ml",
                "gain_steps",
                "review",
                "retreat",
                "queries",
            )
        )
    pivot = atoms[index]
    r = pivot["round"]
    tail = [a for a in atoms[index + 1 :] if a["executed"]]
    return {
        "round": r,
        "substep": pivot.get("substep_index", 1),
        "step": pivot["step"],
        "rounds": len(decisions) - r,
        "executed": len(tail),
        "inference_s": sum(x["latency_s"] for x in decisions[r:]),
        "gain_ml": sum(gain[index + 1 :]),
        "gain_steps": sum(g > EPS for g in gain[index + 1 :]),
        "review": _review(atoms, index),
        "retreat": any(_valid(x, "retreat") for x in tail),
        "queries": sum(_tool(x) in QUERIES for x in tail),
    }


def derive(atoms, decisions, post, initial, m):
    """Join public and private streams strictly by sent step. Inputs remain unchanged."""
    on = False
    sucked = 0.0
    first90 = last_gain = start = end = None
    gain = []
    calls = 0
    retreats = []
    emergency = any(
        (d.get("composite") or {}).get("emergency", False) for d in decisions
    )
    contacts = 0
    for k, x in enumerate(atoms):
        new = 0.0
        if x["executed"]:
            calls += 1
            require(x["step"] == calls, "atom step")
            t = post[calls - 1]
            new = t["sucked"] - sucked
            require(new >= -EPS, "negative intake")
            if new > EPS:
                last_gain = k
            if first90 is None and t["sucked"] / initial["initial_ml"] >= THRESHOLD:
                first90 = k
            if not on and t["pump"]:
                require(_valid(x, "set_suction"), "uncommanded pump")
                start, end = k, None
            if on and not t["pump"]:
                end = k
            if _valid(x, "retreat"):
                retreats.append(k)
            contacts += int(t["collision"]["collision"])
            on, sucked = t["pump"], t["sucked"]
            emergency |= x.get("source") == "emergency"
        gain.append(new)
    require(calls == len(post) == m["tool_calls"], "sent count")
    pre = m["before_cleanup"]
    require(
        not post or pre == post[-1], "pre-cleanup score must match final policy atom"
    )
    clearance = sucked / initial["initial_ml"]
    require(abs(clearance - m["clearance_ratio"]) < EPS, "clearance")
    balance = initial["initial_ml"] - sucked - m["remaining_ml"] - m["overflow_ml"]
    home = pre["tcp"][2] >= initial["home_z"] - 0.00015
    off = not on
    safe = bool(home and off and not pre["collision"]["unsafe"])
    legacy = bool(
        first90 is not None
        and abs(balance) < 1e-8
        and safe
        and not m["safety_stopped"]
        and not contacts
        and not m["flags"].get("execution")
        and m["reason"] != "safety_stop"
    )
    require(legacy == m["success"], "independent physical score")
    active_off = bool(
        end is not None
        and any(
            _valid(atoms[end], n)
            for n in ("set_suction", "set_suction_level", "retreat")
        )
        and atoms[end].get("source") != "emergency"
        and not emergency
    )
    active_retreat = bool(start is not None and any(k > start for k in retreats))
    review = _review(atoms, end)
    model_review = _review(atoms, end, True)
    model_off = active_off and _model(atoms[end])
    model_retreat = bool(
        start is not None and any(k > start and _model(atoms[k]) for k in retreats)
    )
    finish = decisions[-1]
    status = (
        (finish["command"] or {}).get("status")
        if finish["feedback"].get("finished")
        else None
    )
    claim, unable = status == "completed", status == "unable"
    require(
        claim == m["explicit_complete"]
        and (status is not None) == bool(m["model_finish"]),
        "finish mismatch",
    )
    forced = bool(m["watchdog_calls"]) or emergency
    stopped = m["safety_stopped"] or bool(m["flags"].get("execution"))
    strict = bool(
        legacy and active_off and active_retreat and review and claim and not emergency
    )
    stats = {
        "reached": bool(first90 is not None),
        "legacy": legacy,
        "success": legacy and not unable,
        "strict": strict,
        "clearance": clearance,
        "removed_ml": sucked,
        "active_off": active_off,
        "retreat": active_retreat,
        "review": review,
        "model_off": model_off,
        "model_retreat": model_retreat,
        "model_review": model_review,
        "strict_single": bool(strict and model_off and model_retreat and model_review),
        "home": home,
        "off": off,
        "opened": start is not None,
        "zero": sucked == 0,
        "wrong": claim and not legacy,
        "claim": claim,
        "unable": unable,
        "missing_report": status is None,
        "safe_unable": bool(
            unable and safe and not forced and not stopped and not contacts
        ),
        "early_unable": unable and first90 is None,
        "forced": forced,
        "emergency": emergency,
        "collision": contacts,
        "safety_stop": stopped,
        "request_limit": m["reason"] == "request_limit",
    }
    for label, pivot in zip(LANDMARKS, (first90, last_gain, end)):
        stats.update(
            {
                label + "_" + k: v
                for k, v in _suffix(atoms, decisions, gain, pivot).items()
            }
        )
    return stats


def streams(folder):
    atoms = list(read_lines(folder / "interactions.jsonl"))
    ds = folder / "decisions.jsonl"
    decisions = list(read_lines(ds)) if ds.exists() else atoms
    return atoms, decisions, list(read_lines(folder / "post.jsonl"))


def scene(folder: Path, group: str, seed: int):
    p = Path(folder)
    m = load(p / "metrics.json")
    require(
        m["seed"] == seed and m["group"] in (["R1", "A"] if group == "A" else [group]),
        "trajectory identity",
    )
    a, d, t = streams(p)
    initial = load(p / "initial.json")
    out = derive(a, d, t, initial, m)
    sent = [x for x in a if x["executed"]]
    tools = Counter(_tool(x) for x in sent)
    queries = sum(tools[n] for n in QUERIES)
    requested = [x for x in d if "name" in (x["command"] or {})]
    out.update(
        group=group,
        seed=seed,
        state=m["state"],
        reason=m["reason"],
        category=m["category"],
        rounds=len(d),
        requests=m["requests"],
        executed=len(sent),
        model_requests=len(requested),
        composite_calls=sum(x.get("composite") is not None for x in requested),
        expanded=sum(
            len((x.get("composite") or {}).get("actual", ())) for x in requested
        ),
        automatic=sum(x.get("source") == "automatic" for x in a),
        invalid=m["invalid"],
        input_tokens=sum(x["output"]["input_tokens"] for x in d),
        output_tokens=sum(x["output"]["generated_tokens"] for x in d),
        inference_s=sum(x["latency_s"] for x in d),
        replay_s=load(p / "replay.json")["wall_s"],
        sim_s=m["sim_seconds"],
        total_wall_s=m["total_wall_s"],
        tcp_m=m["tcp_path_m"],
        peak_gib=m["gpu_allocated_gib"],
        queries=queries,
        query_s=sum(x["latency_s"] for x in d if _tool(x) in QUERIES and x["executed"]),
        observes=tools["observe_scene"],
        detect_after_observe=sum(
            _valid(x, "observe_scene") and _valid(y, "detect_blood")
            for x, y in itertools.pairwise(a)
        ),
        detections=tools["detect_blood"],
        **{n: tools[n] for n in QUERIES},
    )
    return out


# The denominators are scene-level. No tool or inference step is a sampling unit.
BINARY = (
    "strict",
    "strict_single",
    "legacy",
    "success",
    "reached",
    "active_off",
    "retreat",
    "review",
    "model_off",
    "model_retreat",
    "model_review",
    "opened",
    "home",
    "off",
    "zero",
    "wrong",
    "claim",
    "unable",
    "safe_unable",
    "early_unable",
    "forced",
    "emergency",
    "collision",
    "safety_stop",
    "request_limit",
    "missing_report",
)
EFFICIENCY = (
    "rounds",
    "model_requests",
    "composite_calls",
    "requests",
    "expanded",
    "executed",
    "automatic",
    "invalid",
    "input_tokens",
    "output_tokens",
    "inference_s",
    "total_wall_s",
    "replay_s",
    "sim_s",
    "tcp_m",
    "peak_gib",
    "queries",
    "query_s",
    "observes",
    "detections",
    "detect_after_observe",
    *QUERIES,
)
OUTCOMES = (
    "strict",
    "clearance",
    "rounds",
    "total_wall_s",
    "inference_s",
    "executed",
    "requests",
    "request_limit",
    "queries",
    "input_tokens",
    "output_tokens",
)
SUFFIX = tuple(
    f"{label}_{suffix}"
    for label in LANDMARKS
    for suffix in (
        "rounds",
        "executed",
        "inference_s",
        "gain_ml",
        "gain_steps",
        "retreat",
        "review",
        "queries",
    )
)
BOOT = 20000
BOOT_SEED = 12800


def _panels(rows):
    panels = {}
    for x in rows:
        g = x["group"]
        n = x["seed"]
        require(g in "ABCDE" and len(g) == 1, "unknown arm")
        item = panels.setdefault(g, {})
        require(n not in item, f"duplicate {g} {n}")
        item[n] = x
    return panels


def pairs(rows):
    panels = _panels(rows)
    base = panels.get("A", {})
    paired = []
    for g in "EBCD":
        arm = panels.get(g, {})
        for seed in sorted(base.keys() & arm.keys()):
            a, b = base[seed], arm[seed]
            require(a["state"] == b["state"], f"unequal initial states {g} {seed}")
            result = (
                ("both" if b["strict"] else "lost")
                if a["strict"]
                else ("gained" if b["strict"] else "neither")
            )
            pair = {
                "seed": seed,
                "before": "A",
                "after": g,
                "result": result,
                "both_reached": a["reached"] and b["reached"],
                "state": a["state"],
                "A_reason": a["reason"],
                "other_reason": b["reason"],
            }
            for k in OUTCOMES + SUFFIX:
                x, y = a[k], b[k]
                if k in OUTCOMES:
                    pair["A_" + k], pair["other_" + k] = x, y
                pair["delta_" + k] = None if x is None or y is None else y - x
            paired.append(pair)
    return paired


def distribution(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return {
            "n": 0,
            "total": None,
            "mean": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    z = np.asarray(valid, float)
    require(np.isfinite(z).all(), "non-finite statistic")
    median, p95 = np.quantile(z, [0.5, 0.95])
    return {
        "n": len(z),
        "total": sum(valid),
        "mean": float(z.mean()),
        "median": float(median),
        "p95": float(p95),
        "min": float(z.min()),
        "max": float(z.max()),
    }


def _stats(sample, keys):
    return {k: distribution(x[k] for x in sample) for k in keys}


def _group(sample, common):
    reached = [x for x in sample if x["reached"]]
    strict = [x for x in sample if x["strict"]]
    sent = sum(x["executed"] for x in sample)
    detections = sum(x["detections"] for x in sample)
    claims = sum(x["claim"] for x in sample)
    return {
        "n": len(sample),
        "counts": {k: sum(bool(x[k]) for x in sample) for k in BINARY},
        "reasons": dict(Counter(x["reason"] for x in sample)),
        "stats": _stats(sample, ("clearance", "removed_ml") + EFFICIENCY),
        "strict": _stats(strict, EFFICIENCY),
        "common": _stats([x for x in sample if x["seed"] in common], EFFICIENCY),
        "suffix": _stats(sample, SUFFIX),
        "suffix_reached": _stats(reached, SUFFIX),
        "query_share": sum(x["queries"] for x in sample) / sent if sent else None,
        "wrong_per_claim": sum(x["wrong"] for x in sample) / claims if claims else None,
        "observe_before_detection": sum(x["detect_after_observe"] for x in sample)
        / detections
        if detections
        else None,
    }


def intervals(rows, keys):
    """Use the same paired bootstrap draws across outcomes with matching denominator."""
    output = {}
    cache = {}
    for k in keys:
        delta = np.asarray(
            [r["delta_" + k] for r in rows if r["delta_" + k] is not None], float
        )
        n = len(delta)
        val = {"n": n, "difference": None, "ci95": None}
        if n:
            if n not in cache:
                indices = np.random.default_rng(BOOT_SEED).integers(n, size=(BOOT, n))
                cache[n] = indices
            val["difference"] = float(delta.mean())
            val["ci95"] = np.quantile(
                delta[cache[n]].mean(axis=1), [0.025, 0.975]
            ).tolist()
        output["delta_" + k] = val
    return output


def _paired(rows, panels):
    counts = Counter(x["result"] for x in rows)
    discordant = counts["gained"] + counts["lost"]
    low = min(counts["gained"], counts["lost"])
    p = min(1.0, 2.0 * sum(comb(discordant, k) for k in range(low + 1)) / 2**discordant)
    left = panels["A"]
    right = panels[rows[0]["after"]]
    matched = [r for r in rows if r["result"] == "both"]
    reached = [r for r in rows if r["both_reached"]]

    def subset(items, columns):
        seeds = [r["seed"] for r in items]
        return {
            "n": len(items),
            "seeds": seeds,
            "before": _stats([left[s] for s in seeds], columns),
            "after": _stats([right[s] for s in seeds], columns),
        }

    return dict(
        n=len(rows),
        **{name: counts[name] for name in ("both", "neither", "gained", "lost")},
        gained_seeds=[r["seed"] for r in rows if r["result"] == "gained"],
        lost_seeds=[r["seed"] for r in rows if r["result"] == "lost"],
        discordant=discordant,
        mcnemar_p=p,
        shared=dict(**subset(matched, EFFICIENCY), **intervals(matched, OUTCOMES)),
        both_reached=dict(**subset(reached, SUFFIX), **intervals(reached, SUFFIX)),
        **intervals(rows, OUTCOMES),
    )


def summarize(rows):
    """Support partial panels without imputing a missing arm as a failure."""
    rows = list(rows)
    panels = _panels(rows)
    paired = pairs(rows)
    common = sorted(
        set.intersection(
            *[{n for n, r in panels.get(g, {}).items() if r["strict"]} for g in "ABCDE"]
        )
    )
    groups = {
        g: _group(list(panel.values()), common) for g, panel in sorted(panels.items())
    }
    comparisons = {}
    for g in "EBCD":
        subset = [x for x in paired if x["after"] == g]
        if subset:
            comparisons[g + "_A"] = _paired(subset, panels)
    return {
        "groups": groups,
        "paired": comparisons,
        "common": common,
        "bootstrap": {
            "seed": BOOT_SEED,
            "samples": BOOT,
            "unit": "paired_seed",
            "confidence": 0.95,
            "method": "percentile",
            "exact": "two-sided conditional binomial on discordance",
        },
    }
