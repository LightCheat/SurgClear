"""Offline scores on complete public logs with private telemetry joined after inference."""

import json
from collections import deque
from math import comb
from pathlib import Path

import numpy as np

from phase128.v1.metrics import scene as original, streams
from .common import load, require

MOVES = {"move_relative", "move_to_pose"}


def tool(a):
    return (a["command"] or {}).get("name")


def refused(a):
    return (
        a["executed"]
        and tool(a) in MOVES
        and a["feedback"].get("ok") is False
        and a["feedback"].get("failure_stage") in ("validation", "preflight")
    )


def labels(events):
    """Use only prior public fields. Identify every qualifying suffix including repeats."""
    recent = deque(maxlen=12)
    chain = []
    for a in events:
        recent.append(int(refused(a)))
        f = a["feedback"]
        frame = a["frame_after"]
        if (
            a["executed"]
            and tool(a) == "localize_blood"
            and f.get("ok") is True
            and frame is not None
            and a["frame_before"] == frame == f.get("frame_id")
        ):
            if chain and chain[-1][0] != frame:
                chain = []
            chain.append(
                (
                    frame,
                    json.dumps(
                        a["command"]["arguments"], sort_keys=True, ensure_ascii=False
                    ),
                )
            )
        else:
            chain = []
        period = next(
            (
                p
                for p in range(1, min(8, len(chain) // 2) + 1)
                if chain[-p:] == chain[-2 * p : -p]
            ),
            None,
        )
        yield sum(recent) >= 2, period


def trigger(events):
    for i, (recent, period) in enumerate(labels(events), 1):
        if events[i - 1].get("stop") or i >= len(events):
            break
        if recent or period:
            return dict(k=i, kind="R" if recent else "L" + str(period))
    return dict(k=None, kind=None)


def paired(before_rows, after_rows):
    before = {r["seed"]: r for r in before_rows}
    after = {r["seed"]: r for r in after_rows}
    require(
        len(before_rows) == len(before) == len(after_rows) == len(after)
        and before.keys() == after.keys(),
        "paired seeds",
    )
    keys = sorted(before)
    for n in keys:
        require(
            before[n]["state"] == after[n]["state"] and before[n]["k"] == after[n]["k"],
            "different starting state",
        )
    buckets = {k: [] for k in ("both", "neither", "gained", "lost")}
    for n in keys:
        a, b = bool(before[n]["strict"]), bool(after[n]["strict"])
        buckets[["neither", "gained", "lost", "both"][2 * int(a) + int(b)]].append(n)
    out = dict(
        n=len(keys),
        **{k: len(v) for k, v in buckets.items()},
        **{k + "_seeds": v for k, v in buckets.items()},
    )
    m = out["lost"] + out["gained"]
    out.update(
        net=out["gained"] - out["lost"],
        mcnemar_p=min(
            1.0,
            2
            * sum(comb(m, i) for i in range(min(out["lost"], out["gained"]) + 1))
            / 2**m,
        )
        if keys
        else None,
    )

    def delta(k, subset, stat=np.mean):
        if not subset:
            return dict(n=0, difference=None, ci95=None)
        vs = np.array([float(after[j][k]) - float(before[j][k]) for j in subset])
        ids = np.random.default_rng(1281).integers(0, len(vs), (20000, len(vs)))
        return dict(
            n=len(subset),
            difference=float(stat(vs)),
            ci95=np.percentile(stat(vs[ids], axis=1), [2.5, 97.5]).tolist(),
        )

    scales = (
        "strict",
        "clearance",
        "rounds",
        "suffix_rounds",
        "suffix_inference_s",
        "requests",
        "executed",
        "rejections",
    )
    # Archived full-run wall time is not an estimate of suffix wall time.
    if not any(before[n]["k"] for n in keys):
        scales += ("total_wall_s",)
    for z, subset in (
        (out, keys),
        (out.setdefault("shared", {"n": len(buckets["both"])}), buckets["both"]),
    ):
        z.update({"delta_" + k: delta(k, subset) for k in scales})
        z["delta_median_rounds"] = delta("rounds", subset, np.median)
    return out


def _independent(atoms, post, initial, result, k):
    """Scan in absolute decision order, with explicit segment resets.
    No policy, history window, or cleanup observations are used for scoring.
    """
    volume = initial["initial_ml"]
    images = {}
    opened = on = active_off = retreat = review = emergency = False
    step = contacts = 0
    removed = 0.0
    moves = []
    gains = []
    first90 = last_off = None
    pivots = {0: (0.0, False, False, False, False)}
    path = 0.0
    for i, a in enumerate(atoms, 1):
        if a["executed"]:
            q = post[step]
            step += 1
            require(a["step"] == step and a["end_s"] == q["sim_s"], "step/time")
            contacts += int(q["collision"]["collision"])
            name = tool(a)
            ok = a["feedback"].get("ok", True)
            emergency |= a.get("source") == "emergency"
            if q["pump"] and not on:
                opened = True
                retreat = active_off = review = False
                last_off = None
                images.clear()
            if on and not q["pump"]:
                active_off = bool(
                    ok and name in ("set_suction", "set_suction_level", "retreat")
                )
                last_off = i
            on = q["pump"]
            if name == "retreat" and ok and opened:
                retreat = True
            if last_off and i > last_off and ok:
                if name == "observe_scene" and a.get("image"):
                    images[a["frame_after"]] = a["end_s"]
                if name == "detect_blood":
                    fid = a["feedback"].get("frame_id")
                    if (
                        fid
                        and a["frame_before"] == a["frame_after"] == fid
                        and images.get(fid) == a["start_s"]
                    ):
                        review = True
            if name in MOVES and ok and q["path"] - path > 1e-10:
                moves.append(i)
            path = q["path"]
            prev, removed = removed, q["sucked"]
            if removed - prev > 1e-10:
                gains.append(i)
            if first90 is None and removed / volume >= 0.90:
                first90 = i
        if i == k:
            pivots[k] = (removed, opened, active_off, retreat, review)

    cut, prior, cutoff, returned, inspected = pivots[k]
    require(len(post) == step, "post count")
    pre = post[-1] if step else result["before_cleanup"]
    require(pre == result["before_cleanup"], "final state changed")
    home = pre["tcp"][2] >= initial["home_z"] - 0.00015
    safe = not (on or pre["collision"]["unsafe"] or not home)
    stop = bool(result["flags"].get("execution") or result["safety_stopped"])
    legacy = bool(
        removed / volume >= 0.90
        and abs(volume - removed - pre["remaining"] - result["overflow_ml"]) < 1e-8
        and safe
        and not contacts
        and not stop
        and result["reason"] != "safety_stop"
    )
    final = atoms[-1]
    status = (
        (final["command"] or {}).get("status")
        if final["feedback"].get("finished")
        else None
    )
    claim = status == "completed"
    unable = status == "unable"
    active_off = active_off and not emergency
    forced = bool(result["watchdog_calls"]) or emergency
    same = dict(
        legacy=legacy,
        success=legacy and not unable,
        strict=bool(claim and legacy and active_off and retreat and review),
        home=home,
        off=not on,
        review=review,
        active_off=active_off,
        retreat=retreat,
        opened=opened,
        wrong=claim and not legacy,
        claim=claim,
        unable=unable,
        forced=forced,
        emergency=emergency,
        collision=contacts,
        safety_stop=stop,
        zero=removed == 0,
        safe_unable=bool(unable and safe and not forced and not stop and not contacts),
        missing_report=status is None,
        early_unable=unable and first90 is None,
        post90_round=first90,
        post_gain_round=gains[-1] if gains else None,
        post_pump_round=last_off,
    )
    extra = dict(
        k=k,
        at90=cut / volume >= 0.9,
        at_clearance=cut / volume,
        at_opened=prior,
        at_off=cutoff,
        at_retreat=returned,
        at_review=inspected,
        evidence_gap=claim and legacy and not (active_off and retreat and review),
        suffix_gain_ml=removed - cut,
        suffix_gain_ratio=(removed - cut) / volume,
        first_gain_round=next((i for i in gains if i > k), None),
        first_motion_round=next((i for i in moves if i > k), None),
        effective_moves=len(moves),
        suffix_effective_moves=sum(i > k for i in moves),
        suffix_gains=sum(i > k for i in gains),
        repeated=result["reason"] == "repeated_without_change",
    )
    return same, extra


def scene(path, group, seed, k=0):
    p = Path(path)
    atoms, decisions, post = streams(p)
    require(0 <= k < len(atoms) == len(decisions), "bad branch")
    trig = trigger(atoms)
    require(not k or k == trig["k"], "branch did not start after first signal")
    r = original(p, group, seed)
    m = load(p / "metrics.json")
    same, extra = _independent(atoms, post, load(p / "initial.json"), m, k)
    for key, expected in same.items():
        require(expected == r[key], f"score drift {key} {expected} vs {r[key]}")
    flags = list(labels(atoms))
    r.update(
        extra,
        trigger_k=trig["k"],
        trigger_kind=trig["kind"],
        rejections=sum(refused(a) for a in atoms),
        clearance_rejections=sum(
            refused(a) and a["feedback"].get("error") == "INSUFFICIENT_CLEARANCE"
            for a in atoms
        ),
        repeat_rounds=sum(bool(period) for _, period in flags),
        repeat_cycles=sum(bool(a["repeated_period"]) for a in atoms),
        suffix_repeat_rounds=sum(bool(period) for _, period in flags[k:]),
        suffix_rejections=sum(refused(a) for a in atoms[k:]),
        suffix_rounds=len(atoms) - k,
        suffix_requests=sum(
            bool(a["command"] and not a["command"].get("finish")) for a in atoms[k:]
        ),
        suffix_executed=sum(a["executed"] for a in atoms[k:]),
        suffix_input_tokens=sum(d["output"]["input_tokens"] for d in decisions[k:]),
        suffix_output_tokens=sum(
            d["output"]["generated_tokens"] for d in decisions[k:]
        ),
        suffix_inference_s=sum(d["latency_s"] for d in decisions[k:]),
        suffix_sim_s=atoms[-1]["end_s"] - atoms[k]["start_s"],
        extra_token_max=max(
            d["context_audit"].get("extra_tokens", 0) for d in decisions
        ),
        extra_token_total=sum(
            d["context_audit"].get("extra_tokens", 0) for d in decisions
        ),
    )
    # D archive and newly generated branches have different accounting intervals.
    prefix = m.get("prefix_k", 0)
    generated = decisions[prefix:]
    require(
        prefix in (0, k)
        and len(generated) == m.get("generated_rounds", len(generated)),
        "replayed length",
    )
    for key in ("input_tokens", "output_tokens", "inference_s"):
        r["logical_" + key] = r[key]
        r[key] = m[key]
    r["logical_inference_s"] = sum(
        d.get("source_latency_s", d["latency_s"]) for d in decisions
    )
    r.update(prefix_wall_s=m.get("prefix_wall_s", 0.0), generated_rounds=len(generated))
    require(
        sum(d["output"]["input_tokens"] for d in generated) == r["input_tokens"]
        and sum(d["output"]["generated_tokens"] for d in generated)
        == r["output_tokens"]
        and abs(sum(d["latency_s"] for d in generated) - r["inference_s"]) < 1e-7,
        "generation billing",
    )
    return r
