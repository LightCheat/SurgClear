"""Frozen post-hoc endpoints. All truth is evaluated here, never passed to Live."""

import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from rua_agent.tool_executor import PROTECTION
from trajectory_collection.trajectory_schema import load, rows

from .protocol import GROUPS, LIMITS, OUT, ensure, sealed, sha

EPS = LIMITS["effective_gt_ml"]
TIMER = {"round_limit", "request_limit", "time_limit"}
LOOP = {"invalid_decisions", "repeated_without_change"}
LABELS = {
    "original": "Base",
    "epoch_1": "Epoch 1",
    "epoch_2": "Epoch 2",
    "epoch_3": "Epoch 3",
    "visual": "Visual Expert",
}


def freeze_metrics():
    sealed(
        OUT / "analysis.json",
        dict(
            sha256=sha(Path(__file__)),
            limits=LIMITS,
            unit="episode",
            paired="paired scene differences",
            diagnostic="stage priority in failure()",
            rules="active shutdown requires a successful command after opening. Safety-stop forced shutdown is not voluntary. Time to first removal is the end time of the first positive tool, not the first drop.",
        ),
    )


def name(x):
    return (x.get("command") or {}).get("name")


def valid(x, tool):
    return name(x) == tool and x["executed"] and x["feedback"].get("ok", True)


def args(x):
    a = (x.get("command") or {}).get("arguments")
    return a if isinstance(a, dict) else {}


def stale_events(decisions):
    data = []
    for i, x in enumerate(decisions):
        if x["feedback"].get("error") != "STALE_OBSERVATION":
            continue
        frame = x["frame_before"]
        requested = args(x).get("frame_id")
        fresh = valid_use = None
        waits = old = old_target = 0
        moved_without_refresh = False
        for b in decisions[i + 1 :]:
            if (
                valid(b, "observe_scene")
                and b["image"]
                and b["frame_after"] != frame
                and b["end_s"] >= x["end_s"]
            ):
                if fresh is None:
                    fresh = b["round"]
            if (
                (valid(b, "detect_blood") or valid(b, "localize_blood"))
                and b["frame_before"] is not None
                and b["feedback"].get("frame_id")
                == b["frame_before"]
                == b["frame_after"]
            ):
                valid_use = b["round"]
                break
            if valid(b, "wait"):
                waits += 1
            if valid(b, "move_relative") or valid(b, "move_to_pose"):
                moved_without_refresh = True
            if name(b) == "localize_blood" and b["feedback"].get("error") in (
                "STALE_OBSERVATION",
                "DETECTION_REQUIRED",
                "TARGET_LOST",
            ):
                old_target += 1
            if (
                name(b) in ("detect_blood", "localize_blood")
                and b["feedback"].get("error") == "STALE_OBSERVATION"
            ):
                old += 1
        w = LIMITS["stale_window"]
        data.append(
            dict(
                round=x["round"],
                kind="wrong_id" if frame is not None else "no_current_frame",
                frame=frame,
                requested=requested,
                fresh_round=fresh,
                valid_use_round=valid_use,
                reused=bool(valid_use and fresh is None),
                repeated_stale=old,
                waits=waits,
                repeated_wait=waits >= 2,
                old_target_attempts=old_target,
                move_before_valid_use=moved_without_refresh,
                window=decisions[max(i - w, 0) : i + 1 + w],
            )
        )
    return data


def reviewed(decisions, after):
    if after is None:
        return False
    seen = set()
    for b in decisions:
        if b["round"] <= after:
            continue
        if valid(b, "observe_scene") and b["image"]:
            seen.add((b["frame_after"], b["end_s"]))
        if (
            valid(b, "detect_blood")
            and b["frame_before"] == b["frame_after"] == b["feedback"].get("frame_id")
            and (b["frame_after"], b["start_s"]) in seen
        ):
            return True
    return False


def failure(m):
    if m["success"]:
        return "success"
    if m["safety_stopped"] or m["reason"] == "safety_stop":
        return "safety_stop"
    if not m["conditions"]["balance"]:
        return "balance"
    if m["conditions"]["removed"]:
        return "unsafe_end"
    if not m["opened"]:
        if not m["localized"]:
            return "no_localization"
        return "rejected_before_pump" if m["rejected"] else "never_pumped"
    if m["zero"]:
        return "pump_no_time" if m["pump_seconds"] == 0 else "no_intake"
    return "partial_removal"


def nearest(points, p):
    if not points:
        return None
    dist, k = min(
        (float(np.linalg.norm(np.subtract(q, p)) * 1000), k) for k, q in points
    )
    return dict(id=k, distance_mm=dist)


def measure(folder):
    cfg = load(folder / "scenario.yaml")
    m = load(folder / "metrics.json")
    decisions = list(rows(folder / "interactions.jsonl"))
    telemetry = list(rows(folder / "post.jsonl"))
    pools = [(i + 1, q["position"]) for i, q in enumerate(cfg["pools"])]
    protected = []
    moved = []
    gains = []
    pumps = []
    shut = []
    retreats = []
    locs = []
    localized = False
    contact = 0
    pump = None
    prev = 0.0
    for x, line, t in zip(
        (a for a in decisions if a["executed"]),
        rows(folder / "trajectory.jsonl"),
        telemetry,
        strict=True,
    ):
        n = name(x)
        pos = x["round"]
        r = line["tool_response"]
        pre = line["observation"]
        off = not pre["suction_state"]["enabled"]
        here = pre["robot_state"]["tcp"]["position_m"]
        gain = t["sucked"] - prev
        prev = t["sucked"]
        ensure((pump is None) == off and gain >= -EPS, "pump consistency")
        if t["collision"]["collision"]:
            contact += 1
        if n == "observe_scene":
            locs.clear()
        if n == "localize_blood" and r.get("position_world"):
            localized = True
            locs.extend(
                (r["target_id"], p["position_world"])
                for p in [r, *r.get("samples", [])]
            )
        if n != "check_motion_status" and (
            r.get("code") in PROTECTION or r.get("failure_stage") == "execution"
        ):
            protected.append(
                dict(
                    round=pos,
                    stage=r.get("failure_stage", "tool"),
                    code=r["code"],
                    time=x["start_s"],
                )
            )
        if (
            n in ("move_relative", "move_to_pose")
            and r.get("ok")
            and np.linalg.norm(np.subtract(here, t["tcp"])) > LIMITS["motion_gt_m"]
        ):
            moved.append(pos)
        if gain > EPS:
            gains.append(dict(round=pos, sim_s=t["sim_s"], ml=gain))
        if n == "retreat" and r.get("ok"):
            retreats.append(pos)
        if off and t["pump"]:
            ensure(n == "set_suction", "uncommanded start")
            pump = dict(
                start=pos,
                start_s=x["start_s"],
                end=None,
                level=t["level"],
                tip=here,
                frame=line["frame_id"],
                radius_mm=1000 * pre["suction_state"]["radius_m"],
                nearest_visible=nearest(locs, here),
                nearest_pool=nearest(pools, here),
                seconds=0.0,
                removed_ml=0.0,
                steps=[],
                end_type="still_on",
            )
            pumps.append(pump)
        if pump is not None:
            dt = 0.0 if n == "retreat" or off else x["end_s"] - x["start_s"]
            pump["seconds"] += dt
            pump["removed_ml"] += gain
            pump["steps"].append(
                dict(
                    round=pos,
                    tool=n,
                    requested_wait=args(x).get("duration_s"),
                    enabled_before=not off,
                    enabled_after=t["pump"],
                    dt=dt,
                    start_tip=here,
                    end_tip=t["tcp"],
                    actual_ml=gain,
                    level=pre["suction_state"]["level"],
                )
            )
            if not t["pump"]:
                active = r.get("ok") and n in (
                    "retreat",
                    "set_suction",
                    "set_suction_level",
                )
                if active:
                    shut.append(pos)
                pump.update(
                    end=pos,
                    end_type=n if active else "controller",
                    end_s=pump["start_s"] + pump["seconds"],
                )
                pump = None
        else:
            ensure(abs(gain) < EPS, "unexpected intake")
    ensure(
        abs(sum(x["removed_ml"] for x in pumps) - m["removed_ml"]) < 1e-8,
        "pump balance",
    )
    for p in pumps:
        p["effective"] = p["removed_ml"] > EPS
        p["no_advance"] = p["seconds"] <= 0
        p["dry_far"] = bool(
            not p["effective"]
            and p["seconds"] > 0
            and p["nearest_visible"]
            and p["nearest_visible"]["distance_mm"] > p["radius_mm"]
        )
        p["review"] = reviewed(decisions, p["end"])
    stales = stale_events(decisions)
    accepted = m["explicit_complete"]
    last = pumps[-1] if pumps else None
    first = protected[0]["round"] if protected else math.inf
    claims = sum(
        (x.get("command") or {}).get("status") == "completed" for x in decisions
    )
    delays = [a["latency_s"] for a in decisions if "latency_s" in a]
    active_off = bool(last and last["end"] in shut)
    active_retreat = bool(last and any(i > last["start"] for i in retreats))
    last_ok = bool(last and last["review"])
    m.update(
        opened=bool(last),
        exact_zero=m["removed_ml"] == 0.0,
        zero=m["removed_ml"] <= EPS,
        effective=bool(gains),
        localized=localized,
        first_intake=gains[0] if gains else None,
        pump_seconds=sum(p["seconds"] for p in pumps),
        reviewed=last_ok,
        active_off=active_off,
        retreat=active_retreat,
        explicit_off=bool(last and last["end_type"] == "set_suction"),
        closed_cycle=bool(active_off and active_retreat and last_ok and m["success"]),
        claim_attempts=claims,
        wrong_claim=accepted and not m["success"],
        early_claim=bool(claims and not m["conditions"]["removed"]),
        timeout=m["reason"] in TIMER,
        loop=m["reason"] in LOOP,
        controller_stop=any(e["stage"] == "execution" for e in protected),
        rejected=any(e["stage"] != "execution" for e in protected),
        protected=bool(protected),
        recovered_move=any(i > first for i in moved),
        recovered_gain=any(g["round"] > first for g in gains),
        protections=protected,
        contacts=contact,
        stales=len(stales),
        forced=bool(m["watchdog_calls"]),
        relative=str(folder.relative_to(OUT)),
        latencies=delays,
        latency_p50=quant(delays, 50),
        latency_p95=quant(delays, 95),
    )
    m["failure"] = failure(m)
    m["last_step"] = name(decisions[-1]) if decisions else None
    m["controller_off"] = bool(last and last["end_type"] == "controller")
    m["late_effective"] = any(g["round"] > first for g in gains)
    m["model_unable"] = m["reason"] == "model_unable"
    m["wait_dry"] = any(
        st["tool"] == "wait" and st["dt"] > 0 and st["actual_ml"] <= EPS
        for p in pumps
        for st in p["steps"]
    )
    m["pump_no_time"] = any(p["no_advance"] for p in pumps)
    m["tube_far"] = any(p["dry_far"] for p in pumps)
    return dict(metrics=m, pumps=pumps, stale=stales)


def quant(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def summary(xs):
    xs = [x for x in xs if x is not None]
    return dict(
        n=len(xs),
        total=sum(xs) if xs else None,
        mean=float(np.mean(xs)) if xs else None,
        min=min(xs, default=None),
        p25=quant(xs, 25),
        median=quant(xs, 50),
        p75=quant(xs, 75),
        p95=quant(xs, 95),
        max=max(xs, default=None),
    )


def wilson(n, total):
    if not total:
        return None
    z = 1.959963984540054
    p = n / total
    a = (p + z * z / (2 * total)) / (1 + z * z / total)
    b = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / (1 + z * z / total)
    )
    return [a - b, a + b]


def ratio(n, d, why):
    return dict(num=n, den=d, ratio=n / d if d else None, na=None if d else why)


def performance(group):
    out = {}
    for part, selected in [
        ("all", group),
        ("successful", [x for x in group if x["success"]]),
    ]:
        out[part] = {
            k: summary([x[k] for x in selected])
            for k in (
                "tool_calls",
                "requests",
                "model_rounds",
                "input_tokens",
                "output_tokens",
                "inference_s",
                "sim_seconds",
                "policy_wall_s",
                "total_wall_s",
                "tcp_path_m",
            )
        }
        out[part]["latency_s"] = summary([v for x in selected for v in x["latencies"]])
    return out


def aggregate(items):
    group = [x["metrics"] for x in items]
    visual = group[0]["group"] == "visual"
    p = [x for a in items for x in a["pumps"]]
    stale = [x for a in items for x in a["stale"]]

    def count(k, cond=None):
        z = [x for x in group if cond is None or x[cond]]
        return ratio(
            sum(bool(x[k]) for x in z),
            len(z),
            {
                "explicit_complete": "无被接受的完成声明",
                "opened": "未开泵",
                "protected": "未触发保护",
            }.get(cond, "无场景"),
        )

    rates = {
        k: count(k)
        for k in (
            "success",
            "exact_zero",
            "zero",
            "effective",
            "opened",
            "rejected",
            "controller_stop",
            "protected",
            "safety_stopped",
            "timeout",
            "loop",
            "forced",
            "closed_cycle",
            "reviewed",
            "active_off",
            "retreat",
            "autonomous_safe_end",
            "contacts",
            "stales",
            "controller_off",
            "model_unable",
            "wait_dry",
            "pump_no_time",
            "tube_far",
        )
    }
    for k in ("reviewed", "active_off", "retreat", "explicit_off"):
        rates[k + "_if_open"] = count(k, "opened")
    for k in ("recovered_move", "recovered_gain", "success"):
        rates[k + "_protected"] = count(k, "protected")
    for k in ("explicit_complete", "wrong_claim", "early_claim"):
        rates[k] = (
            ratio(0, 0, "规则专家不输出模型声明")
            if visual
            else count(k, "explicit_complete" if k == "wrong_claim" else None)
        )
    evidence = [x for x in group if x["effective"]]
    rates["review_if_effective"] = ratio(
        sum(int(x["reviewed"]) for x in evidence), len(evidence), "没有有效吸引"
    )
    if visual:
        rates["model_unable"] = ratio(0, 0, "规则专家不输出模型声明")
    for k in ("effective", "no_advance", "dry_far", "review"):
        rates["pump_" + k] = ratio(sum(int(x[k]) for x in p), len(p), "未开泵")
    for k in (
        "fresh_round",
        "valid_use_round",
        "reused",
        "repeated_stale",
        "repeated_wait",
        "old_target_attempts",
        "move_before_valid_use",
    ):
        rates["stale_" + k] = ratio(
            sum(bool(x[k]) for x in stale), len(stale), "未发生过期反馈"
        )
    return dict(
        rates=rates,
        success_ci=wilson(rates["success"]["num"], len(group)),
        clearance=summary([x["clearance_ratio"] for x in group]),
        initial_ml=sum(x["initial_ml"] for x in group),
        removed_ml=sum(x["removed_ml"] for x in group),
        first_s=summary(
            [x["first_intake"]["sim_s"] for x in group if x["first_intake"]]
        ),
        first_round=summary(
            [x["first_intake"]["round"] for x in group if x["first_intake"]]
        ),
        gpu_peak=max(x["gpu_allocated_gib"] for x in group),
        gpu_reserved=max(x["gpu_reserved_gib"] for x in group),
        events=Counter(y["code"] for x in group for y in x["protections"]),
        failure=Counter(x["failure"] for x in group if not x["success"]),
        reason=Counter(x["reason"] for x in group),
        waits={
            key: summary(
                [
                    s["dt"]
                    for b in p
                    for s in b["steps"]
                    if s["tool"] == "wait" and (s["actual_ml"] > EPS) == flag
                ]
            )
            for key, flag in (("effective", True), ("dry", False))
        },
        performance=performance(group),
    )


def paired(items):
    table = {(x["metrics"]["group"], x["metrics"]["seed"]): x["metrics"] for x in items}
    seeds = sorted({s for g, s in table})
    result = {}
    for other in GROUPS:
        if other == "epoch_2":
            continue
        pairs = []
        for seed in seeds:
            a, b = [table[g, seed] for g in ("epoch_2", other)]
            ensure(a["state"] == b["state"], "unpaired initial state")
            pairs.append(
                dict(
                    seed=seed,
                    other=other,
                    epoch2=a["clearance_ratio"],
                    control=b["clearance_ratio"],
                    delta=a["clearance_ratio"] - b["clearance_ratio"],
                    epoch2_success=a["success"],
                    control_success=b["success"],
                )
            )
        counts = Counter((p["epoch2_success"], p["control_success"]) for p in pairs)
        w = counts[True, False]
        l = counts[False, True]
        values = np.array([p["delta"] for p in pairs])
        rng = np.random.default_rng(LIMITS["pair_rng"])
        boot = rng.choice(values, (LIMITS["bootstrap"], len(values))).mean(axis=1)
        result[other] = dict(
            n=len(pairs),
            both_success=counts[True, True],
            both_failure=counts[False, False],
            only_epoch2=w,
            only_control=l,
            exact_p=binomtest(w, w + l).pvalue if w + l else 1.0,
            mean_delta=float(values.mean()),
            ci=[quant(boot, 2.5), quant(boot, 97.5)],
            pairs=pairs,
        )
    return result


if __name__ == "__main__":
    freeze_metrics()
