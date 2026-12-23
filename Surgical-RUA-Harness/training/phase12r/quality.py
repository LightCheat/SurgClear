"""Offline only. Exclusion categories are allowed to overlap."""

import hashlib
import math

import numpy as np
from scipy.ndimage import label

from rua_agent.tool_schema import validate
from trajectory_collection.audit import audit_episode
from trajectory_collection.trajectory_schema import dump, load, rows

from .collect import N
from .safety import EX

CONFIG = EX / "manifests/limits.json"


def assess(folder, require_replay=True):
    audit_episode(folder)
    cfg = load(CONFIG)
    m = load(folder / "metrics.json")
    s = load(folder / "scenario.yaml")
    kind = s["category"]
    n = N[kind]
    trace = list(rows(folder / "trajectory.jsonl"))
    initial = np.load(folder / "initial_depth_mm.npy")
    events = load(folder / "safety.json")
    failures = set()

    def check(cond, why):
        if not cond:
            failures.add(why)

    check(label(initial > 0, np.ones((3, 3)))[1] == n, "pool_geometry")
    check(len(s["pools"]) == n, "pool_count")
    if kind == "contrast":
        check(s["pools"][0]["volume_ml"] >= 3 * s["pools"][1]["volume_ml"], "volume_contrast")
    if kind == "edge":
        check(max(abs(v) for v in s["pools"][0]["position"][:2]) >= 0.058, "edge")
    check(m["removed_ml"] / m["initial_ml"] >= 0.95, "clearance_below_95")
    check(m["success"] and m["threshold"] == 0.90, "baseline_failed")
    check(
        not m["pump_on"]
        and not m["flags"].get("execution")
        and m["safe_finish"]
        and m["returned_home"],
        "unsafe_end",
    )
    check(m["visual_clear"] and m["reason"] == "visually_clear", "end_declaration")
    check(not m["protection"] and not m["flags"] and not m["failures"], "protection")
    check(m["reason"] not in ("time_limit", "operation_limit"), "timeout")
    check(m["suction_count"] >= 1 and m["first_view"]["predicted_pixels"] > 0, "invisible")
    check(m["suction_count"] <= min(cfg["max_intakes"], n + cfg["extra_intakes"]), "excess_intakes")
    check(
        m["tcp_path_m"] <= cfg["max_path_m"]
        and m["tcp_path_m"] <= cfg["path_per_intake_m"] * m["suction_count"],
        "excess_path",
    )
    check(
        not m["hidden_oracle_target"] and load(folder / "metadata.json")["expert"] == "visual",
        "privilege",
    )
    check(not events["events"], "safety_event")
    for ev in events["events"]:
        check(False, ev["kind"])
    for prefix in ["", "repeat_"] if require_replay else [""]:
        ev = load(folder / (prefix + "safety.json"))
        log = np.load(folder / (prefix + "substeps.npy"))
        check(
            ev["states"] == ev["expected"] == len(log)
            and ev["clock_ok"]
            and np.isfinite(log).all()
            and np.allclose(log[:, 0], np.arange(len(log)) * 0.002, atol=1e-9, rtol=0)
            and abs(log[-1, 0] - m["sim_seconds"]) < 1e-9,
            "substep_gap",
        )
        check(log[:, 2].min() > 0 and log[:, 1].min() > 1e-6, "uncertified_surface")
        check(
            ev["min_upper_m"] is not None and 0 <= ev["min_upper_m"] - ev["min_lower_m"] < 1e-6,
            "distance_unresolved",
        )
    if require_replay:
        rep = load(folder / "replay.json")
        check(
            rep["verified"]
            and rep["same_substeps"]
            and rep["final_safe"]
            and not rep["guard_events"]
            and abs(rep["removed_ml"] - m["removed_ml"]) < 1e-9,
            "replay",
        )
    checks = []
    intakes = []
    locations = []
    pending = False
    poses = load(folder / "after.json")
    prev = None
    drops = []
    mass = 0.0
    for r, post, truth in zip(trace, poses, rows(folder / "evaluation.jsonl"), strict=True):
        name, args = r["tool_call"]["name"], r["tool_call"]["arguments"]
        check(not validate(name, args), "invalid_tool")
        check(post["step_id"] == r["step_id"], "after_step")
        rsp = r["tool_response"]
        check(not r["metrics"]["collision"], "live_contact")
        if prev:
            check(
                prev["actual_after"]["position_m"]
                == r["observation"]["robot_state"]["tcp"]["position_m"]
                and prev["pump_after"] == r["observation"]["suction_state"],
                "post_state",
            )
        prev = post
        pos = r["observation"]["robot_state"]["tcp"]["position_m"]
        end = post["actual_after"]["position_m"]
        if name in ("move_to_pose", "move_relative") and rsp["ok"]:
            goal = (
                args.get("position_m") if name == "move_to_pose" else np.add(pos, args["delta_m"])
            )
            check(
                math.dist(goal, rsp["target"]["position_m"]) < 1e-10
                and math.dist(goal, end) < 0.00015
                and rsp["angle_error_rad"] < 0.001,
                "coordinate",
            )
            check(math.dist(pos, end) > cfg["min_move_m"], "idle_motion")
        if name == "detect_blood":
            pixels = sum(x["area_pixels"] for x in rsp["regions"])
            if pending:
                drops.append(checks[-1][1] - pixels)
                pending = False
            checks.append([r["frame_id"], pixels, r["step_id"]])
        if name == "set_suction" and args["enabled"]:
            check(not pending and bool(checks) and checks[-1][1] > 18, "no_recheck")
            pending = True
            locations.append(pos)
        if name == "wait" and r["observation"]["suction_state"]["enabled"]:
            flow = truth["telemetry"]["removed_ml"]
            intakes.append(flow)
            check(
                flow >= cfg["min_removed_per_intake_ml"] and rsp["elapsed_s"] <= cfg["max_hold_s"],
                "ineffective_suction",
            )
        mass = max(
            mass,
            abs(
                m["initial_ml"] - truth["suction_ml"] - truth["remaining_ml"] - truth["overflow_ml"]
            ),
        )
        check(truth["oracle_decision"] is None, "privilege")
    check(
        abs(sum(intakes) - m["removed_ml"]) < 1e-8
        and mass < 1e-8
        and abs(m["balance_error_ml"]) < 1e-8,
        "mass",
    )
    check(
        math.dist(poses[-1]["actual_after"]["position_m"], s["home"]) < 0.00015
        and not poses[-1]["pump_after"]["enabled"],
        "home",
    )
    check(
        not pending
        and len(drops) == len(intakes) == m["suction_count"]
        and len(checks) >= 2
        and all(x[1] <= 18 for x in checks[-2:])
        and checks[-1][0] != checks[-2][0],
        "no_recheck",
    )
    check(sum(x <= 0 for x in drops) <= cfg["max_stalls"], "no_progress")
    check(
        not any(
            math.dist(x, y) < cfg["revisit_m"]
            for i, x in enumerate(locations)
            for y in locations[:i]
        ),
        "revisit",
    )
    check(
        not any(trace[i]["tool_call"] == trace[i - 1]["tool_call"] for i in range(1, len(trace))),
        "duplicate_call",
    )
    check(
        not any(
            math.dist(x, z) < cfg["oscillation_m"] and math.dist(x, y) > 0.01
            for x, y, z in zip(locations, locations[1:], locations[2:], strict=False)
        ),
        "oscillation",
    )
    check(not (m["visual_clear"] and not m["success"]), "premature")
    digest = hashlib.sha256(str([r["tool_call"] for r in trace]).encode()).hexdigest()
    result = dict(
        passed=not failures,
        exclusions=sorted(failures),
        mass_error=mass,
        trace_hash=digest,
        review=checks,
        drops=drops,
        intakes=intakes,
        seed=s["seed"],
        category=kind,
        ratio=m["clearance_ratio"],
        sim_s=m["sim_seconds"],
        collection_s=m["collection_s"],
        calls=len(trace),
        path=m["tcp_path_m"],
        gap=events["min_lower_m"],
        sweep=events["swept_lower_m"],
        states=events["states"],
        replayed=require_replay,
    )
    dump(folder / "quality.json", result)
    return result
