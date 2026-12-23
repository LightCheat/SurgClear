"""The same counting rule applies to experts and model-driven rollouts."""

from collections import Counter

from rua_agent.tool_executor import PROTECTION
from trajectory_collection.trajectory_schema import rows


def analyze(folder):
    pending = incidents = recoveries = 0
    calls = 0
    target = None
    reused_position = False
    last_on = last_detection = 0
    saw_rgb = False
    saw_localized = False
    issued_move = False
    held = False
    codes = Counter()
    for row in rows(folder / "trajectory.jsonl"):
        if row["decision"].get("source") == "watchdog":
            continue
        name = row["tool_call"]["name"]
        reply = row["tool_response"]
        calls += 1
        args = row["tool_call"]["arguments"]
        if name == "observe_scene":
            saw_rgb = True
        if name == "detect_blood":
            last_detection = calls
        if name == "localize_blood" and reply.get("position_world"):
            target = reply["position_world"]
            saw_localized = True
        if (
            name == "move_relative"
            and target
            and all(abs(a - b) < 1.0e-4 for a, b in zip(args["delta_m"], target, strict=True))
        ):
            reused_position = True
        if name in ("move_to_pose", "move_relative") and reply["ok"]:
            issued_move = True
        if name == "set_suction" and reply.get("enabled"):
            last_on = calls
        if (
            name in ("wait", "move_relative", "move_to_pose")
            and row["observation"]["suction_state"]["enabled"]
            and row["end_time"] > row["sim_time"]
        ):
            held = True

        if name == "check_motion_status":
            continue
        if not reply.get("ok", True):
            code = reply.get("code", "error")
            codes[code] += 1
            if code in PROTECTION:
                if not pending:
                    incidents += 1
                pending = True
        elif (
            pending and name in ("move_relative", "move_to_pose") and reply.get("elapsed_s", 0) > 0
        ):
            if row["decision"].get("phase") != "withdraw":
                recoveries += 1
                pending = False
    return dict(
        protection_incidents=incidents,
        recovered_incidents=recoveries,
        execution_errors=dict(codes),
        verified_calls=calls,
        absolute_as_relative=reused_position,
        saw_rgb=saw_rgb,
        localized=saw_localized,
        moved=issued_move,
        pump_advanced=held,
        reobserved_after_enable=bool(last_on and last_detection > last_on),
    )
