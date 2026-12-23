"""Fixed one-level expansions, entirely driven by commands and public replies.

The host owns tool dispatch, safety, image storage, timing, and billing. Every
actual entry (including emergency disarm) corresponds to exactly one callback.
No callback means one rejected named request, charged by the host.
"""

import math

from rua_agent.tool_schema import validate as atomic_validate
from training.sft.trajectory_converter import select, short
from trajectory_collection.trajectory_schema import public

from .schema import MODES, NAMES, validate

DT = 0.002  # Static development scene. Also the atomic wait schema's minimum.
TICK = 0.010  # simulation.piper_motion.Planner.plan minimum time grid.
EPS = 1e-9


def _cmd(name, **args):
    return {"name": name, "arguments": args}


def _plan(name, args):
    if name == "observe_and_detect":
        # Bound only on the actual successful observation. Never use a cached ID.
        return [
            _cmd("observe_scene"),
            _cmd("detect_blood", frame_id="$observe_scene.frame_id"),
        ]
    if name == "move_and_report":
        p = dict(args)
        return [
            _cmd(MODES[p.pop("mode")], **p),
            _cmd("check_motion_status"),
            _cmd("check_collision"),
        ]
    if name == "suction_for_duration":
        return [
            _cmd("set_suction", enabled=True),
            _cmd("wait", **args),
            _cmd("set_suction", enabled=False),
        ]
    if name == "retreat_and_verify":
        return [
            _cmd("retreat", **args),
            _cmd("get_suction_state"),
            _cmd("check_collision"),
        ]
    raise ValueError(name)


def _time_required(first):
    """Reserve known simulated time without querying the plant.

    Keep a tick after waiting so the watchdog cannot auto-close instead of
    the explicit off. Motion has a single time-advancing child. Its exact IK
    and braking time remain controlled by the original guarded planner.
    """
    name, args = first["name"], first["arguments"]
    if name == "set_suction":
        raise ValueError("expected the wait child")
    if name == "wait":
        t = args["duration_s"]
        return max(t, (round(t / DT) + 1) * DT)
    if name == "observe_scene":
        return 0
    # A movement must at least fit one trajectory tick. For relative motions
    # the displacement and speed also give a public lower bound (Planner.plan).
    d = math.hypot(*args.get("delta_m", []))
    speed = args.get("speed_m_s", 0.055)
    t = max(
        1.5 * d / (0.9 * speed),
        min(0.4, 1.5 * d / (0.7 * speed)),
        math.sqrt(6 * d / 0.35),
    )
    return max(1, math.ceil(t / TICK)) * TICK + DT


def _result(name, reply):
    # Keep the same public projections used by the atomic history. The raw
    # atomic stream retains full detail, including a repeated motion read.
    if name == "check_motion_status" and reply.get("ok"):
        result = select(reply, "ok code timestamp action elapsed_s failure_stage")
    elif name in ("set_suction", "get_suction_state"):
        result = select(reply, "ok error code timestamp enabled level frame_expired")
    else:
        result = short(name, public(reply))
    return dict(result, name=name)


def run(cmd, call, *, remaining_requests, remaining_sim_s, pump_enabled):
    """Run one selected composite and return a JSON record. No retries."""
    plan, actual, results = [], [], []
    feedback = {"ok": False, "results": results}
    out = {
        "legal": False,
        "plan": plan,
        "actual": actual,
        "skipped": [],
        "feedback": feedback,
        "stop": None,
        "emergency": False,
    }
    if (
        type(cmd) is not dict
        or set(cmd) != {"name", "arguments"}
        or cmd["name"] not in NAMES
    ):
        feedback.update(error="UNKNOWN_TOOL")
        return out
    name, args = cmd["name"], cmd["arguments"]
    error = validate(name, args)
    if error:
        feedback.update(error=error)
        return out
    plan.extend(_plan(name, args))
    timed = name == "suction_for_duration"
    needed = _time_required(plan[1 if timed else 0])
    if remaining_requests < len(plan):
        feedback.update(error="INSUFFICIENT_REQUESTS", required_requests=len(plan))
    elif not math.isfinite(remaining_sim_s) or remaining_sim_s + EPS < needed:
        feedback.update(error="INSUFFICIENT_SIM_TIME", required_sim_s=needed)
    elif timed and pump_enabled is not False:
        feedback.update(
            error="PUMP_NOT_CONFIRMED_OFF"
            if pump_enabled is None
            else "PUMP_ALREADY_ON"
        )
    if "error" in feedback:
        out["skipped"] = plan.copy()
        return out

    out["legal"] = True
    for i, atom in enumerate(plan, start=1):
        key = atom["name"]
        actual.append(atom)
        try:
            reply, stop = call(atom, source="composite")
            results.append(_result(key, reply))
        except Exception:
            # A broken host callback is infrastructure failure. Keep the error
            # visible after attempting disarm in the reserved final slot. The
            # original host finally/shutdown also runs on a failed final off.
            if timed and i < len(plan):
                call(plan[-1], source="emergency")
            raise
        error = (
            None
            if reply.get("ok") is True
            else (reply.get("error") or "SUBSTEP_FAILED")
        )
        if key == "observe_scene" and not (error or stop):
            binding = {"frame_id": reply.get("frame_id")}
            if atomic_validate("detect_blood", binding):
                error = "INVALID_FRAME"
            else:
                plan[1] = _cmd("detect_blood", **binding)
        if (
            key == "detect_blood"
            and not error
            and reply.get("frame_id") != atom["arguments"]["frame_id"]
        ):
            error = "STALE_OBSERVATION"
        if timed and not error:
            expected = i < len(plan)
            if reply.get("pump" if key == "wait" else "enabled") is not expected:
                error = "PUMP_STATE_MISMATCH"
        if not (error or stop):
            continue

        out.update(stop=stop, skipped=plan[i:])
        feedback.update(error=error or stop, failed_tool=key, failed_substep=i)
        if timed and not (i == 1 and not reply.get("ok") and not reply.get("enabled")):
            # The wait controller can itself turn off on rollback or timeout.
            # If disarm is unconfirmed, spend the already reserved slot. Never
            # reissue a failed final off or let the policy continue pumping.
            out.update(emergency=True, stop=stop or "safety_stop")
            feedback["emergency"] = True
            if (
                i < len(plan)
                and reply.get("pump" if key == "wait" else "enabled") is not False
            ):
                actual.append(plan[-1])
                response, _ = call(plan[-1], source="emergency")
                results.append(
                    dict(_result("set_suction", response), source="emergency")
                )
        return out

    feedback["ok"] = True
    return out
