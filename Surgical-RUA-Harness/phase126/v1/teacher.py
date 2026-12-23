"""A public-message policy for simulated demonstration collection only.

Neither the host, its controller, the source log, the evaluator nor the continuation
model is available here. Every pose proposal goes back through ToolExecutor.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from experts.pose_generator import waypoints
from phase125.geometry import MOVES, endpoint, same
from phase125.metrics import calls


def tool(name, **arguments):
    return dict(name=name, arguments=arguments)


def points(pairs):
    return [
        (v["target_id"], s)
        for c, v in pairs
        if c["name"] == "localize_blood" and v.get("ok")
        for s in v.get("samples", [])
    ]


def vec(v):
    return np.asarray(v, float)


def nearest(tcp, pairs):
    return min(
        points(pairs),
        key=lambda q: np.linalg.norm(
            vec(q[1]["position_world"])[:2] - vec(tcp["position_m"])[:2]
        ),
        default=(None, None),
    )


def correction(tcp, patch, guard, failed=None):
    """Use the actual mouth axis, local depth and available clearance. World metres."""
    here = vec(tcp["position_m"])
    axis = Rotation.from_quat(np.roll(tcp["quaternion_wxyz"], -1)).apply([0, 0, 1])
    p = vec(patch["position_world"])
    delta = here - p
    height = delta @ axis
    if not 0.011 < height < 0.031 or np.linalg.norm(delta - axis * height) > 0.006:
        return None
    top = patch["nearby_top_m"] - p[2]
    # Margin is raised at uncertain slopes or after rejection. Limit descent
    # with the public *current* gap, never treat this as a segment guarantee.
    slope = (
        1 - max(0.0, patch["surface_normal_world"][2])
        if patch["surface_normal_world"]
        else 0.5
    )
    margin = max(0.0048 + 0.0008 * slope, top + 0.0034)
    if failed:
        q = vec(endpoint(failed, tcp)["position_m"])
        margin = max(margin, 0.0055 + 0.0009 * slope, (q - p) @ axis + 0.0019)
    margin = max(margin, height - guard["clearance_m"] + 0.0017)
    if margin > 0.0132 or height - margin < 0.0007:
        return None
    delta = p + margin * axis - here
    cmd = tool("move_relative", speed_m_s=0.075, delta_m=delta.round(7).tolist())
    if failed and same(endpoint(cmd, tcp), endpoint(failed, tcp)):
        return None
    return cmd


def policy(start, available, limits):
    """Generator receives the next actual T prompt after every decision."""
    pairs = list(calls(start))
    problem, error = pairs[-1]
    scene = next(
        (v for c, v in reversed(pairs) if c["name"] == "detect_blood" and v.get("ok")),
        {},
    )
    active = bool(error.get("pump", False))
    actions = 0
    elapsed = 0.0
    ctx = start

    def ask(cmd, phase, note):
        nonlocal ctx, actions, elapsed
        ctx = yield cmd, phase, note
        actions += 1
        c, v = list(calls(ctx))[-1]
        if c != cmd:
            raise RuntimeError("most recent public pair missing")
        if cmd["name"] in (*MOVES, "wait", "retreat"):
            elapsed += v.get("elapsed_s", 0)
        return v

    def step(name, phase, note, **kwargs):
        return (yield from ask(tool(name, **kwargs), phase, note))

    def move(cmd, note, phase="motion"):
        reply = yield from ask(cmd, phase, note)
        if not reply.get("ok"):
            return False
        if note == "restore_view":
            return True
        check = yield from step("check_collision", "query", "check_current")
        return not check["unsafe"]

    def enough():
        return (
            available["requests"] - actions > 25
            and available["rounds"] - actions > 26
            and available["sim_s"] - elapsed > limits["reserve_seconds"] + 4
        )

    def withdraw():
        off = yield from step("set_suction", "suction", "disarm", enabled=False)
        if off["enabled"]:
            return False
        if not (
            yield from move(tool("retreat", speed_m_s=0.075), "withdraw", "withdraw")
        ):
            return False
        # The home pose is the visible summary of the first measured pose.
        import json

        home = json.loads(ctx[2]["content"].split("。")[-1]).get("home_tcp")
        if home:
            return (
                yield from move(
                    tool(
                        "move_to_pose",
                        speed_m_s=0.075,
                        position_m=home["position_m"],
                        quaternion_wxyz=home["quaternion_wxyz"],
                    ),
                    "restore_view",
                    "withdraw",
                )
            )
        return True

    def intake(area):
        pump = yield from step("set_suction", "suction", "start", enabled=True)
        if not pump.get("enabled"):
            return False
        wait = yield from step(
            "wait",
            "suction",
            "hold",
            duration_s=round(min(0.72, 0.32 + area / 4000), 3),
        )
        return bool(wait.get("ok") and wait.get("elapsed_s", 0) > 0)

    def review():
        f = yield from step("observe_scene", "review", "fresh_frame")
        return (
            yield from step("detect_blood", "review", "inspect", frame_id=f["frame_id"])
        )

    def approach(d):
        region = max(d["regions"], key=lambda r: r["area_pixels"])
        v = yield from step(
            "localize_blood",
            "locate",
            "visible_patch",
            frame_id=d["frame_id"],
            target_id=region["id"],
            sample_count=10,
        )
        if not v.get("samples"):
            return False
        tcp = yield from step("get_tcp_pose", "query", "measured")
        sample = v["samples"][0]
        plan = waypoints(sample, {"tilt_rad": 0.2094395})
        top = [*plan["approach"][:2], tcp["position_m"][2]]
        if not (
            yield from move(
                tool(
                    "move_to_pose",
                    speed_m_s=0.075,
                    position_m=vec(top).round(7).tolist(),
                ),
                "lateral",
            )
        ):
            return False
        if not (
            yield from move(
                tool(
                    "move_to_pose",
                    speed_m_s=0.075,
                    position_m=vec(plan["approach"]).round(7).tolist(),
                    quaternion_wxyz=vec(plan["quaternion"]).round(7).tolist(),
                ),
                "preapproach",
            )
        ):
            return False
        check = list(calls(ctx))[-1][1]
        tcp = yield from step("get_tcp_pose", "query", "measured")
        cmd = correction(tcp, sample, check)
        if not cmd or not (yield from move(cmd, "observed_descent")):
            return False
        return (yield from intake(region["area_pixels"]))

    attempts = stall = 0
    if active:
        yield from step("set_suction", "suction", "disarm", enabled=False)
    if (
        problem["name"] in MOVES
        and enough()
        and not active
        and scene.get("visible_pixels", 0) > limits["clear_pixels"]
    ):
        check = yield from step("check_collision", "query", "current_only")
        tcp = yield from step("get_tcp_pose", "query", "measured")
        pairs = list(calls(ctx))
        target, patch = nearest(tcp, pairs)
        if patch and not check["unsafe"] and (problem, error) in pairs:
            cmd = correction(tcp, patch, check, problem)
            if cmd and (yield from move(cmd, "change_world_endpoint")):
                attempts += 1
                area = next(
                    (
                        r["area_pixels"]
                        for r in scene.get("regions", [])
                        if r["id"] == target
                    ),
                    600,
                )
                yield from intake(area)
    reason = None
    previous = scene.get("visible_pixels")
    while True:
        if not (yield from withdraw()):
            reason = "withdraw_rejected"
            break
        d = yield from review()
        frames = [d["frame_id"]]
        if d["visible_pixels"] <= limits["clear_pixels"]:
            yield from step("wait", "review", "separate_views", duration_s=0.04)
            d = yield from review()
            frames.append(d["frame_id"])
            if (
                len(set(frames)) == limits["reviews"]
                and d["visible_pixels"] <= limits["clear_pixels"]
            ):
                break
        if attempts and previous and d["visible_pixels"] >= 0.98 * previous:
            stall += 1
        else:
            stall = 0
        previous = d["visible_pixels"]
        if not enough():
            reason = "budget_reserve"
        elif attempts >= limits["attempts"]:
            reason = "attempt_limit"
        elif stall >= limits["stall"]:
            reason = "visual_stall"
        elif not d["regions"]:
            reason = "no_confirmed_target"
        if reason:
            break
        attempts += 1
        if not (yield from approach(d)):
            reason = "no_reliable_approach"
            yield from withdraw()
            yield from review()
            break
    pump = yield from step("get_suction_state", "query", "verify_off")
    guard = yield from step("check_collision", "query", "verify_current")
    if guard["unsafe"] or pump["enabled"]:
        reason = "unsafe"
    # Never fill in evidence lost to the normal T budget. Make a fresh
    # public observation when the retained window has only one inspection.
    if (
        not reason
        and len(
            {
                v["frame_id"]
                for c, v in calls(ctx)
                if c["name"] == "detect_blood"
                and v.get("ok")
                and v["visible_pixels"] <= limits["clear_pixels"]
            }
        )
        < 2
    ):
        newer = yield from review()
        if newer["visible_pixels"] > limits["clear_pixels"]:
            reason = "inconsistent_review"
    decision = dict(
        finish=True,
        status="unable" if reason else "completed",
        reason="复查仍无法确认清理完成，已关泵并撤离。"
        if reason
        else "撤离后连续两帧未见明显积血，已确认关泵和安全间隙。",
    )
    yield decision, "finish", reason or "two_public_clear_frames"
