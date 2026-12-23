"""Termination labels require independent safety checks and visible evidence."""

from rua_agent.context_manager import compact

from .trajectory_converter import find


def finish(turns, metrics, policy):
    if not (metrics["safe_finish"] and metrics["returned_home"]) or metrics["pump_on"]:
        return None
    if (
        turns[-1].name != "check_collision"
        or turns[-1].feedback["unsafe"]
        or turns[-2].name != "get_suction_state"
        or turns[-2].feedback["enabled"]
    ):
        return None
    detections = find(turns, "detect_blood")
    withdrawals = find(turns, "retreat")
    if not withdrawals or not turns[withdrawals[-1]].feedback["ok"] or turns[-1].frame is None:
        return None
    rejected = [
        i
        for i, t in enumerate(turns)
        if t.name in ("move_to_pose", "move_relative") and not t.feedback["ok"]
    ]
    required = []
    if metrics["eligible"] and metrics["reason"] == "visually_clear":
        last = detections[-policy["clear_frames"] :]
        if len(last) != 2 or len({turns[i].frame for i in last}) != 2 or last[0] <= withdrawals[-1]:
            raise ValueError("missing post-withdrawal observations")
        if any(turns[i].feedback["visible_pixels"] > policy["clear_pixels"] for i in last):
            raise ValueError("not visually clear")
        status = "completed"
        reason = "撤离后连续两帧未见明显积血，已确认关泵和安全间隙。"
    elif (
        metrics["reason"] == "unreachable"
        and len(rejected) >= 2
        and withdrawals[-1] > rejected[-1]
        and turns[detections[-1]].feedback["visible_pixels"] > policy["clear_pixels"]
    ):
        status = "unable"
        reason = "多次接近被拒，复查仍有积血，已关泵并撤离。"
        required = rejected[-2:]
    else:
        return None
    return dict(
        role="assistant", content=compact(dict(finish=True, status=status, reason=reason))
    ), required
