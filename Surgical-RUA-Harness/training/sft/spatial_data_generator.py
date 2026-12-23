"""Equivalent parameterizations of physically executed world-frame motions only."""

import math

from rua_agent.context_manager import compact


def equivalent(cmd, tcp, result):
    if (
        not result["ok"]
        or result["position_error_m"] >= 0.00015
        or result["angle_error_rad"] >= 0.001
    ):
        raise ValueError("motion did not settle")
    args = cmd["arguments"]
    prev = tcp["position_m"]
    goal = result["target"]["position_m"]
    if result["target"]["frame"] != "world" or tcp["frame"] != "world":
        raise ValueError("frame")
    delta = [g - p for g, p in zip(goal, prev, strict=True)]
    speed = args["speed_m_s"]
    rotation = args.get("quaternion_wxyz")
    if cmd["name"] == "move_to_pose" and rotation is None:
        label = dict(name="move_relative", arguments=dict(delta_m=delta, speed_m_s=speed))
        task = f"保持姿态，用世界系相对位移到达绝对位置 {compact(goal)} m"
    else:
        parameters = dict(position_m=goal, speed_m_s=speed)
        task = f"把世界系位移 {compact(delta)} m 转为绝对目标位置"
        if rotation is not None:
            parameters["quaternion_wxyz"] = rotation
            task += f"，目标姿态 wxyz 为 {compact(rotation)}"
        else:
            task += "，保持当前姿态"
        label = dict(name="move_to_pose", arguments=parameters)
    if math.dist([p + d for p, d in zip(prev, delta, strict=True)], goal) > 1e-10:
        raise ValueError("inconsistent target")
    if math.dist(result["tcp"]["position_m"], goal) >= 0.00015:
        raise ValueError("unverified target")
    return label, f"实测 TCP 世界系位置 {compact(prev)} m。{task}，速度 {speed} m/s。"
