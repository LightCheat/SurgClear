"""Public, unit-explicit Chat Completions functions built from the Harness schemas."""

import math
from copy import deepcopy

from surgical_rua_harness import ALL_TOOLS

DETAILS = {
    "observe_scene": "采集当前腹腔相机 RGB，返回图像、frame_id 和仿真秒数。随时可用，刷新旧帧。",
    "detect_blood": "在最近一次有效观测上检测血液，返回区域 ID、像素面积、置信度和覆盖率。缺帧或帧号失效报 STALE_OBSERVATION。",
    "localize_blood": "须已在同帧检测该 ID。返回可见表面世界系位置 position_world（米）和朝相机的单位法向，非操作指令。可请求最多16个点。缺深度或目标报 TARGET_LOST，旧帧报 STALE_OBSERVATION。",
    "get_robot_state": "随时查询两臂关节位置、限位（rad）、速度（rad/s）、TCP、吸引状态、剩余仿真秒数和世界系工作范围（米）。",
    "get_tcp_pose": "随时查询右臂实测吸口位置 position_m（世界系米）和 quaternion_wxyz（世界系单位四元数）。局部 -Z 是吸入方向。",
    "move_to_pose": "右臂 TCP 直线到世界系绝对位置 [x,y,z] 米。可选世界系单位四元数 [w,x,y,z]，省略时保持姿态。速度 m/s。须整条路径可达并保持安全间隙。拒绝时 tcp 是实测位置，target 是未到达的目标。返回实测 TCP、误差及耗时。可能报 IK_FAILED、UNREACHABLE_TARGET、INSUFFICIENT_CLEARANCE 或 COLLISION_RISK。",
    "move_relative": "由实测 TCP 在世界系平移 [dx,dy,dz] 米，保持姿态。速度 m/s。须路径可达且安全。返回实测 TCP、误差和耗时。可能报 IK_FAILED、UNREACHABLE_TARGET、INSUFFICIENT_CLEARANCE 或 COLLISION_RISK。",
    "get_suction_state": "随时查询泵开关、强度、额定流量上限（mL/s）和有效半径（米）。不测量吸走量。",
    "set_suction": "enabled 布尔开关。开启须强度大于零且吸口安全。仅切换，不推进时间。泵开启期间运动和等待均可吸引，作用半径由 get_suction_state 返回。返回泵状态。可能报 COLLISION_RISK 或 ZERO_LEVEL。",
    "set_suction_level": "设置额定流量比例 0 至 1。零会关泵，非零不会自动开泵。返回强度和泵状态。越界报 INVALID_ARGUMENTS。",
    "wait": "保持当前关节目标和泵状态，按 duration_s 推进仿真秒数。返回实际时长与 TCP。不得超过剩余时间，否则报 EPISODE_LIMIT。",
    "check_motion_status": "随时读取最近一次运动、等待或撤离的结果。给出状态、耗时、误差及失败阶段。不会重试。",
    "check_collision": "随时查询当前接触对、保守间隙（米）、collision 和 unsafe。查询成功不等于安全。",
    "retreat": "关闭泵并沿世界 +Z 上撤至至少初始高度，速度 m/s。须路径安全。返回实测位姿，发生 COLLISION_RISK 时保持停机。",
}


def schemas():
    if DETAILS.keys() != ALL_TOOLS.keys():
        raise RuntimeError("工具定义不完整")
    return [
        dict(
            type="function",
            function=dict(name=k, description=DETAILS[k], parameters=deepcopy(v["parameters"])),
        )
        for k, v in ALL_TOOLS.items()
    ]


def valid(value, spec):
    kind = spec["type"]
    if kind == "array":
        return (
            type(value) is list
            and spec["minItems"] <= len(value) <= spec["maxItems"]
            and all(valid(x, spec["items"]) for x in value)
        )
    if kind == "string":
        return type(value) is str and 0 < len(value) <= 128
    if kind == "boolean":
        return type(value) is bool
    if type(value) not in (int, float) or kind == "integer" and type(value) is not int:
        return False
    return -1e8 < value < 1e8 and spec.get("minimum", -math.inf) <= value <= spec.get(
        "maximum", math.inf
    )


def validate(name, args):
    if type(name) is not str or name not in ALL_TOOLS:
        return "UNKNOWN_TOOL"
    spec = ALL_TOOLS[name]["parameters"]
    if (
        type(args) is not dict
        or not set(spec["required"]) <= args.keys() <= spec["properties"].keys()
    ):
        return "INVALID_ARGUMENTS"
    if not all(valid(v, spec["properties"][k]) for k, v in args.items()):
        return "INVALID_ARGUMENTS"
    if "quaternion_wxyz" in args and abs(math.hypot(*args["quaternion_wxyz"]) - 1) > 0.001:
        return "INVALID_ARGUMENTS"
    return None
