"""Function-call schemas for vision only or vision with simulated PiPER control."""

from types import MappingProxyType

_FRAME = {"type": "integer", "minimum": 1, "description": "可选，拒绝已失效的帧号"}


def _tool(name, description, properties, required=()):
    return dict(
        type="function",
        name=name,
        description=description,
        parameters=dict(
            type="object",
            properties=properties,
            required=list(required),
            additionalProperties=False,
        ),
    )


TOOLS = MappingProxyType(
    {
        "observe_scene": _tool("observe_scene", "刷新观测，获取 RGB 图像、相机名、时间和帧号", {}),
        "detect_blood": _tool(
            "detect_blood", "从当前帧 RGB 分割血液，返回掩码、覆盖率和区域", {"frame_id": _FRAME}
        ),
        "localize_blood": _tool(
            "localize_blood",
            "在同一帧定位指定区域，返回米制世界坐标和朝向相机的可见表面法向量",
            {
                "target_id": {"type": "string"},
                "frame_id": _FRAME,
                "sample_count": dict(
                    type="integer",
                    minimum=0,
                    maximum=16,
                    description="可选，返回同一区域的可见表面采样点、法向和邻域高度",
                ),
            },
            ("target_id",),
        ),
    }
)


def _array(n, description):
    return dict(
        type="array", items={"type": "number"}, minItems=n, maxItems=n, description=description
    )


_SPEED = dict(
    type="number", minimum=0.002, maximum=0.08, default=0.055, description="TCP 线速度上限，米/秒"
)
CONTROL_TOOLS = MappingProxyType(
    {
        "get_robot_state": _tool(
            "get_robot_state", "查询双臂关节、右臂 TCP、工作空间、限制、碰撞及吸引状态", {}
        ),
        "get_tcp_pose": _tool(
            "get_tcp_pose", "查询右臂吸口在世界系下的实际位置（米）和 wxyz 四元数", {}
        ),
        "move_to_pose": _tool(
            "move_to_pose",
            "按直线移动右臂吸口。姿态默认保持，返回实际误差与吸走量",
            {
                "position_m": _array(3, "世界坐标 [x,y,z]，米"),
                "quaternion_wxyz": _array(4, "世界系单位四元数 [w,x,y,z]，吸口轴为局部 -Z"),
                "speed_m_s": _SPEED,
            },
            ("position_m",),
        ),
        "move_relative": _tool(
            "move_relative",
            "从实测 TCP 沿世界坐标轴平移并保持姿态",
            {"delta_m": _array(3, "世界系位移 [dx,dy,dz]，米"), "speed_m_s": _SPEED},
            ("delta_m",),
        ),
        "retreat": _tool(
            "retreat", "先关泵，再沿世界 +Z 撤至至少初始安全高度", {"speed_m_s": _SPEED}
        ),
        "check_collision": _tool("check_collision", "查询当前接触、保守间隙和安全状态", {}),
        "check_motion_status": _tool(
            "check_motion_status", "查询最近一次运动、撤离或等待的执行结果", {}
        ),
        "set_suction": _tool(
            "set_suction",
            "开启或关闭吸引泵，单独切换不推进时间",
            {"enabled": {"type": "boolean"}},
            ("enabled",),
        ),
        "set_suction_level": _tool(
            "set_suction_level",
            "设置额定流量比例。零会关泵，提高比例不会自行开泵",
            {"level": {"type": "number", "minimum": 0, "maximum": 1}},
            ("level",),
        ),
        "wait": _tool(
            "wait",
            "保持姿态和泵状态，推进指定仿真秒数，返回实测吸走量",
            {"duration_s": {"type": "number", "minimum": 0.002}},
            ("duration_s",),
        ),
        "get_suction_state": _tool(
            "get_suction_state", "查询泵开关、强度、流量上限和最近动作及累计吸走量", {}
        ),
    }
)
ALL_TOOLS = MappingProxyType({**TOOLS, **CONTROL_TOOLS})
