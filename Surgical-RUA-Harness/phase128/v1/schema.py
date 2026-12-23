"""Local schema extension. The original registry is never modified."""

from copy import deepcopy

from rua_agent.tool_schema import schemas
from rua_agent.tool_schema import validate as atomic_validate
from surgical_rua_harness.tool_registry import ALL_TOOLS

NAMES = (
    "observe_and_detect",
    "move_and_report",
    "suction_for_duration",
    "retreat_and_verify",
)
MODES = {"absolute": "move_to_pose", "relative": "move_relative"}


def _params(atom):
    params = deepcopy(ALL_TOOLS[atom]["parameters"])
    # Units/axes are shared with the atomic schemas in the same template.
    for spec in params["properties"].values():
        spec.pop("description", None)
    return params


def _tool(name, description, params):
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": params},
    }


def tools(enabled):
    registry = schemas()
    if not enabled:
        return registry
    motion = _params("move_to_pose")
    motion["properties"].update(_params("move_relative")["properties"])
    motion["properties"]["mode"] = {"type": "string", "enum": list(MODES)}
    motion["required"] = ["mode"]
    motion["oneOf"] = [
        {
            "properties": {"mode": {"const": "absolute"}, "delta_m": False},
            "required": ["position_m"],
        },
        {
            "properties": {
                "mode": {"const": "relative"},
                "position_m": False,
                "quaternion_wxyz": False,
            },
            "required": ["delta_m"],
        },
    ]
    registry.extend(
        [
            _tool(
                NAMES[0], "观察并检测同帧，返回RGB及区域。", _params("observe_scene")
            ),
            _tool(
                NAMES[1],
                "世界系 absolute 绝对或 relative 相对运动一次，再查运动状态及碰撞。参数同原子。",
                motion,
            ),
            _tool(
                NAMES[2],
                "泵已知关闭时按现有强度开泵、等待指定秒数、关泵。",
                _params("wait"),
            ),
            _tool(NAMES[3], "撤离后查泵及碰撞，不含视觉复查。", _params("retreat")),
        ]
    )
    return registry


def validate(name, args, enabled=True):
    """Match atomic validation exactly, including argument ranges and unit quaternion."""
    if not enabled or name not in NAMES:
        return atomic_validate(name, args)
    if type(args) is not dict:
        return "INVALID_ARGUMENTS"
    if name == "move_and_report":
        mode = args.get("mode")
        if type(mode) is not str or mode not in MODES:
            return "INVALID_ARGUMENTS"
        return atomic_validate(
            MODES[mode], {k: v for k, v in args.items() if k != "mode"}
        )
    return atomic_validate(
        {
            "observe_and_detect": "observe_scene",
            "suction_for_duration": "wait",
            "retreat_and_verify": "retreat",
        }[name],
        args,
    )
