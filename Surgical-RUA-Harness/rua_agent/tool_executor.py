"""Single validated entry to the same fourteen functions used by the visual expert."""

import io

from PIL import Image

from trajectory_collection.trajectory_schema import public

from .observation_manager import ObservationManager
from .tool_schema import validate

ERRORS = {
    "ik_unreachable": "IK_FAILED",
    "workspace_limit": "UNREACHABLE_TARGET",
    "joint_limit": "UNREACHABLE_TARGET",
    "tilt_limit": "UNREACHABLE_TARGET",
    "clearance_limit": "INSUFFICIENT_CLEARANCE",
    "collision": "COLLISION_RISK",
    "invalid_argument": "INVALID_ARGUMENTS",
    "invalid_quaternion": "INVALID_ARGUMENTS",
    "speed_limit": "SPEED_LIMIT",
}
MOTIONS = {"move_to_pose", "move_relative", "retreat", "wait"}
PROTECTION = {
    "clearance_limit",
    "collision",
    "workspace_limit",
    "joint_limit",
    "tilt_limit",
    "ik_unreachable",
    "speed_limit",
    "tracking_error",
    "invalid_state",
}


def display(value):
    if isinstance(value, float):
        return round(value, 7)
    if isinstance(value, list):
        return [display(v) for v in value]
    if isinstance(value, dict):
        return {
            k: display(v)
            for k, v in value.items()
            if k not in ("episode", "bounds_world", "label_value")
        }
    return value


class ToolExecutor:
    def __init__(self, invoke):
        self.invoke = invoke
        self.observation = ObservationManager()

    def execute(self, cmd, turn):
        name, args = cmd["name"], cmd["arguments"]
        error = validate(name, args) or self.observation.check(name, args)
        if error:
            return dict(ok=False, error=error), None, False
        result = public(
            self.invoke(
                name, args, dict(source="model", round=turn, phase=name, reason_code="model_call")
            )
        )
        result.setdefault("ok", True)
        image = None
        if "rgb" in result:
            buf = io.BytesIO()
            Image.fromarray(result.pop("rgb")).save(buf, format="PNG", compress_level=2)
            image = buf.getvalue()
        result.pop("mask", None)
        if not result["ok"]:
            code = result["code"]
            result["error"] = ERRORS.get(code, code.upper())
        if name == "localize_blood" and not result.get("position_world"):
            result.update(ok=False, error="TARGET_LOST")
        self.observation.update(name, result)
        return display(result), image, True
