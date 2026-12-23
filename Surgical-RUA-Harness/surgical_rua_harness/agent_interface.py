"""Synchronized perception and optional atomic, simulation-only control tools."""

from base64 import b64encode
from inspect import signature
from io import BytesIO

from PIL import Image

from blood_perception.perception_manager import PerceptionManager

from .tool_registry import ALL_TOOLS, CONTROL_TOOLS, TOOLS


def png_uri(array):
    buf = BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")


class SurgicalRUAHarness:
    def __init__(self, capture, segmenter, *, controller=None, **geometry):
        self._capture = capture
        self.manager = PerceptionManager(segmenter, **geometry)

        self._controller = controller
        self.registry = ALL_TOOLS if controller is not None else TOOLS
        self._revision = self._episode = None

    def _sync(self):
        c = self._controller
        if c is not None and self._revision != c.revision:
            self.manager.invalidate(reset_tracker=self._episode != c.episode)
            self._revision, self._episode = c.revision, c.episode

    def observe_scene(self):
        self._sync()
        return self.manager.observe(self._capture())

    def detect_blood(self, frame_id=None):
        self._sync()
        return self.manager.detect(frame_id)

    def localize_blood(self, target_id, frame_id=None, sample_count=0):
        self._sync()
        return self.manager.localize(target_id, frame_id, sample_count)

    def _control(self, name, *args):
        if self._controller is None:
            raise RuntimeError("当前只启用了视觉工具")
        try:
            return getattr(self._controller, name)(*args)
        finally:
            self._sync()

    def get_robot_state(self):
        return self._control("get_robot_state")

    def get_tcp_pose(self):
        return self._control("get_tcp_pose")

    def move_to_pose(self, position_m, quaternion_wxyz=None, speed_m_s=0.055):
        return self._control("move_to_pose", position_m, quaternion_wxyz, speed_m_s)

    def move_relative(self, delta_m, speed_m_s=0.055):
        return self._control("move_relative", delta_m, speed_m_s)

    def set_suction(self, enabled):
        return self._control("set_suction", enabled)

    def set_suction_level(self, level):
        return self._control("set_suction_level", level)

    def wait(self, duration_s):
        return self._control("wait", duration_s)

    def get_suction_state(self):
        return self._control("get_suction_state")

    def check_motion_status(self):
        return self._control("check_motion_status")

    def check_collision(self):
        return self._control("check_collision")

    def retreat(self, speed_m_s=0.055):
        return self._control("retreat", speed_m_s)

    def call(self, name, **arguments):
        """JSON-compatible transport. Supply the PNG data URI to the VLM's image input."""
        if name not in self.registry:
            raise ValueError(f"未注册的工具 {name}")
        method = getattr(self, name)
        if name in CONTROL_TOOLS:
            try:
                signature(method).bind(**arguments)
            except TypeError:
                return dict(ok=False, code="invalid_argument", action=name)
        response = method(**arguments)
        for key in ("rgb", "mask"):
            if key in response:
                response[key] = png_uri(response[key])
        return response
