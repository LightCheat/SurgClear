"""Synchronous RGB-D snapshots, independent of any task labels or model weights."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .localization.camera_geometry import CameraParams


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    depth: np.ndarray
    params: CameraParams
    timestamp: float

    def __post_init__(self):
        shape = (self.params.height, self.params.width)
        if self.rgb.shape != (*shape, 3) or self.rgb.dtype != np.uint8:
            raise ValueError("RGB 应为与标定匹配的 H×W×3 uint8 数组")
        if self.depth.shape != shape or self.depth.dtype != np.float32:
            raise ValueError("深度应为与标定匹配的 H×W float32 数组，单位米")


class CameraInterface:
    """Call capture between simulation steps, under the caller's simulation lock.

    Accessors read one cached snapshot. Call capture() again after a step/reset.
    The optional prepare callback uploads dynamic assets before updating the scene.
    """

    def __init__(self, model, data, camera_id="abdomen", width=640, height=480, *, prepare=None):
        self.model, self.data = model, data
        self.index = model.camera(camera_id).id
        self.name = model.camera(self.index).name or str(self.index)
        if min(width, height) < 1:
            raise ValueError("相机分辨率必须为正")
        # Multisampled depth picks a subpixel sample on sloping surfaces.
        # Use a single pixel center for all passes in this context only.
        samples = model.vis.quality.offsamples
        try:
            model.vis.quality.offsamples = 0
            self.renderer = mj.Renderer(model, height=height, width=width)
        finally:
            model.vis.quality.offsamples = samples
        self.prepare = prepare
        self._last = None

    def _params(self):
        r = self.renderer
        # The classic renderer uses the average frustum for a mono frame; its
        # horizontal extent is fitted to the actual viewport aspect ratio.
        view = mj.mjv_averageCamera(*r.scene.camera)
        if view.orthographic:
            raise ValueError("仅支持透视相机")
        scale = r.height / (view.frustum_top - view.frustum_bottom)
        focal = scale * view.frustum_near
        return CameraParams(
            self.name,
            r.width,
            r.height,
            focal,
            focal,
            (r.width - 1) / 2 - scale * view.frustum_center,
            (r.height - 1) / 2 + scale * (view.frustum_top + view.frustum_bottom) / 2,
            self.data.cam_xpos[self.index].copy(),
            self.data.cam_xmat[self.index].reshape(3, 3).copy(),
            view.frustum_near,
            view.frustum_far,
        )

    def capture(self):
        stamp = float(self.data.time)
        r = self.renderer
        mj.mj_forward(self.model, self.data)
        if self.prepare:
            self.prepare(r)
        r.update_scene(self.data, camera=self.index)
        params = self._params()
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()  # classic Renderer already linearizes the GL buffer
        finally:
            r.disable_depth_rendering()
        if self.data.time != stamp:
            raise RuntimeError("采集期间仿真已推进，请在同一仿真锁内采集")
        self._last = Observation(rgb, depth, params, stamp)
        return self._last

    def _snapshot(self):
        return self._last if self._last is not None else self.capture()

    def get_rgb(self):
        return self._snapshot().rgb

    def get_depth(self):
        return self._snapshot().depth

    def get_camera_params(self):
        return self._snapshot().params

    def get_camera_intrinsics(self):
        p = self.get_camera_params()
        return {key: getattr(p, key) for key in ("width", "height", "fx", "fy", "cx", "cy")}

    def get_camera_extrinsics(self):
        p = self.get_camera_params()
        return {
            "position_world": p.position_world.copy(),
            "rotation_world": p.rotation_world.copy(),
        }

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
