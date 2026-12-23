"""Privileged segmentation pass for simulated data generation and evaluation only."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from ..localization.camera_geometry import backproject


@dataclass(frozen=True)
class GroundTruth:
    mask: np.ndarray
    timestamp: float

    def points_world(self, frame):
        if self.timestamp != frame.timestamp or self.mask.shape != frame.depth.shape:
            raise ValueError("标注和观测不同步")
        v, u = np.nonzero(self.mask & frame.params.valid_depth(frame.depth))
        return backproject(np.column_stack([u, v]), frame.depth[v, u], frame.params)


def get_blood_ground_truth(camera, frame):
    """Use the last rendered scene, preserving occlusion by tissue and instruments."""
    if camera._last is not frame or frame.timestamp != camera.data.time:
        raise ValueError("需要刚采集的同一帧")
    m, r = camera.model, camera.renderer
    ids = [
        i
        for i in range(m.ngeom)
        if m.geom(i).name == "blood_film" or m.geom(i).name.startswith("drop_")
    ]
    if not ids:
        raise ValueError("没有可标注的 blood_film 或 drop_* 几何体")
    r.enable_segmentation_rendering()
    try:
        labels = r.render()
    finally:
        r.disable_segmentation_rendering()
    visible = (labels[..., 1] == mj.mjtObj.mjOBJ_GEOM) & np.isin(labels[..., 0], ids)
    return GroundTruth(visible, frame.timestamp)


def capture_frame(camera):
    frame = camera.capture()
    return frame, get_blood_ground_truth(camera, frame)
