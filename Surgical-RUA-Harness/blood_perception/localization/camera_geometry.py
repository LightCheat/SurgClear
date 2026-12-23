"""Pixel centers are integers, v grows down, MuJoCo camera axes are right/up/back."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CameraParams:
    camera_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    position_world: np.ndarray
    rotation_world: np.ndarray
    near: float
    far: float

    def to_dict(self):
        values = asdict(self)
        for key in ("position_world", "rotation_world"):
            values[key] = values[key].tolist()
        return values

    @classmethod
    def from_dict(cls, values):
        return cls(
            **{
                **values,
                "position_world": np.array(values["position_world"], float),
                "rotation_world": np.array(values["rotation_world"], float),
            }
        )

    def valid_depth(self, z):
        # Pixels on the far clip plane have no observed surface.
        return np.isfinite(z) & (z >= self.near) & (z < self.far * (1 - 1e-4))


def backproject(uv, depth, camera):
    """Axial depth in metres. Accepts a single (u, v) or a batch (..., 2)."""
    pix = np.asarray(uv, dtype=float)
    z = np.asarray(depth, dtype=float)
    if pix.shape != z.shape + (2,):
        raise ValueError("像素与深度数量不匹配")
    if not camera.valid_depth(z).all():
        raise ValueError("深度无效或不在相机裁剪范围内")
    x = (pix[..., 0] - camera.cx) * z / camera.fx
    y = (pix[..., 1] - camera.cy) * z / camera.fy
    local = np.stack([x, -y, -z], axis=-1)
    return local @ camera.rotation_world.T + camera.position_world


def project(points_world, camera):
    local = (np.asarray(points_world, float) - camera.position_world) @ camera.rotation_world
    z = -local[..., 2]
    if (z <= 0).any():
        raise ValueError("目标在相机后方")
    uv = np.stack(
        [camera.cx + camera.fx * local[..., 0] / z, camera.cy - camera.fy * local[..., 1] / z],
        axis=-1,
    )
    return uv, z
