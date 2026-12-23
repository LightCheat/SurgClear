"""Visible surface geometry from a single RGB-D observation, all lengths in metres."""

from dataclasses import dataclass

import cv2
import numpy as np

from .camera_geometry import backproject


@dataclass(frozen=True)
class Cloud:
    points: np.ndarray
    pixels: np.ndarray
    depths: np.ndarray
    valid_ratio: float


def extract_point_cloud(mask, depth, camera, *, max_jump=0.0025):
    """Use a local median to reject depth spikes. Retain raw measured depths."""
    if mask.shape != depth.shape or mask.shape != (camera.height, camera.width):
        raise ValueError("掩码、深度和标定分辨率必须一致")
    mask = np.asarray(mask, bool)
    count = np.count_nonzero(mask)
    valid = camera.valid_depth(depth) & mask
    ratio = np.count_nonzero(valid) / max(1, count)
    safe = np.where(valid, depth, 0.0).astype(np.float32)
    margin = cv2.erode(
        valid.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    median = cv2.medianBlur(safe, 3)
    # Exclude depth discontinuities on both sides of a fold or foreground edge.
    jump = np.zeros_like(valid)
    for axis in (0, 1):
        pair = np.abs(np.diff(safe, axis=axis)) > max_jump
        if axis == 0:
            jump[:-1] |= pair
            jump[1:] |= pair
        else:
            jump[:, :-1] |= pair
            jump[:, 1:] |= pair
    keep = margin & ~jump & (np.abs(safe - median) <= max_jump / 2)
    if np.count_nonzero(keep) < 6:
        # A 1 px erosion may erase a narrow streak. Keep only measured pixels
        # supported by other mask pixels at a consistent depth.
        neighbors = cv2.boxFilter(
            valid.astype(np.uint8), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        high = cv2.dilate(safe, np.ones((3, 3), np.uint8))
        low = cv2.erode(np.where(valid, safe, np.inf), np.ones((3, 3), np.uint8))
        keep |= valid & (neighbors >= 5) & ((high - low) <= max_jump)
    v, u = np.nonzero(keep)
    uv = np.column_stack([u, v])
    z = depth[v, u]
    return Cloud(backproject(uv, z, camera), uv, z, ratio)


def estimate_normal(points, target, camera_position, radius=0.004):
    """Fit a local tangent plane. Reject line-like or ambiguous neighbourhoods."""
    # A full 4 mm disc often spans both sides of an anatomical fold. Limit
    # the fit to nearby samples and retain the radius as a physical upper bound.
    distances = np.linalg.norm(points - target, axis=1)
    inside = np.flatnonzero(distances <= radius)
    if len(inside) > 16:
        inside = inside[np.argpartition(distances[inside], 15)[:16]]
    local = points[inside]
    if len(local) < 6:
        return None
    centered = local - local.mean(axis=0)
    eig, basis = np.linalg.eigh(centered.T @ centered)
    if eig[1] < 1e-12 or eig[0] > 0.5 * eig[1]:
        return None
    normal = basis[:, 0]
    if normal @ (camera_position - target) < 0:
        normal = -normal
    return normal


def localize(frame, mask, *, radius=0.004, max_jump=0.0025):
    """Return measurements and a point array separately from the agent response."""
    p = frame.params
    cloud = extract_point_cloud(mask, frame.depth, p, max_jump=max_jump)
    xyz = cloud.points
    out = dict(
        position_world=None,
        surface_normal_world=None,
        target_uv=None,
        depth_median=None,
        bounds_world=None,
        valid_depth_ratio=cloud.valid_ratio,
        point_count=len(xyz),
        status="insufficient_depth",
    )
    if not len(xyz):
        return out, xyz
    middle = np.median(xyz, axis=0)
    idx = int(np.argmin(np.linalg.norm(xyz - middle, axis=1)))
    target = xyz[idx]
    normal = estimate_normal(xyz, target, p.position_world, radius=radius)
    out.update(
        position_world=target.tolist(),
        target_uv=cloud.pixels[idx].tolist(),
        depth_median=float(np.median(cloud.depths)),
        bounds_world=[xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
        status="ok" if normal is not None else "insufficient_normal",
    )
    if normal is not None:
        out["surface_normal_world"] = normal.tolist()
    return out, xyz
