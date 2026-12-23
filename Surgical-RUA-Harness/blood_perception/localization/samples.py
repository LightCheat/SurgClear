"""Bounded samples of one visible region. Only synchronized RGB-D data are used."""

import numpy as np

from .camera_geometry import backproject, project
from .point_cloud import estimate_normal


def surface_samples(frame, cloud, center, count):
    if not len(cloud):
        return []
    uv, z = project(cloud, frame.params)
    # Sample dense patches first, then cover the rest of the visible surface.
    from scipy.spatial import cKDTree

    density = cKDTree(cloud).query_ball_point(cloud, 0.004, return_length=True).astype(float)
    density /= max(1.0, density.max())
    nearest = np.full(len(cloud), np.inf)
    ids = []
    i = int(np.linalg.norm(cloud - center, axis=1).argmin())
    for _ in range(count):
        ids.append(i)
        nearest = np.minimum(nearest, np.linalg.norm(cloud - cloud[i], axis=1))
        score = np.minimum(nearest / 0.010, 1.0) * (0.4 + 0.6 * density)
        i = int(score.argmax())
        if nearest[i] < 0.003:
            break

    out = []
    for i in ids:
        p = cloud[i]
        n = estimate_normal(cloud, p, frame.params.position_world)
        u, v = np.rint(uv[i]).astype(int)
        k = int(np.ceil(0.009 * max(frame.params.fx, frame.params.fy) / z[i])) + 2
        y, x = np.mgrid[
            max(0, v - k) : min(frame.params.height, v + k + 1),
            max(0, u - k) : min(frame.params.width, u + k + 1),
        ]
        depth = frame.depth[y, x]
        valid = frame.params.valid_depth(depth)
        local = backproject(np.column_stack((x[valid], y[valid])), depth[valid], frame.params)
        around = np.linalg.norm(local[:, :2] - p[:2], axis=1) <= 0.005
        top = float(local[around, 2].max(initial=p[2]))
        out.append(
            dict(
                position_world=p.tolist(),
                surface_normal_world=None if n is None else n.tolist(),
                target_uv=[int(u), int(v)],
                nearby_top_m=top,
                density=float(density[i]),
            )
        )
    return out
