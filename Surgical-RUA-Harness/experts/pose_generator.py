"""Convert a visible patch into waypoints. The controller owns IK and collision checks."""

import numpy as np
from scipy.spatial.transform import Rotation


def waypoints(sample, limits, retry=0):
    p = np.array(sample["position_world"])
    normal = sample["surface_normal_world"]
    n = np.array(normal if normal is not None else [0, 0, 1.0], float)
    n /= max(np.linalg.norm(n), 1e-12)
    # Local -Z faces the patch. Use a small tilt and keep roll close to the home pose.
    axis = np.cross([0, 0, 1.0], n)
    tilt = min(
        float(np.arccos(np.clip(n[2], -1, 1))),
        limits["tilt_rad"] * 0.6,
        0.065 if not retry else 0.0,
    )
    rot = Rotation.from_rotvec(tilt * axis / max(1e-12, np.linalg.norm(axis)))
    direction = rot.apply([0, 0, 1])
    gap = np.clip(
        max(0.004, sample["nearby_top_m"] - p[2] + 0.0026) + 0.0028 * retry, 0.004, 0.0115
    )
    suction = p + direction * gap
    approach = p + direction * max(0.019, gap + 0.008)
    return dict(
        approach=approach.tolist(),
        suction=suction.tolist(),
        quaternion=np.roll(rot.as_quat(), 1).tolist(),
    )
