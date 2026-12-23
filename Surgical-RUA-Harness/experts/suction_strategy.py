"""Choose one point per fresh observation. Recompute coverage after each withdrawal."""

import numpy as np


def choose_sample(target, mode, history):
    samples = target["samples"]
    if mode == "single":
        return samples[0]

    def score(s):
        p = np.array(s["position_world"])
        nearest = min((np.linalg.norm(p - q) for q in history), default=0.02)
        ridge = max(0.0, s["nearby_top_m"] - p[2] - 0.003)
        return (
            s["density"]
            + 0.14 * (s is samples[0])
            + 0.35 * min(1.0, nearest / 0.012)
            - 1.1 * (nearest < 0.004)
            - min(2.0, ridge / 0.008)
        )

    return max(samples, key=score)


def dwell(target):
    return float(np.clip(0.42 + 0.00026 * target["area_pixels"], 0.45, 1.15).round(3))
