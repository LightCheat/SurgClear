"""Target ordering independent of source, U-Net or privileged simulator."""

import numpy as np

STRATEGIES = ("largest_first", "nearest_first", "confidence_first", "weighted_score")


def rank_targets(targets, tcp, strategy="weighted_score", weights=(0.5, 0.3, 0.2)):
    if not targets:
        return []
    distances = np.linalg.norm(np.array([t["position_world"] for t in targets]) - tcp, axis=1)
    areas = np.array([t["area_pixels"] for t in targets], float)
    confidence = np.array([t["confidence"] for t in targets])
    a, d, c = weights
    scores = {
        "largest_first": areas,
        "nearest_first": -distances,
        "confidence_first": confidence,
        "weighted_score": a * areas / max(1.0, areas.max())
        - d * distances / max(1e-9, distances.max())
        + c * confidence,
    }
    ranked = [
        dict(t, score=float(score), distance_m=float(dist))
        for t, score, dist in zip(targets, scores[strategy], distances, strict=True)
    ]
    return sorted(ranked, key=lambda t: (-t["score"], t["target_id"]))
