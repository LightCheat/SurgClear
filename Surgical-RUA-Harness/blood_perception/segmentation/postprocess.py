from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Segmentation:
    probability: np.ndarray
    labels: np.ndarray
    regions: list

    @property
    def mask(self):
        return self.labels > 0


def connected_regions(probability, threshold=0.5, min_pixels=12):
    if not 0 < threshold < 1 or min_pixels < 1:
        raise ValueError("分割阈值应在 (0,1) 之间，最小面积至少为 1")
    n, labels, stats, centers = cv2.connectedComponentsWithStats(
        (probability >= threshold).astype(np.uint8), connectivity=8
    )
    sums = np.bincount(labels.ravel(), weights=probability.ravel(), minlength=n)
    keep = sorted((i for i in range(1, n) if stats[i, 4] >= min_pixels), key=lambda i: -stats[i, 4])
    mapping = np.zeros(n, np.int32)
    regions = []
    for j, i in enumerate(keep, 1):
        x, y, w, h, count = stats[i].tolist()
        mapping[i] = j
        regions.append(
            dict(
                id=f"blood_{j:03d}",
                area_pixels=count,
                bbox_xywh=[x, y, w, h],
                centroid_uv=centers[i].tolist(),
                confidence=float(sums[i] / count),
            )
        )
    return Segmentation(probability, mapping[labels], regions)
