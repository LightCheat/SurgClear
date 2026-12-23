"""Short-term 2D IDs for consecutive views. No identity claims across occlusion."""

import numpy as np


class BloodTracker:
    def __init__(self):
        self.previous = None
        self.serial = 0

    def update_targets(self, result, frame):
        labels = result.labels
        key = (frame.params.camera_id, labels.shape)
        ids = {}
        if self.previous is not None:
            last_key, stamp, old, names = self.previous
            if key == last_key and frame.timestamp > stamp:
                # Sparse overlap table. After splits/merges the strongest match keeps its ID.
                both = (old > 0) & (labels > 0)
                prior = np.bincount(old.ravel())
                current = np.bincount(labels.ravel())
                pairs, counts = np.unique(
                    np.stack([old[both], labels[both]], axis=1), axis=0, return_counts=True
                )
                matches = []
                for (a, b), n in zip(pairs, counts, strict=True):
                    iou = n / (prior[a] + current[b] - n)
                    if iou >= 0.2:
                        matches.append((iou, a, b))
                used = set()
                for _, a, b in sorted(matches, reverse=True):
                    if a not in used and b not in ids:
                        ids[b] = names[a]
                        used.add(a)
        regions = []
        for b, region in enumerate(result.regions, 1):
            if b not in ids:
                self.serial += 1
                ids[b] = f"blood_{self.serial:03d}"
            regions.append({**region, "id": ids[b], "label_value": b})
        self.previous = key, frame.timestamp, labels, ids
        return regions
