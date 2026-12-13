"""Regression tests for complementary observations with known ground truth."""

import cv2 as cv
import numpy as np

from fusion import View, recover
from imaging import scaled


class KnownMasks:
    """Use labelled occlusions to test registration independently of segmentation."""

    def detect(self, image):
        return (image.max(axis=2) == 0).astype(np.uint8)


def texture(seed):
    rng = np.random.default_rng(seed)
    raw = rng.integers(20, 235, (180, 240, 3), dtype=np.uint8)
    return cv.resize(raw, (640, 480), interpolation=cv.INTER_CUBIC).clip(10, 245)


truth = texture(72)
a, b = truth.copy(), truth.copy()
hole_a = np.s_[160:235, 235:300]
hole_b = np.s_[300:380, 90:175]
shared = np.s_[80:122, 370:422]
a[hole_a] = 0
b[hole_b] = 0
a[shared] = b[shared] = 0
detector = KnownMasks()
for ref, donor, missing, retained in [(a, b, hole_a, hole_b), (b, a, hole_b, hole_a)]:
    # Translation and a different aspect ratio are common with still/video pairs.
    other = cv.warpAffine(donor, np.float32([[1, 0, 18], [0, 1, 10]]), (688, 506))
    visible = 1 - detector.detect(ref)
    eligible = visible == 0
    eligible[:10] = False
    result, mask, owner, matches, reports = recover(
        ref,
        scaled(ref, 800),
        [View(1, 12, other), View(2, None, texture(37)), View(3, None, ref.copy())],
        detector,
        visible,
        visible,
        eligible,
    )
    assert len(matches) == 1 and matches[0].record["index"] == 1
    assert reports[-1]["reason"] == "重复画面" and reports[1]["reason"]
    assert not mask[shared].any() and not owner[shared].any()
    assert np.array_equal(result[retained], truth[retained])
    assert np.array_equal(result[visible > 0], ref[visible > 0])
    coverage = (owner[missing] == 1).mean()
    error = np.abs(result[missing].astype(float) - truth[missing]).mean()
    print(
        "Complementary region: coverage",
        round(float(coverage), 4),
        "mean colour error",
        round(float(error), 3),
    )
    assert coverage > 0.97 and error < 4
