import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from blood_perception.segmentation.inference import BloodSegmenter
from blood_perception.segmentation.model import UNet
from blood_perception.segmentation.postprocess import connected_regions


class SegmentTest(unittest.TestCase):
    def test_separate_and_suppress(self):
        p = np.zeros((32, 64), np.float32)
        self.assertFalse(connected_regions(p).regions)
        p[0, 0] = 1
        p[4:10, 2:15] = 0.92
        p[19:24, 5:10] = 0.75
        result = connected_regions(p)
        self.assertEqual(len(result.regions), 2)
        self.assertEqual(result.regions[0]["area_pixels"], 78)
        self.assertAlmostEqual(result.regions[1]["confidence"], 0.75)
        self.assertEqual(result.regions[1]["centroid_uv"], [7.0, 21.0])
        self.assertEqual(result.labels[19, 7], 2)
        self.assertFalse(result.mask[0, 0])

    def test_cpu_load_and_non_multiple(self):
        with TemporaryDirectory() as tmp:
            name = Path(tmp) / "sample.pt"
            torch.save(dict(model=UNet(4).state_dict(), threshold=0.5, width=4), name)
            model = BloodSegmenter(name, "cpu")
            out = model.predict(np.zeros((45, 63, 3), np.uint8))
            self.assertEqual(out.probability.shape, (45, 63))
            self.assertTrue(((out.probability >= 0) & (out.probability <= 1)).all())
