import os

os.environ.setdefault("MUJOCO_GL", "egl")
import unittest

from simulation.environment import tissue_path
from validation import geometry_checks


class TissueTest(unittest.TestCase):
    def test_real_insert(self):
        try:
            path = tissue_path()
        except FileNotFoundError:
            self.skipTest("没有本机 TissueLab 模型")
        result = geometry_checks(path)
        self.assertGreater(result["tissue_error_mm"]["count"], 0)
        # The nearest pixel can hit a neighbouring face. This checks pixel-scale
        # accuracy on static tissue, not an application-level safety tolerance.
        self.assertLess(result["tissue_error_mm"]["median"], result["nominal_pixel_pitch_mm"])
        self.assertLess(result["plane_normal_deg"]["p95"], 0.1)
