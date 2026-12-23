import unittest

import numpy as np

from blood_perception.camera_interface import Observation
from blood_perception.localization.camera_geometry import CameraParams, project
from blood_perception.localization.point_cloud import estimate_normal, localize


def ring():
    p = CameraParams(
        "test", 128, 96, 200.0, 200.0, 63.5, 47.5, np.array([0.1, 0.07, 0.5]), np.eye(3), 0.01, 2.0
    )
    v, u = np.mgrid[:96, :128]
    r2 = (u - 60) ** 2 + (v - 48) ** 2
    mask = (r2 < 36**2) & (r2 > 16**2)
    # Independent tilted plane equation n dot (X-X0) = 0.
    normal = np.array([0.16, -0.24, 1.0])
    normal /= np.linalg.norm(normal)
    depth = (0.21 / (1 - 0.16 * (u - p.cx) / p.fx - 0.24 * (v - p.cy) / p.fy)).astype("f")
    obs = Observation(np.zeros((96, 128, 3), np.uint8), depth, p, 0.0)
    return obs, mask, normal


class LocalizationTest(unittest.TestCase):
    def test_concavity_and_outliers(self):
        obs, mask, normal = ring()
        obs.depth[20:24, 58:62] = np.nan
        obs.depth[46:50, 34:36] = 0.0
        obs.depth[42, 33] = 0.08
        target, cloud = localize(obs, mask, radius=0.009)
        self.assertEqual(target["status"], "ok")
        self.assertLess(target["valid_depth_ratio"], 1)
        self.assertTrue(np.isfinite(cloud).all())
        self.assertTrue((cloud[:, 2] < 0.35).all())
        xyz = target["position_world"]
        self.assertTrue((cloud == xyz).all(axis=1).any())
        u, v = target["target_uv"]
        self.assertTrue(mask[v, u])
        np.testing.assert_allclose(project(xyz, obs.params)[0], [u, v], atol=1e-7)
        np.testing.assert_allclose(target["surface_normal_world"], normal, atol=1e-5)

    def test_no_data(self):
        obs, mask, _ = ring()
        obs.depth[:] = np.nan
        for region in (mask, ~mask & mask):
            out, points = localize(obs, region)
            self.assertEqual(len(points), 0)
            self.assertIsNone(out["position_world"])
            self.assertIsNone(out["surface_normal_world"])
        self.assertIsNone(estimate_normal(np.ones((20, 3)), np.ones(3), np.zeros(3)))
