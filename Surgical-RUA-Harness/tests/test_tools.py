import json
import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from blood_perception.segmentation.postprocess import connected_regions
from surgical_rua_harness import TOOLS, SurgicalRUAHarness
from tests.test_localization import ring


class ToolsTest(unittest.TestCase):
    def test_agent_boundary_and_stale_frame(self):
        f, mask, _ = ring()
        capture = Mock(side_effect=[f, replace(f, timestamp=0.2), replace(f, timestamp=0.4)])
        predictor = Mock()
        predictor.predict.side_effect = [
            connected_regions(m.astype("f"))
            for m in (mask, np.roll(mask, 1, axis=0), np.zeros_like(mask))
        ]
        tools = SurgicalRUAHarness(capture, predictor, normal_radius_m=0.009)
        self.assertEqual(set(TOOLS), {"observe_scene", "detect_blood", "localize_blood"})
        with self.assertRaises(ValueError):
            tools.call("get_blood_ground_truth")
        with self.assertRaises(RuntimeError):
            tools.detect_blood()
        obs = tools.call("observe_scene")
        self.assertTrue(obs["rgb"].startswith("data:image/png;base64,"))
        self.assertNotIn("depth", obs)
        with self.assertRaises(RuntimeError):
            tools.localize_blood("blood_001")
        det = tools.call("detect_blood", frame_id=1)
        self.assertTrue(det["mask"].startswith("data:image/png;base64,"))
        name = det["regions"][0]["id"]
        t = tools.call("localize_blood", target_id=name, frame_id=1)
        self.assertEqual(t["status"], "ok")
        json.dumps([obs, det, t, list(TOOLS.values())], allow_nan=False)
        self.assertEqual(tools.manager.point_cloud(name).shape, (t["point_count"], 3))
        self.assertEqual(len(tools.manager.get_blood_targets(require_normal=True)), 1)
        self.assertEqual(capture.call_count, 1)
        self.assertEqual(predictor.predict.call_count, 1)
        self.assertIs(predictor.predict.call_args.args[0], f.rgb)
        tools.observe_scene()
        self.assertEqual(tools.detect_blood()["regions"][0]["id"], name)
        with self.assertRaises(ValueError):
            tools.localize_blood(name, 1)
        tools.observe_scene()
        self.assertFalse(tools.detect_blood()["detected"])
        with self.assertRaises(ValueError):
            tools.localize_blood(name)
