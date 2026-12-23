"""End-to-end execution with the trained local checkpoint and an independent oracle."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import unittest
from pathlib import Path

import numpy as np

from blood_perception.dataset.annotation import get_blood_ground_truth
from blood_perception.localization.camera_geometry import project
from blood_perception.segmentation.inference import BloodSegmenter
from demo import inspect_frame
from simulation.environment import film_camera, make_scenario, tissue_path
from surgical_rua_harness import SurgicalRUAHarness


class PipelineTest(unittest.TestCase):
    def test_live_and_clean(self):
        checkpoint = Path(__file__).resolve().parents[1] / "checkpoints/blood_unet.pt"
        if not checkpoint.is_file():
            self.skipTest("未安装本地预训练模型")
        try:
            path = tissue_path()
        except FileNotFoundError:
            self.skipTest("未安装本地 TissueLab 组织")
        segmenter = BloodSegmenter(checkpoint, "cpu")
        scene = make_scenario(path, seed=40)
        from scenario_generator.generator import Options

        with film_camera(scene) as camera:
            harness = SurgicalRUAHarness(camera.capture, segmenter)
            scene.step(5.0)
            state, result, marked = inspect_frame(camera, harness)
            frame = state.frame
            truth = get_blood_ground_truth(camera, frame)
            self.assertTrue(np.any(marked != frame.rgb))
            self.assertTrue((truth.mask & state.segmentation.mask).any())
            target = next(t for t in result["targets"] if t["status"] == "ok")
            uv, _ = project(target["position_world"], frame.params)
            u, v = np.rint(uv).astype(int)
            self.assertTrue(truth.mask[v, u])
            matched = next(r for r in result["regions"] if r["id"] == target["target_id"])
            self.assertEqual(state.segmentation.labels[v, u], matched["label_value"])
            scene.reset(seed=40, options=Options(kind="clean", seconds=5))
            scene.step(0.5)
            state, result, _ = inspect_frame(camera, harness)
            self.assertFalse(result["detected"])
            self.assertFalse(get_blood_ground_truth(camera, state.frame).mask.any())
