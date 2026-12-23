import os

os.environ.setdefault("MUJOCO_GL", "egl")
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from blood_perception.camera_interface import CameraInterface
from blood_perception.dataset.annotation import capture_frame, get_blood_ground_truth
from blood_perception.dataset.blood_dataset import (
    collect,
    examples,
    load_frame,
    partitions,
)
from simulation.environment import tissue_path


class LabelsTest(unittest.TestCase):
    def test_nearest_geometry_not_color(self):
        model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <camera name="abdomen" pos="0 0 .5"/>
          <geom type="box" size="1 1 .01" rgba="1 0 0 1"/>
          <geom type="box" name="blood_film" pos="0 0 .05" size=".06 .04 .01" rgba="0 1 0 1"/>
          <geom type="box" pos="0 0 .12" size=".012 .05 .01"/>
        </worldbody></mujoco>""")
        d = mj.MjData(model)
        with CameraInterface(model, d, width=320, height=240) as camera:
            frame, gt = capture_frame(camera)
            self.assertTrue(gt.mask[120, 184])
            self.assertFalse(gt.mask[120, 160])  # occluding instrument
            self.assertFalse(gt.mask[120, 44])  # red background
            np.testing.assert_allclose(gt.points_world(frame)[:, 2], 0.06, atol=1e-6)
            mj.mj_step(model, d)
            with self.assertRaises(ValueError):
                get_blood_ground_truth(camera, frame)

    def test_splits(self):
        parts = partitions(40, 12)
        np.testing.assert_equal(parts, partitions(40, 12))
        self.assertEqual(sorted(np.concatenate(list(parts.values()))), list(range(40)))

    def test_reproducible_episode(self):
        try:
            tissue_path()
        except FileNotFoundError:
            self.skipTest("未安装本地 TissueLab 组织")
        with TemporaryDirectory() as tmp:
            records = []
            for run in ("a", "b"):
                root = Path(tmp) / run
                collect(root, count=3, frames=1, width=320, height=240)
                folder, key = examples(root, "train")[0]
                obs = load_frame(folder, key)
                with Image.open(folder / "masks" / f"{key}.png") as f:
                    mask = np.asarray(f)
                self.assertTrue(mask.any())
                self.assertAlmostEqual(obs.timestamp, 5)
                self.assertEqual(obs.depth.shape, mask.shape)
                records.append((obs, mask))
            np.testing.assert_array_equal(records[0][1], records[1][1])
            np.testing.assert_allclose(records[0][0].depth, records[1][0].depth, atol=1e-6)
            np.testing.assert_allclose(records[0][0].rgb, records[1][0].rgb, atol=1)
