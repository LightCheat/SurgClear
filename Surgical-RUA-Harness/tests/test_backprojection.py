"""Physical checks against rendered surfaces, including an independently placed mark."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import unittest

import mujoco as mj
import numpy as np

from blood_perception.camera_interface import CameraInterface
from blood_perception.localization.camera_geometry import (
    CameraParams,
    backproject,
    project,
)


def fixture():
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body name="rig" mocap="true" pos="0 0 .6">
          <camera name="scope" fovy="49"/>
        </body>
        <geom type="box" pos="0 0 -.01" size="2 2 .01" rgba=".3 .3 .3 1"/>
        <geom type="box" pos=".075 -.051 .03" size=".014 .014 .03" rgba=".9 .02 .02 1"/>
      </worldbody>
    </mujoco>""")
    return model, mj.MjData(model)


class CameraTest(unittest.TestCase):
    def test_plane_and_motion(self):
        model, data = fixture()
        with CameraInterface(model, data, "scope", 640, 480) as camera:
            f = camera.capture()
            self.assertEqual(f.timestamp, 0)
            self.assertIs(camera.get_rgb(), f.rgb)
            self.assertIs(camera.get_depth(), f.depth)
            self.assertAlmostEqual(
                camera.get_camera_intrinsics()["fx"], 240 / np.tan(np.deg2rad(24.5)), places=3
            )
            # Off-axis pixels on the same plane must still be 0.6 m deep.
            uv = np.array([[52, 70], [319, 239], [578, 402]])
            np.testing.assert_allclose(f.depth[uv[:, 1], uv[:, 0]], 0.6, atol=2e-6)
            data.mocap_pos[0] = [-0.045, 0.04, 0.54]
            data.mocap_quat[0] = [np.cos(0.095), 0, -np.sin(0.095), 0]
            mj.mj_step(model, data, nstep=25)
            moved = camera.capture()
            self.assertAlmostEqual(moved.timestamp, 0.05)
            np.testing.assert_allclose(f.params.position_world, [0, 0, 0.6])
            np.testing.assert_allclose(
                camera.get_camera_extrinsics()["position_world"], data.mocap_pos[0]
            )
            for obs in (f, moved):
                p = CameraParams.from_dict(obs.params.to_dict())
                target = np.array([0.075, -0.051, 0.06])
                pixel, z = project(target, p)
                u, v = np.rint(pixel).astype(int)
                self.assertGreater(int(obs.rgb[v, u, 0]), 3 * int(obs.rgb[v, u, 1]))
                measured = backproject([u, v], obs.depth[v, u], p)
                self.assertLess(np.linalg.norm(measured - target), z / p.fx)
                self.assertAlmostEqual(measured[2], 0.06, places=5)
                plane = backproject(uv, obs.depth[uv[:, 1], uv[:, 0]], p)
                np.testing.assert_allclose(plane[:, 2], 0, atol=2e-6)
                np.testing.assert_allclose(project(plane, p)[0], uv, atol=1e-7)

    def test_bad_depth(self):
        model, data = fixture()
        with CameraInterface(model, data, "scope", 320, 200) as camera:
            p = camera.get_camera_params()
            for z in (np.nan, 0, -1, p.far):
                with self.assertRaises(ValueError):
                    backproject([10, 20], z, p)


if __name__ == "__main__":
    unittest.main()
