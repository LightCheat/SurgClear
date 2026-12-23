"""Phase 7/8 regression tests on the local MuJoCo + TissueLab scene."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from simulation.control import PiperController
from simulation.environment import ROOT, film_camera
from surgical_rua_harness import ALL_TOOLS, CONTROL_TOOLS, SurgicalRUAHarness
from tests.test_localization import ring

FIXTURE = ROOT.parent / "TissueLab/asset/20261214_020106/mujoco/scene.xml"


class IntakeTest(unittest.TestCase):
    def test_axis_and_tissue_occlusion(self):
        from simulation.piper_scene import IntakeFilm

        bed = np.zeros((25, 25))
        film = IntakeFilm(bed, 1.0, (12, 12), 0.0, 20.0)
        film.intake_axis = np.array([0.2, 0.0, -np.sqrt(0.96)])
        tip = np.array([0.0, 0.0, 3.0])
        xyz = np.array([[8.0, 0.0, 2.0], [-8.0, 0.0, 2.0], [0.0, 9.0, 1.0], [0.0, 2.0, 4.0]])
        bed[16, 12] = 6.0
        weights = film.weights(tip, xyz, 14.0)
        self.assertGreater(weights[0], 0.0)
        np.testing.assert_array_equal(weights[1:], 0.0)


@unittest.skipUnless(FIXTURE.exists(), "需安装对应的 TissueLab 高度场样例")
class ControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = PiperController(FIXTURE, seed=12, seconds=13, difficulty="easy")

    def setUp(self):
        self.robot.reset(12)
        self.c = self.robot
        frame, _, _ = ring()
        self.t = SurgicalRUAHarness(lambda: frame, None, controller=self.c)

    def test_registry_arguments_and_hidden_state(self):
        self.assertEqual(len(CONTROL_TOOLS), 11)
        self.assertIs(self.t.registry, ALL_TOOLS)
        self.assertEqual(len(ALL_TOOLS), 14)
        self.assertEqual(self.t.get_robot_state()["controlled_arm"], "right")
        for name in ("reset", "suction_blood_region", "get_blood_ground_truth", "_control"):
            with self.assertRaises(ValueError):
                self.t.call(name)
        result = [
            self.t.call(name, **args)
            for name, args in [
                ("wait", {}),
                ("wait", {"duration_s": True}),
                ("wait", {"duration_s": -1}),
                ("move_to_pose", {"position_m": [0, 0]}),
                ("move_relative", {"delta_m": [[1], 2, 3]}),
                ("move_relative", {"delta_m": [0, float("nan"), 0]}),
                ("move_relative", {"delta_m": [0, 0, 0], "ignore_limits": True}),
                ("set_suction", {"enabled": 1}),
                ("set_suction_level", {"level": 1.1}),
                ("set_suction_level", {"level": float("inf")}),
            ]
        ]
        self.assertTrue(all(not r["ok"] for r in result))
        self.assertEqual(self.c.d.time, 0.0)
        rendered = json.dumps(
            [result, self.t.call("get_robot_state"), list(ALL_TOOLS.values())], allow_nan=False
        )
        for field in ("remaining_ml", "emitted_ml", "source_x_mm", "ground_truth", "blood_ml"):
            self.assertNotIn(field, rendered)

    def test_tracking_and_orientation(self):
        state = self.t.get_robot_state()
        goal = [0.038, -0.032, 0.978]
        q = [np.cos(0.035), 0, 0, np.sin(0.035)]
        with patch.object(
            self.c.scene.piper, "place", side_effect=AssertionError("演示 IK 重新摆放")
        ):
            status = self.t.call("move_to_pose", position_m=goal, quaternion_wxyz=q, speed_m_s=0.06)
            self.assertTrue(status["ok"], status)
            self.assertGreater(status["elapsed_s"], 0)
            self.assertLessEqual(status["peak_speed_m_s"], 0.06)
            self.assertLessEqual(status["peak_joint_rad_s"], 1.2)
            self.assertLessEqual(status["peak_angular_rad_s"], 0.8)
            self.assertLess(status["angle_error_rad"], 0.001)
            np.testing.assert_allclose(self.c.d.site("suction_tip").xpos, goal, atol=0.00015)
            new = self.t.get_robot_state()
            self.assertNotEqual(
                new["arms"]["right"]["position_rad"], state["arms"]["right"]["position_rad"]
            )
            np.testing.assert_allclose(
                new["arms"]["left"]["position_rad"],
                state["arms"]["left"]["position_rad"],
                atol=1e-7,
            )
            r = self.t.move_relative([0, 0, -0.012])
            self.assertTrue(r["ok"], r)
            self.assertEqual(self.t.check_motion_status(), r)
            np.testing.assert_allclose(
                r["target"]["position_m"], np.array(new["tcp"]["position_m"]) - [0, 0, 0.012]
            )
            self.assertGreaterEqual(r["min_clearance_m"], 0.001)
            self.assertAlmostEqual(self.c.scene.film.time, self.c.d.time)

    def test_short_stroke_and_immediate_retreat(self):
        for speed in (0.03, 0.055, 0.08):
            with self.subTest(speed=speed):
                down = self.t.move_relative([0, 0, -0.005], speed)
                self.assertTrue(down["ok"], down)
                self.assertLessEqual(down["peak_speed_m_s"], speed)
                up = self.t.retreat()
                self.assertTrue(up["ok"], up)
                self.assertLessEqual(up["peak_speed_m_s"], 0.055)
                self.assertAlmostEqual(up["tcp"]["position_m"][2], self.c.home_z, delta=0.00015)

    def test_ik_and_limits_do_not_advance_time(self):
        before = self.c.d.qpos.copy()
        p = self.t.get_tcp_pose()["position_m"]
        for code, result in [
            ("workspace_limit", self.t.move_relative([1, 0, 0])),
            ("speed_limit", self.t.move_relative([0, 0, -0.01], 0.081)),
            ("invalid_quaternion", self.t.move_to_pose(p, [0] * 4)),
            ("tilt_limit", self.t.move_to_pose(p, [0, 1, 0, 0])),
            ("ik_unreachable", self.t.move_to_pose([0.038, -0.032, 0.978], [0, 0, 0, 1])),
            ("episode_limit", self.t.wait(13.1)),
        ]:
            self.assertEqual(result["code"], code)
            self.assertEqual(result["elapsed_s"], 0.0)
        np.testing.assert_array_equal(before, self.c.d.qpos)
        self.assertFalse(self.t.check_collision()["unsafe"])

    def test_preflight_stops_at_intervening_ridge(self):
        # Both ends of this straight line are clear, but the middle is not.
        self.assertTrue(self.t.move_to_pose([0.06, 0, 0.9365], speed_m_s=0.08)["ok"])
        final = [0, 0, 0.934]
        self.assertGreater(self.c.guard._clearance(np.array(final) * 1000, np.eye(3)), 0.001)
        before = self.c.d.qpos.copy()
        self.t.set_suction(True)
        result = self.t.move_to_pose(final)
        self.assertIn(result["code"], ("collision", "clearance_limit"))
        self.assertTrue(result["unsafe"])
        self.assertEqual(result["failure_stage"], "preflight")
        self.assertEqual(result["elapsed_s"], 0.0)
        np.testing.assert_array_equal(self.c.d.qpos, before)
        self.assertFalse(self.t.check_collision()["unsafe"])
        self.assertFalse(self.t.get_suction_state()["enabled"])

    def test_disabled_tool_geom_and_runtime_stop(self):
        # Deliberate fault injection, unavailable to the agent.
        s = self.c.scene
        s.piper.place(s.data, 1, [0, 0, 0.916])
        mj.mj_forward(s.model, s.data)
        self.assertTrue(self.t.check_collision()["collision"])
        self.assertEqual(self.t.set_suction(True)["code"], "collision")
        self.c.reset(12)
        self.t.set_suction(True)
        before = self.c.d.qpos.copy()
        self.c.d.qvel[self.c.planner.v[0]] = 5
        result = self.t.wait(0.04)
        self.assertEqual(result["code"], "speed_limit")
        self.assertEqual(result["failure_stage"], "execution")
        self.assertFalse(result["pump"])
        self.assertEqual(self.c.d.time, 0.0)
        self.assertEqual(s.film.time, 0.0)
        np.testing.assert_array_equal(before, self.c.d.qpos)

    def test_frame_freshness_and_episode_boundary(self):
        f = self.t.observe_scene()["frame_id"]
        self.t.wait(0.006)
        with self.assertRaises(RuntimeError):
            self.t.detect_blood(f)
        g = self.t.observe_scene()["frame_id"]
        self.assertGreater(g, f)
        with self.assertRaises(ValueError):
            self.t.localize_blood("blood_001", f)
        self.t.set_suction(True)
        with self.assertRaises(RuntimeError):
            self.t.detect_blood(g)
        self.t.observe_scene()
        self.c.reset(12)
        with self.assertRaises(RuntimeError):
            self.t.detect_blood()
        self.assertEqual(self.t.check_motion_status()["action"], "idle")
        self.assertFalse(self.t.get_suction_state()["enabled"])
        self.assertEqual(self.t.get_suction_state()["total_removed_ml"], 0.0)

    def test_flow_budget_retreat_and_conservation(self):
        s = self.c.scene
        self.t.set_suction(True)
        self.assertEqual(self.t.wait(0.05)["removed_ml"], 0.0)
        self.t.set_suction_level(0)
        self.assertEqual(self.t.set_suction(True)["code"], "zero_level")
        self.assertFalse(self.t.set_suction_level(0.25)["enabled"])
        self.assertTrue(self.t.move_to_pose([-0.038, 0.027, 0.975], speed_m_s=0.075)["ok"])
        self.assertTrue(self.t.move_to_pose([-0.038, 0.027, 0.924], speed_m_s=0.075)["ok"])
        self.assertEqual(self.t.get_suction_state()["total_removed_ml"], 0.0)
        self.assertAlmostEqual(self.t.set_suction(True)["capacity_ml_s"], 0.15)
        a = self.t.wait(0.02)
        self.assertAlmostEqual(a["removed_ml"], 0.15 * 0.02)
        self.assertAlmostEqual(a["mean_flow_ml_s"], 0.15)
        self.t.set_suction_level(0.5)
        b = self.t.move_relative([0.001, 0, 0], 0.02)
        self.assertTrue(b["ok"])
        self.assertGreater(b["removed_ml"], 0)
        self.assertLessEqual(b["removed_ml"], 0.3 * b["elapsed_s"] + 1e-9)
        self.assertAlmostEqual(b["total_removed_ml"], a["removed_ml"] + b["removed_ml"])
        self.assertAlmostEqual(self.t.get_suction_state()["last_removed_ml"], b["removed_ml"])
        r = self.t.retreat()
        self.assertTrue(r["ok"], r)
        self.assertFalse(r["pump"])
        self.assertGreaterEqual(r["tcp"]["position_m"][2], self.c.home_z - 0.00015)
        self.assertEqual(r["removed_ml"], 0.0)
        self.assertAlmostEqual(s.film.sucked_ml, b["total_removed_ml"])
        self.assertAlmostEqual(
            s.film.emitted_ml, s.film.sucked_ml + s.film.volume_ml + s.film.overflow_ml
        )
        self.t.set_suction(True)
        self.assertTrue(self.t.wait(self.t.get_robot_state()["remaining_s"])["ok"])
        self.assertFalse(self.t.get_suction_state()["enabled"])
        self.assertEqual(self.t.set_suction(True)["code"], "episode_limit")
        self.assertAlmostEqual(s.film.time, s.duration)
        self.c.reset(12)
        self.assertEqual(self.t.get_suction_state()["total_removed_ml"], 0.0)

    def test_visual_feedback(self):
        from blood_perception.segmentation.inference import BloodSegmenter
        from control_demo import single_pass

        checkpoint = ROOT / "checkpoints/blood_unet.pt"
        if not checkpoint.is_file():
            self.skipTest("未安装本地权重")
        with film_camera(self.c.scene) as camera:
            t = SurgicalRUAHarness(
                camera.capture, BloodSegmenter(checkpoint, "cpu"), controller=self.c
            )
            report, before, after = single_pass(t)
        self.assertGreater(report["removed_ml"], 0.0)
        self.assertFalse(report["pump"])
        self.assertLess(report["position_error_m"], 0.00015)
        self.assertGreaterEqual(report["min_clearance_m"], 0.001)
        self.assertLess(before[2], after[2])
        self.assertGreater(before[1].sum(), after[1].sum())
        self.assertEqual(report["before"]["frame_id"], report["target"]["frame_id"])
        self.assertGreater(report["after"]["frame_id"], report["target"]["frame_id"])
        json.dumps(report, allow_nan=False)
