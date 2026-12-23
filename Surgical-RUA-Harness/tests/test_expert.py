"""Policies and perception work without simulator access. Integration uses a pinned mesh."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from blood_perception.segmentation.postprocess import connected_regions
from experts.pose_generator import waypoints
from experts.rule_based_expert import Config, VisualExpert
from experts.suction_strategy import choose_sample
from experts.target_selector import rank_targets
from experts.termination import Progress
from simulation.environment import ROOT
from surgical_rua_harness import ALL_TOOLS, SurgicalRUAHarness
from tests.test_localization import ring
from trajectory_collection.audit import audit_episode
from trajectory_collection.dataset_exporter import demonstration
from trajectory_collection.quality_filter import quality
from trajectory_collection.trajectory_schema import load, public, rows


class ExpertTests(unittest.TestCase):
    def test_selection(self):
        choices = [
            dict(target_id=k, position_world=[x, 0, 0], area_pixels=a, confidence=p)
            for k, x, a, p in [
                ("a", 0.08, 1200, 0.99),
                ("b", 0.045, 800, 0.81),
                ("c", 0.11, 2400, 0.9),
            ]
        ]

        def best(mode, weights=(0.5, 0.3, 0.2)):
            return rank_targets(choices, [0, 0, 0], mode, weights)[0]["target_id"]

        self.assertEqual(best("largest_first"), "c")
        self.assertEqual(best("nearest_first"), "b")
        self.assertEqual(best("confidence_first"), "a")
        self.assertEqual(best("weighted_score"), "c")
        self.assertEqual(best("weighted_score", (0, 1, 0)), "b")
        with self.assertRaises(ValueError):
            Config(weights=(0, 0, 0))

    def test_cloud_and_pose(self):
        frame, mask, _ = ring()
        net = Mock()
        net.predict.return_value = connected_regions(mask.astype("f"))
        t = SurgicalRUAHarness(lambda: frame, net)
        frame_id = t.observe_scene()["frame_id"]
        tid = t.detect_blood(frame_id)["regions"][0]["id"]
        region = t.call("localize_blood", frame_id=frame_id, target_id=tid, sample_count=8)
        json.dumps(region, allow_nan=False)
        self.assertGreater(len(region["samples"]), 1)
        for item in region["samples"]:
            u, v = item["target_uv"]
            self.assertTrue(mask[v, u])
        chosen = choose_sample(region, "single", [])
        next_point = choose_sample(region, "multi", [chosen["position_world"]])
        self.assertNotEqual(chosen, next_point)
        pose = waypoints(chosen, dict(tilt_rad=0.2))
        axis = Rotation.from_quat(np.roll(pose["quaternion"], -1)).apply([0, 0, -1])
        v = np.subtract(chosen["position_world"], pose["suction"])
        np.testing.assert_allclose(v / np.linalg.norm(v), axis, atol=1e-8)
        self.assertGreater(pose["approach"][2], pose["suction"][2])
        with self.assertRaises(ValueError):
            t.localize_blood(tid, frame_id, 100)
        t.observe_scene()
        with self.assertRaises(ValueError):
            t.localize_blood(tid, frame_id, 3)

    def test_confirmation_and_stalls(self):
        state = Progress(3, 20, 2, 6)
        state.observe(10)
        self.assertIsNone(state.stop())
        state.observe(100)
        state.observe(0)
        self.assertIsNone(state.stop())
        state.observe(0)
        self.assertEqual(state.stop(), "visually_clear")
        for target in ["A", "B", "A"]:
            state.previous = target, 100
            state.observe(99)
        self.assertEqual(state.stop(), "no_progress")
        self.assertIn("A", state.blocked)
        state.operations = 6
        self.assertEqual(state.stop(), "operation_limit")

    def test_recovery_preserves_partial_episodes(self):
        from trajectory_collection.collector import collect
        from trajectory_collection.trajectory_schema import dump

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            config = Config()
            args = dict(seed=2026, count=1, workers=1, expert="visual")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with patch(
                    "trajectory_collection.collector.ProcessPoolExecutor",
                    side_effect=RuntimeError("interrupted"),
                ):
                    collect(root, {}, config, **args)
            folder = root / "episode_000001"
            folder.mkdir()
            dump(folder / "metadata.json", dict(partial=True))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with patch(
                    "trajectory_collection.collector.ProcessPoolExecutor",
                    side_effect=RuntimeError("interrupted"),
                ):
                    collect(root, {}, config, **args)
            self.assertTrue(load(next((root / "interrupted").glob("*/metadata.json")))["partial"])
            with self.assertRaises(FileExistsError):
                collect(root, {"mismatch": True}, config, **args)

    def test_telemetry_filter(self):
        x = public(
            dict(
                suction=dict(total_removed_ml=0.2, enabled=True, last_removed_ml=0.1),
                removed_ml=0.1,
                mean_flow_ml_s=0.03,
            )
        )
        self.assertEqual(x, dict(suction=dict(enabled=True)))
        m = dict(
            success=True,
            visual_clear=True,
            protection=False,
            suction_count=1,
            first_view={"predicted_pixels": 30},
            hidden_oracle_target=False,
        )
        self.assertTrue(quality(m, "visual")["eligible"])
        self.assertFalse(quality(m, "oracle")["eligible"])
        self.assertFalse(quality(dict(m, protection=True), "visual")["eligible"])

    def test_tool_only_retry_and_safety_stop(self):
        class Tools:
            def __init__(self, stage):
                self.stage = stage
                self.i = 0
                self.targets = []
                self.pump = False
                self.success = False
                self.names = []
                self.pose = dict(position_m=[0, 0, 0.98], quaternion_wxyz=[1, 0, 0, 0])

            def __call__(self, name, args, decision):
                self.names.append(name)
                if name == "get_robot_state":
                    return dict(
                        timestamp=0, remaining_s=50, tcp=self.pose, limits=dict(tilt_rad=0.2)
                    )
                if name == "check_collision":
                    return dict(unsafe=False)
                if name == "get_tcp_pose":
                    return self.pose
                if name == "set_suction":
                    self.pump = args["enabled"]
                if name == "get_suction_state":
                    return dict(enabled=self.pump)
                if name == "observe_scene":
                    self.i += 1
                    return dict(frame_id=self.i)
                if name == "detect_blood":
                    return dict(
                        frame_id=self.i,
                        regions=[]
                        if self.success
                        else [dict(id="A", area_pixels=200), dict(id="B", area_pixels=100)],
                    )
                if name == "localize_blood":
                    p = [0.01, 0, 0.92]
                    k = args["target_id"]
                    return dict(
                        target_id=k,
                        area_pixels=200 if k == "A" else 100,
                        confidence=1.0,
                        position_world=p,
                        samples=[
                            dict(
                                position_world=p,
                                surface_normal_world=None,
                                density=1,
                                nearby_top_m=0.92,
                            )
                        ],
                    )
                if name in ("move_relative", "move_to_pose", "retreat"):
                    if name == "move_relative":
                        self.targets.append(decision["target_id"])
                    self.status = dict(ok=True)
                    if name == "move_relative" and len(self.targets) == 1:
                        self.status = dict(
                            ok=False, code="clearance_limit", failure_stage=self.stage
                        )
                    return self.status
                if name == "check_motion_status":
                    return self.status
                if name == "wait" and self.pump:
                    self.success = True
                return dict(ok=True)

        pre = Tools("preflight")
        self.assertEqual(VisualExpert(pre).run()["reason"], "visually_clear")
        self.assertEqual(pre.targets, ["A", "B"])
        self.assertEqual(set(pre.names), set(ALL_TOOLS))
        self.assertFalse(pre.pump)
        live = Tools("execution")
        self.assertEqual(VisualExpert(live).run()["reason"], "safety_stop")
        self.assertNotIn("retreat", live.names)
        self.assertFalse(live.pump)


MESH = ROOT.parent / "TissueLab/asset/20261214_020106/mujoco/scene.xml"
WEIGHTS = ROOT / "checkpoints/blood_unet.pt"


@unittest.skipUnless(MESH.is_file() and WEIGHTS.is_file(), "需要本机样例组织及 U-Net")
class IntegrationTest(unittest.TestCase):
    def test_live_recorder_and_replay(self):
        from trajectory_collection.collector import Session, settings
        from trajectory_collection.replay import replay

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp) / "episode_000001"
            session = Session(settings(MESH, WEIGHTS, device="cpu"))
            try:
                result = session.run(
                    folder, 12003, Config(strategy="single", selector="nearest_first")
                )
                self.assertEqual(result["reason"], "visually_clear")
                self.assertTrue(result["success"])
                self.assertEqual(set(audit_episode(folder)), set(ALL_TOOLS))
                demo = demonstration(folder)
                self.assertEqual(len(demo["messages"]), 2 * result["tool_calls"] + 1)
                self.assertEqual(public(demo), demo)
                oracle = folder.parent / "episode_000002"
                session.run(oracle, 12003, Config(selector="largest_first"), "oracle")
                self.assertEqual(load(oracle / "scenario.yaml"), load(folder / "scenario.yaml"))
                self.assertIsNone(demonstration(oracle))
                audit_episode(oracle)
                self.assertNotIn("pool_", (oracle / "trajectory.jsonl").read_text())
                self.assertIn("pool_", (oracle / "evaluation.jsonl").read_text())
            finally:
                session.camera.close()
            del session
            self.assertTrue(replay(folder, WEIGHTS, "cpu")["verified"])
            log = folder / "trajectory.jsonl"
            data = list(rows(log))
            next(x for x in data if x["tool_call"]["name"] == "detect_blood")["tool_call"][
                "arguments"
            ]["frame_id"] = 999
            log.write_text("".join(json.dumps(x) + "\n" for x in data))
            with self.assertRaises(ValueError):
                audit_episode(folder)
