"""Only the permitted validation records and an isolated development copy are opened."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from closed_loop.policy import Live, decode
from closed_loop.protocol import OUT, load, reset, robot, scene
from closed_loop.risks import frames, guard_probe, trace
from closed_loop.rollout import rollout, verify_replay
from rua_agent.tool_schema import schemas, validate
from trajectory_collection.trajectory_schema import public, rows


class Risks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT.mkdir(parents=True, exist_ok=True)
        cls.trace = trace()
        cls.c = robot()
        cls.cfg = scene(cls.c, 12444000, "single")

    def setUp(self):
        self.initial = reset(self.c, self.cfg)

    def test_coordinate(self):
        x = self.trace["outlier"]
        self.assertAlmostEqual(x["error_mm"], 109.13, places=2)
        self.assertEqual(x["target_id"], "blood_002")
        self.assertLess(x["public_candidates"][0]["distance_mm"], 0.35)
        self.assertEqual(len(self.trace["unmatched"]), 3)

    def test_no_integration_on_epoch3_outlier(self):
        cmd = self.trace["extreme"]["cmd"]
        self.assertEqual(cmd["name"], "move_relative")
        g = guard_probe(self.c, cmd)
        self.assertTrue(g["watchdog_stop"])
        self.assertEqual(g["extreme"]["elapsed_s"], 0.0)
        self.assertEqual(g["extreme"]["code"], "workspace_limit")
        self.assertEqual(g["injected_step"]["failure_stage"], "execution")
        self.assertEqual(g["injected_preflight"]["failure_stage"], "preflight")

    def test_real_frames(self):
        d = frames(self.c)
        self.assertEqual([i for i, x in enumerate(d) if x["new_rgb"]], [0, 8, 11])
        self.assertFalse(d[2]["sent"])
        self.assertTrue(d[3]["sent"])
        self.assertEqual(d[8]["sim_s"], d[11]["sim_s"])
        self.assertIsNone(d[5]["after"])

    def test_periodic_stall(self):
        from closed_loop.rollout import stuck_period

        self.assertEqual(stuck_period(["reject", "collision?", "tcp?"] * 4), 3)
        self.assertEqual(stuck_period(["reject", "collision?", "tcp?"] * 3), 0)
        self.assertEqual(stuck_period([("wait", i) for i in range(20)]), 0)
        self.assertEqual(stuck_period(["stale"] * 4), 1)

    def test_parser(self):
        self.assertEqual(len(schemas()), 14)
        for text in (
            '{"name":"wait","arguments":{"duration_s":NaN}}',
            '{"name":"retreat","name":"wait","arguments":{}}',
            '{"name":"retreat","arguments":{}} {}',
        ):
            with self.assertRaises(ValueError):
                decode(text)
        self.assertTrue(validate("move_relative", dict(position_m=[1, 2, 3])))
        self.assertTrue(
            validate(
                "move_to_pose", dict(position_m=[0, 0, 0], quaternion_wxyz=[0, 0, 0, 0])
            )
        )

    def test_expert_replay(self):
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            p = Path(tmp)
            s = dict(
                seed=self.cfg["seed"], scene=self.cfg, initial=reset(robot(), self.cfg)
            )
            m = rollout(p, s, "visual", None, dict(fingerprint="test"))
            self.assertTrue(verify_replay(p, s)["verified"])
            from closed_loop.review import aggregate, measure

            item = measure(p)
            result = aggregate([item])
            self.assertGreater(len(item["pumps"]), 0)
            self.assertTrue(item["metrics"]["reviewed"])
            self.assertAlmostEqual(
                result["removed_ml"], sum(x["removed_ml"] for x in item["pumps"])
            )
            self.assertFalse(m["pump_on"])
            self.assertFalse(m["flags"].get("live_contact"))
            self.assertTrue(
                all(
                    public(x["feedback"]) == x["feedback"]
                    for x in rows(p / "interactions.jsonl")
                )
            )

    def test_forced_off_never_credited(self):
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            p = Path(tmp)
            s = dict(
                seed=self.cfg["seed"], scene=self.cfg, initial=reset(robot(), self.cfg)
            )
            cmds = iter(
                [dict(name="set_suction", arguments=dict(enabled=True))]
                + [dict(finish=True, status="completed", reason="test")] * 3
            )

            def fake(self, model):
                return next(cmds), dict(
                    messages=self.prompt(),
                    output=dict(input_tokens=2, generated_tokens=1),
                    latency_s=0.0,
                )

            with patch.object(Live, "generate", fake):
                m = rollout(p, s, "test", None, dict(fingerprint="test"))
            self.assertEqual(m["reason"], "invalid_decisions")
            self.assertEqual(m["requests"], 1)
            self.assertTrue(m["pump_on"])
            self.assertFalse(m["success"])
            self.assertFalse(m["explicit_complete"])
            self.assertFalse(load(p / "cleanup.json")["after"]["pump"])
            self.assertEqual(m["sim_seconds"], 0.0)
            self.assertEqual(m["watchdog_calls"], ["set_suction"])
            from closed_loop.review import measure

            self.assertTrue(measure(p)["pumps"][0]["no_advance"])
            self.assertFalse(measure(p)["metrics"]["active_off"])
            self.assertTrue(verify_replay(p, s)["verified"])
