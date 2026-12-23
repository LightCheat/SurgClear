"""Read-only baseline tests and local isolated copies, never the reserved split."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from closed_loop import rollout
from closed_loop.__main__ import check_cache, commit
from phase125.common import OUT, TASK, load, old_path, raw, scenarios, sealed, signature
from phase125.geometry import Memory, endpoint, same
from phase125.metrics import observe
from phase125.policy import Feedback, Variant
from phase125.runner import cache, fork_runner

P = old_path("epoch_2", 12444200)


class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.x = raw(P)
        self.fail = self.x[38]
        self.cmd = self.fail["command"]
        self.res = self.fail["feedback"]

    def test_pose_reference_and_angle(self):
        tcp = self.res["tcp"]
        end = endpoint(self.cmd, tcp)
        alt = dict(
            name="move_to_pose",
            arguments={
                "position_m": end["position_m"],
                "quaternion_wxyz": [-v for v in end["quaternion_wxyz"]],
            },
        )
        self.assertTrue(same(end, endpoint(alt, tcp)))
        self.assertFalse(same(end, {**end, "quaternion_wxyz": [0.0, 0.0, 1.0, 0.0]}))
        self.assertFalse(
            same(
                end,
                dict(
                    end,
                    position_m=[end["position_m"][0] + 0.00051, *end["position_m"][1:]],
                ),
            )
        )
        self.assertTrue(
            same(
                end,
                dict(
                    end,
                    position_m=[end["position_m"][0] + 0.00049, *end["position_m"][1:]],
                ),
            )
        )

    def test_queries_do_not_clear(self):
        m = Memory()
        for x in self.x[38:42]:
            m.update(x["command"], x["feedback"], x["round"])
        self.assertEqual((m.exact, m.geometric, m.longest), (1, 1, 2))
        alt = dict(
            name="move_to_pose",
            arguments=dict(position_m=m.active["goal"]["position_m"]),
        )
        m.update(alt, self.res, 43)
        self.assertEqual((m.exact, m.geometric), (1, 2))
        m.update({"name": "observe_scene"}, dict(frame_id=10), 44)
        self.assertIsNone(m.active)
        m.update(self.cmd, self.res, 45)
        self.assertEqual(m.chain, 1)
        m.update({"name": "wait"}, dict(elapsed_s=0.002), 46)
        self.assertIsNone(m.active)

    def test_public_scope(self):
        f = Feedback()
        for x in self.x[38:41]:
            f.ingest(x["command"], x["feedback"], x["round"])
        note = f.note()
        self.assertIn("只检查当前状态", note)
        self.assertIn("INSUFFICIENT_CLEARANCE", note)
        self.assertNotIn("clearance_m", note)
        self.assertNotIn("0.0007359", note)
        self.assertNotIn("suction_ml", note)
        with self.assertRaises(ValueError):
            f.ingest(
                self.cmd,
                dict(self.res, tcp=dict(self.res["tcp"], total_removed_ml=7.0)),
                80,
            )
        self.assertIsNone(Feedback().note())

    def test_causal_context(self):
        agent = Variant(P, "A")
        for x in self.x[:41]:
            agent.record(x["command"], x["feedback"], x["frame_after"], x["image"])
        self.assertEqual(agent.prompt(), self.x[41]["messages"])
        for arm in ("T", "F", "FT"):
            agent.arm = arm
            p = agent.prompt()
            self.assertEqual(TASK in p[0]["content"], "T" in arm)
            self.assertEqual("拒绝记录" in p[2]["content"], "F" in arm)
            self.assertLessEqual(agent.length(p), 3876)
            self.assertEqual(p[-2:], self.x[41]["messages"][-2:])
            self.assertNotIn("removed_ml", json.dumps(p))
            self.assertTrue(agent.audit["removed_turns"])
        self.assertIsNone(Variant(P, "F").feedback.note())

    def test_original_state_and_no_cleanup_credit(self):
        m, t = observe(P)
        self.assertTrue(m["forced"] and m["reentered"] and m["reached"])
        self.assertFalse(m["legacy"] or m["strict"])
        j = t[38]
        self.assertEqual(j["tcp"]["position_m"], j["actual"])
        self.assertEqual(t[37]["sim_s"], j["sim_s"])
        self.assertTrue(load(P / "cleanup.json")["home_after"])

    def test_resume_must_match(self):
        seed = scenarios()[12444200]
        with tempfile.TemporaryDirectory(dir=OUT) as d:
            dest = Path(d)
            args = ({"fingerprint": "test"}, "main", "epoch_2")
            k = cache(*args, "F", seed, 0)
            self.assertFalse(check_cache(k, "epoch_2", seed, dest))
            sealed(dest / "replay.json", {"verified": True})
            commit(k, "epoch_2", seed, dest)
            self.assertTrue(check_cache(k, "epoch_2", seed, dest))
            for other in (
                cache(*args, "T", seed, 0),
                cache(*args, "F", seed, 39),
                cache({"fingerprint": "other"}, "main", "epoch_2", "F", seed, 0),
            ):
                with self.assertRaises(ValueError):
                    check_cache(other, "epoch_2", seed, dest)
            (dest / "replay.json").write_text("{}")
            with self.assertRaises(ValueError):
                check_cache(k, "epoch_2", seed, dest)

    def test_replay_to_real_fork(self):
        class AtFork(Exception):
            pass

        def stop(self, model):
            raise AtFork

        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            pair = []
            for arm in ("A", "B"):
                d = Path(tmp) / arm / "12444200"
                d.mkdir(parents=True)
                run = fork_runner(P, 39, arm, d)
                with (
                    patch.object(rollout, "run_model", run),
                    patch.object(Variant, "generate", stop),
                    self.assertRaises(AtFork),
                ):
                    rollout.rollout(
                        d,
                        scenarios()[12444200],
                        "epoch_2",
                        None,
                        dict(fingerprint="test"),
                    )
                state = load(d / "at_fork.json")
                self.assertEqual(state["next_base"], signature(self.x[39]["messages"]))
                self.assertEqual(state["remaining"]["requests"], 201)
                pair.append(state)
            self.assertEqual(*pair)

    def test_pre_cleanup_without_credit(self):
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            d = Path(tmp)
            commands = iter(
                [dict(name="set_suction", arguments=dict(enabled=True))]
                + [dict(finish=True, status="completed", reason="fixture")] * 3
            )

            def inert(self, model):
                return next(commands), dict(
                    messages=self.prompt(),
                    output=dict(input_tokens=1, generated_tokens=1),
                    latency_s=0.0,
                )

            with patch.object(rollout.Live, "generate", inert):
                m = rollout.rollout(
                    d, scenarios()[12444200], "epoch_2", None, dict(fingerprint="test")
                )
            self.assertTrue(m["pump_on"])
            self.assertFalse(m["success"])
            self.assertFalse(load(d / "cleanup.json")["after"]["pump"])
            self.assertTrue(observe(d)[0]["forced"])

    def test_old_counts(self):
        s = load(OUT / "audit/audit.json")
        self.assertFalse(s["discrepancies"])
        self.assertEqual(s["baseline"]["epoch_2"]["strict"], 8)
        self.assertEqual(s["baseline"]["epoch_2"]["repeats"], 32)
        d = load(OUT / "probes/summary.json")
        self.assertEqual(sum(p.get("safe", False) for p in d), 10)
        self.assertTrue(all(x["min_true_mm"] > 14 for x in d if x["kind"] == "dry"))
