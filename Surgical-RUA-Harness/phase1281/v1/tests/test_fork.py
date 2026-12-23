"""CPU checks. Telemetry mock checks validation logic only, never replaces replay."""

from copy import deepcopy
from itertools import islice
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from phase1281.v1 import fork, identity
from phase1281.v1.common import lines


class ForkTest(TestCase):
    def test_identity_exact_prefix(self):
        seed = 12630000
        with self.assertRaises(RuntimeError):
            identity.source(-1)
        with self.assertRaises(RuntimeError):
            identity.prefix_digest(seed, 0)
        self.assertNotEqual(
            identity.prefix_digest(seed, 2), identity.prefix_digest(seed, 3)
        )
        p = fork.Prefix(seed, 2)
        self.assertEqual(len(p.rows), 2)
        self.assertEqual(len(p.posts), sum(a["executed"] for a in p.atoms))
        with self.assertRaises(RuntimeError):
            p.reuse(2, None)

    def test_both_orders_do_not_share_mutable_prefix(self):
        for left, right in [("D1", "D2"), ("D2", "D1")]:
            p = {g: fork.Prefix(12630000, 2) for g in [left, right]}
            p[left].rows[0]["command"]["arguments"]["test"] = True
            p[left].shadow.i = 18
            self.assertEqual(p[right].shadow.i, 0)
            self.assertNotIn("test", p[right].rows[0]["command"]["arguments"])

    def test_policy_rebuild_and_stopping_state(self):
        from phase1281.v1.execution import budget, stalled
        from phase1281.v1.policy import make
        from closed_loop import rollout
        import phase125.probes as probes

        pf = fork.Prefix(12630000, 33)
        policy = make(pf.path, "D1")
        hist = []
        rec = SimpleNamespace(folder=pf.path, robot=SimpleNamespace(), tools=None)
        with patch.object(rollout, "telemetry") as telemetry:
            for i, (row, a) in enumerate(zip(pf.rows, pf.atoms, strict=True), 1):
                d = deepcopy(row)
                d["command"], log = pf.reuse(i, policy)
                self.assertEqual(log["latency_s"], 0)
                self.assertEqual(log["source_latency_s"], row["latency_s"])
                self.assertEqual(row["context_audit"], log["context_audit"])
                d.update(log)
                rec.step = d["step"]
                if rec.step is not None:
                    telemetry.return_value = deepcopy(pf.posts[rec.step - 1])
                if i == 1:
                    with self.assertRaisesRegex(RuntimeError, "feedback"):
                        pf.check(i, d, dict(a, feedback={"ok": False}), rec)
                    with self.assertRaisesRegex(RuntimeError, "telemetry"):
                        telemetry.return_value["pump"] = not telemetry.return_value[
                            "pump"
                        ]
                        pf.check(i, d, a, rec)
                    telemetry.return_value = pf.posts[rec.step - 1]
                pf.check(i, d, a, rec)
                hist.append(
                    stalled(d["command"], d["feedback"], d["start_s"], d["end_s"])
                )
                policy.update(a, budget(i, d["requests_after"], d["end_s"]))
                policy.record(d["command"], d["feedback"], d["frame_after"], d["image"])
        self.assertEqual(policy.tracker.k, 33)
        rec.robot.d = SimpleNamespace(time=d["end_s"])
        rec.step = len(pf.posts)
        mock = dict(
            integration="fake test", frame=d["frame_after"], physical=pf.posts[-1]
        )
        with patch.object(probes, "snapshot", return_value=mock):
            args = (rec, None, policy, hist, 0, d["requests_after"], pf.last_pump)
            snap = pf.snapshot(*args)
            self.assertEqual(snap["remaining"]["rounds"], 256 - 33)
            self.assertEqual(snap["remaining"]["requests"], 240 - d["requests_after"])
            self.assertTrue(fork.compare(snap, deepcopy(snap))["verified"])
            with self.assertRaisesRegex(RuntimeError, "integration"):
                fork.compare(snap, dict(snap, integration="changed"))
            hist[-1] = "other"
            with self.assertRaisesRegex(RuntimeError, "repeated-period"):
                pf.snapshot(*args)
        with self.assertRaises(RuntimeError):
            pf.reuse(34, policy)

    def test_probe_requires_full_match(self):
        path = identity.source(12630007)
        d = next(islice(lines(path / "decisions.jsonl"), 81, 82))
        self.assertTrue(fork.probe(12630007, 81, d["command"], d)["verified"])
        self.assertFalse(fork.probe(12630007, 81, None, d)["verified"])
        d["output"]["token_ids"][0] = -1
        self.assertFalse(fork.probe(12630007, 81, d["command"], d)["verified"])
