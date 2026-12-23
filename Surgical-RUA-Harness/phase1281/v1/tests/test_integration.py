"""Real public contexts plus isolated cache fault tests; CPU only."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from phase1281.v1 import storage
from phase1281.v1.common import OUT, P, load, save, lines
from phase1281.v1.execution import budget, halt
from phase1281.v1.policy import make
from phase1281.v1.queue import tasks
from phase1281.v1.screen import choose
from phase128.v1.policy import projection
from training.sft.encoding import images


class Integration(unittest.TestCase):
    def test_order_and_limits(self):
        cfg = load(OUT / "protocol.json")
        for arm, size in [(None, 56), ("D1", 68), ("D2", 68)]:
            seq = tasks(cfg, dict(winner=arm))
            self.assertEqual(len(seq), size)
            self.assertEqual(len(set(seq)), size)
            for i in range(0, 32, 2):
                self.assertEqual(seq[i][2], seq[i + 1][2])
                self.assertNotEqual(seq[i][1], seq[i + 1][1])
        self.assertEqual(halt("safety_stop", 3, 4, budget(256, 240, 75)), "safety_stop")
        self.assertEqual(halt(None, 0, 0, budget(251, 240, 74)), "request_limit")
        self.assertEqual(halt(None, 0, 0, budget(256, 207, 73)), "round_limit")

    def test_context_projection_and_tail(self):
        root = P / "runs/D/12630007"
        a = make(root, "D2")
        b = make(root, "D2")
        cropped = False
        for i, x in enumerate(lines(root / "interactions.jsonl"), 1):
            y = dict(
                x, score="bad", truth_pixels=1, future={"target": "secret"}, seed=-1
            )
            self.assertEqual(projection(x), projection(y))
            if i in (1, 19, 81, 82, 85, 89, 90):
                prompt = a.prompt()
                self.assertEqual(prompt, b.prompt())
                self.assertEqual(a.audit, b.audit)
                self.assertLessEqual(a.length(prompt), 3876)
                self.assertEqual(a.length(prompt), a.audit["final_tokens"])
                if i <= 81:
                    self.assertEqual(prompt, x["messages"])
                else:
                    self.assertTrue(a.audit["extra_tokens"] > 0)
                    self.assertEqual(a.audit["trigger_k"], 81)
                    self.assertNotIn("secret", str(prompt))
                if a.history:
                    tail = a.history[-1].pair()
                    self.assertEqual(prompt[-len(tail) :], tail)
                    if a.history[-1].frame is not None:
                        self.assertIn(a.views[-1], images(prompt))
                cropped |= bool(a.audit["removed_turns"])
            for agent, event in ((a, x), (b, y)):
                agent.update(event, budget(i, x["requests_after"], x["end_s"]))
                agent.record(x["command"], x["feedback"], x["frame_after"], x["image"])
        self.assertTrue(cropped)
        self.assertIsNone(make(root, "D1").tracker.k)

    def test_pre_replay_recovery_and_isolation(self):
        with (
            TemporaryDirectory(dir=OUT) as dest,
            patch.object(storage, "OUT", Path(dest)),
            patch.object(storage, "event"),
        ):
            folder = Path(dest) / "temp/1"
            key = {"fingerprint": "key"}
            folder.mkdir(parents=True)
            self.assertEqual(storage.recover(folder, key), "run")
            self.assertFalse(folder.exists())
            folder.mkdir()
            for name in storage.CORE:
                save(folder / name, key)
            storage.lock_score(folder, key)
            self.assertEqual(storage.recover(folder, key), "replay")
            with self.assertRaises(RuntimeError):
                storage.recover(folder, {"fingerprint": "bad"})
            save(folder / "audit.json", dict(ok=True))
            save(folder / "row.json", {})
            save(folder / "replay.json", dict(same_guard=True, verified=True))
            storage.commit(folder, key)
            self.assertEqual(storage.recover(folder, key), "committed")
            (folder / "score.json").write_text("broken")
            with self.assertRaises(RuntimeError):
                storage.recover(folder, key)

    def test_no_rescue_candidate_and_false_claim_veto(self):
        original = load(OUT / "agent3/branches.json")
        fake = deepcopy(original)
        for x in fake:
            x["group"] = "D1"
        copy = deepcopy(fake)
        for x in copy:
            x["group"] = "D2"
        self.assertIsNone(choose(original + fake + copy)["winner"])
        for x in [x for x in fake if not x["strict"]][:2]:
            x["strict"] = True
        self.assertEqual(choose(original + fake + copy)["winner"], "D1")
        x = next(x for x in fake if not x["strict"])
        x["claim"] = True
        self.assertIsNone(choose(original + fake + copy)["winner"])
