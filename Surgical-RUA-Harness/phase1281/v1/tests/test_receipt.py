"""Reconstruct old T/D messages and challenge evidence/cache substitutions."""

import csv
from unittest import TestCase
from unittest.mock import patch, Mock
from phase1281.v1 import receipt
from phase1281.v1.common import ROOT, P, sig, sha, lines


class ReceiptTest(TestCase):
    def test_cache_rejects_changes(self):
        key = receipt.cache_key("branch", "D1", 12630007, "test", "source", "protocol")
        item = dict(key=key, verified=True, frames=7)
        item["digest"] = sig(item)
        path = Mock()
        with patch.object(receipt, "load", return_value=item):
            self.assertTrue(receipt.cached(path, key))
            for field in key:
                self.assertFalse(receipt.cached(path, dict(key, **{field: "changed"})))
            item["frames"] = 99
            with self.assertRaisesRegex(RuntimeError, "modified"):
                receipt.cached(path, key)

    def test_prefix_drift(self):
        source = {"frame_after": 3, "feedback": {"ok": True}, "step": 32}
        for field in source:
            with self.assertRaisesRegex(RuntimeError, field):
                receipt.compare_fields(
                    source, dict(source, **{field: None}), source.keys(), "D"
                )

    def test_old_A_and_D_native_render(self):
        from phase1281.v1.policy import make
        from phase1281.v1.execution import budget
        from phase125.policy import TASK

        with (P / "index.csv").open(encoding="utf-8-sig") as f:
            folders = {
                i["group"]: ROOT / i["folder"]
                for i in csv.DictReader(f)
                if i["seed"] == "12630007" and i["group"] in ("A", "D")
            }
        self.assertEqual(set(folders), {"A", "D"})
        for g, path in folders.items():
            live = make(path, g)
            prior = {}
            cropped = False
            for j, a in enumerate(lines(path / "interactions.jsonl"), 1):
                msg = live.prompt()
                self.assertEqual(msg, a["messages"])
                self.assertTrue(msg[0]["content"].endswith(TASK))
                self.assertEqual(live.audit, a["context_audit"])
                check = receipt.check_image_inputs(live.enc, msg, prior, 12630007)
                self.assertEqual(check["input_tokens"], a["output"]["input_tokens"])
                if check["images"]:
                    with self.assertRaisesRegex(RuntimeError, "unseen image"):
                        receipt.check_image_inputs(live.enc, msg, {}, 12630007)
                if live.audit["removed_turns"] and prior:
                    cropped = True
                    break
                if a["image"]:
                    prior[a["image"]] = sha(path / a["image"])
                if g == "D":
                    live.update(a, budget(j, a["requests_after"], a["end_s"]))
                live.record(a["command"], a["feedback"], a["frame_after"], a["image"])
            self.assertTrue(cropped)
