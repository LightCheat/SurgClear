"""Offline checks against only unsealed artifacts. Run again after each stage."""

import inspect
import unittest
from copy import deepcopy

from phase125.geometry import endpoint, same
from phase125.metrics import calls
from training.sft.encoding import Encoder
from trajectory_collection.trajectory_schema import PRIVATE

from .common import (
    CONFIG,
    OUT,
    ROOT,
    TASK,
    TRAIN,
    check_cache,
    load,
    raw,
    readplan,
    rows,
    sha,
    signature,
    source,
)
from .data import DATABASE
from .data import test_batch as check_batch
from .evaluate import dev_path, fork_path
from .metrics import diagnose, interval, statistics
from .teacher import correction, policy, tool
from .train import NAMES, WEIGHT, ckpt, epoch_hash


class Cases(unittest.TestCase):
    def test_disjoint_source_spaces(self):
        plan = readplan()
        split = plan["splits"]
        ids = [x["seed"] for a in split.values() for x in a]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(min(ids) >= CONFIG["exclusion_floor"])
        self.assertTrue(set(ids).isdisjoint(CONFIG["old20"]))
        self.assertEqual(len(split["new"]), 30)
        self.assertTrue(
            all(x["nearest_m"] >= 0.002 for items in split.values() for x in items)
        )

    def test_geometry(self):
        pose = dict(position_m=[0.031, 0.024, 0.947], quaternion_wxyz=[1.0, 0, 0, 0])
        patch = dict(
            position_world=[0.03, 0.025, 0.928],
            surface_normal_world=[0, 0.6, 0.8],
            nearby_top_m=0.9285,
        )
        bad = tool("move_relative", delta_m=[0, 0, -0.014])
        cmd = correction(pose, patch, dict(clearance_m=0.011), bad)
        self.assertFalse(same(endpoint(cmd, pose), endpoint(bad, pose)))
        self.assertAlmostEqual(endpoint(cmd, pose)["position_m"][1], 0.025)
        self.assertIsNone(correction(pose, patch, dict(clearance_m=0.002), bad))
        other = dict(pose, position_m=[0.03, 0.025, 0.953])
        self.assertFalse(same(endpoint(bad, pose), endpoint(bad, other)))

    def test_public_boundary(self):
        self.assertEqual(
            list(inspect.signature(policy).parameters), ["start", "available", "limits"]
        )
        for s in ["teacher.py"]:
            content = (ROOT / "phase126" / "v1" / s).read_text()
            self.assertFalse(any(k in content for k in PRIVATE))
            self.assertFalse(
                any(
                    k in content
                    for k in [
                        "simulator.",
                        "rec.robot",
                        "getattr(",
                        ".film.",
                        "oracle",
                        "threshold",
                        "open(",
                    ]
                )
            )
        from .evaluate import evaluate

        self.assertNotIn("policy(", inspect.getsource(evaluate))

    def test_prior_t_score_before_cleanup(self):
        table = []
        for s in CONFIG["old20"]:
            p = dev_path("B0", "old", s)
            m, t = diagnose(p, "B0", "old")
            table.append(m)
            self.assertEqual(
                t[-1]["pump"], load(p / "score.json")["before_cleanup"]["pump"]
            )
            self.assertFalse(m["strict"] and m["forced"])
        res = statistics(table, set())
        self.assertEqual(res["rates"]["strict"]["n"], 12)
        self.assertAlmostEqual(
            res["clearance"]["mean"], load(OUT / "prior_audit.json")["old_T"]["mean"]
        )
        self.assertEqual(interval([1, -1, 0])["difference"], 0.0)

    def test_wrong_cache_rejected(self):
        p = source("train", readplan()["splits"]["train"][0]["seed"])
        k = deepcopy(load(p / "complete.json")["key"])
        rec = dict(seed=k["seed"], initial=load(p / "initial.json"))
        with self.assertRaises(ValueError):
            check_cache(dict(fingerprint=signature(k)), "epoch_3", rec, p)

    @unittest.skipUnless((OUT / "pilot_ok.json").exists(), "requires pilot")
    def test_every_pilot_suffix(self):
        enc = Encoder(ROOT)
        pilot = load(OUT / "pilot_ok.json")
        records = list(rows(DATABASE / "pilot/data.jsonl"))
        self.assertEqual(len(records), pilot["labels"])
        for name in pilot["sample"]["idents"]:
            subset = [q for q in records if q["episode"] == name]
            p = OUT / "teacher/train" / name
            f = load(p / "case.json")["fork"]
            history = raw(p)
            self.assertEqual(
                [q["step"] for q in subset], list(range(f + 1, len(history) + 1))
            )
            self.assertEqual("finish", subset[-1]["tool"])
            self.assertTrue(load(p / "replay.json")["verified"])
            self.assertEqual(
                load(p / "at_fork.json")["messages"], signature(history[f]["messages"])
            )
            self.assertFalse(history[f - 1]["feedback"]["ok"])
            self.assertTrue(
                any(
                    c == history[f - 1]["command"] and not v["ok"]
                    for c, v in calls(subset[0]["messages"])
                )
            )
            for r in [subset[0], subset[-1]]:
                self.assertGreater(check_batch(enc, r)["tokens"], 0)

    @unittest.skipUnless(
        (TRAIN / "preflight.json").exists(), "requires complete dataset"
    )
    def test_all_masks_and_disjoint_sources(self):
        manifest = load(TRAIN / "preflight.json")
        for k, v in manifest["files"].items():
            self.assertEqual(sha(DATABASE / k / "data.jsonl"), v)
        for x in load(DATABASE / "dedup.json"):
            if "special" in x["a"] + x["b"]:
                self.assertFalse(x["common"])
        for split in ("train", "validation"):
            for q in rows(DATABASE / f"special_{split}/data.jsonl"):
                self.assertGreater(q["step"], q["fork"])
                self.assertTrue(q["messages"][0]["content"].endswith(TASK))
                self.assertEqual(q["expected"], q["layout"]["label_start"])
                self.assertLess(q["expected"], q["layout"]["label_end"])
                self.assertFalse(any(k in str(q["messages"]) for k in PRIVATE))

    @unittest.skipUnless((TRAIN / "fixed.json").exists(), "requires trained adapters")
    def test_independent_training(self):
        self.assertEqual(
            load(TRAIN / "C1/initial.json"), load(TRAIN / "R1/initial.json")
        )
        hashes = load(TRAIN / "fixed.json")["hashes"]
        self.assertEqual(epoch_hash(), hashes["B0"])
        self.assertEqual(len(set(hashes.values())), 3)
        for g in NAMES[1:]:
            self.assertEqual(sha(ckpt(g) / WEIGHT), hashes[g])
            self.assertEqual(load(TRAIN / g / "complete.json")["steps"], 600)
        r = load(TRAIN / "R1/complete.json")["strata"]
        self.assertEqual(r["special"]["visits"], 1440)
        self.assertNotIn("special", load(TRAIN / "C1/complete.json")["strata"])
        self.assertTrue(
            all(
                r["special/target/finish:" + s]["nonzero_grad"]
                for s in ["completed", "unable"]
            )
        )

    @unittest.skipUnless(
        (OUT / "completed/forks/R1.json").exists(),
        "requires all same-state student continuations",
    )
    def test_exact_snapshot_and_student(self):
        for tag in load(OUT / "chosen/validation.json")["idents"]:
            ref = load(OUT / "teacher/validation" / tag / "at_fork.json")
            for g in NAMES:
                p = fork_path(g, tag)
                self.assertEqual(load(p / "at_fork.json"), ref)
                f = load(p / "case.json")["fork"]
                decisions = raw(p)
                self.assertEqual(signature(decisions[f]["messages"]), ref["messages"])
                self.assertTrue(
                    all(a.get("origin") == "student" for a in decisions[f:])
                )
                self.assertTrue(load(p / "replay.json")["verified"])

    @unittest.skipUnless(
        (OUT / "completed/dev/R1.json").exists(), "requires complete evaluation"
    )
    def test_all_real_dev(self):
        for split, seeds in [
            ("old", CONFIG["old20"]),
            ("new", [x["seed"] for x in readplan()["splits"]["new"]]),
        ]:
            for n in seeds:
                paths = [dev_path(g, split, n) for g in NAMES]
                self.assertEqual(
                    len({signature(load(p / "initial.json")) for p in paths}), 1
                )
                for p in paths:
                    self.assertTrue(load(p / "replay.json")["verified"])
                    self.assertTrue(
                        all(
                            not d.get("origin") and not d["context_audit"]["feedback"]
                            for d in raw(p)
                        )
                    )


if __name__ == "__main__":
    unittest.main()
