"""CPU-only checks for paired scoring, reference frames, masking and resumability."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from training.offline.analyze import flatten, paired_motion
from training.offline.metrics import decision, endpoint, movement, paired, quat_deg, spatial, tcp
from training.offline.protocol import MOVES, expert, inputs, stratum, target
from training.offline.run import completed, partitions
from training.sft.encoding import HEADER
from training.sft.v0_data import DATA, Encoder
from training.sft.v0_model import compare_action


def evaluate(x, cmd):
    text = cmd if isinstance(cmd, str) else json.dumps(cmd)
    return decision(x, dict(**compare_action(x, text), generated_tokens=10))


class TestOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels, _ = inputs()
        cls.v = cls.panels["validation"]
        cls.absolute = next(
            r
            for r in cls.v
            if target(r) == "move_to_pose" and "quaternion_wxyz" not in expert(r)["arguments"]
        )
        cls.delta = next(r for r in cls.v if target(r) == "move_relative")

    def test_matching(self):
        train = self.panels["matched_train"]
        self.assertEqual(Counter(map(stratum, self.v)), Counter(map(stratum, train)))
        self.assertEqual(len({r["id"] for r in train}), 2242)
        self.assertTrue({r["seed"] for r in train}.isdisjoint({r["seed"] for r in self.v}))

    def test_all_motion_round_trips(self):
        for x in self.v + self.panels["train_motion"]:
            if target(x) in MOVES:
                m = movement(x, expert(x))
                self.assertEqual(m["error_mm"], 0.0)
                self.assertTrue(m["pose_pass"])

    def test_paired_coverage(self):
        g = [evaluate(x, expert(x)) for x in self.v]
        self.assertEqual(paired_motion(g)["both"], 210)
        self.assertEqual(spatial(g)["within_1mm"], 510)
        self.assertTrue(all(x["exact"] for x in g))

    def test_frame_conversion(self):
        x = self.delta
        p, _ = tcp(x)
        y = evaluate(
            x, dict(name="move_to_pose", arguments=dict(position_m=endpoint(expert(x), p)))
        )
        self.assertFalse(y["tool"])
        self.assertTrue(y["motion"]["position_pass"])
        self.assertTrue(y["motion"]["other_representation"])
        self.assertFalse(y["motion"]["vector_swap"])

    def test_absolute_as_delta(self):
        p, _ = tcp(self.delta)
        cmd = dict(name="move_relative", arguments=dict(delta_m=endpoint(expert(self.delta), p)))
        d = evaluate(self.delta, cmd)
        self.assertTrue(d["motion"]["vector_swap"])
        self.assertFalse(d["motion"]["position_pass"])
        self.assertTrue(d["tool"])

    def test_rotation(self):
        self.assertAlmostEqual(quat_deg([1.0, 0, 0, 0], [-1.0, 0, 0, 0]), 0)
        self.assertAlmostEqual(quat_deg([1.0, 0, 0, 0], [1.0, 1, 0, 0]), 90)
        x = next(r for r in self.v if "quaternion_wxyz" in expert(r).get("arguments", {}))
        g = json.loads(json.dumps(expert(x)))
        g["arguments"]["quaternion_wxyz"] = [-v for v in g["arguments"]["quaternion_wxyz"]]
        r = evaluate(x, g)
        self.assertFalse(r["exact"])
        self.assertTrue(r["close"])

    def test_name_and_legality(self):
        r = evaluate(self.absolute, dict(name="move_to_pose", arguments=dict(position_m=[0, 0])))
        self.assertTrue(r["raw_name"])
        self.assertFalse(r["valid"])
        self.assertFalse(r["tool"])
        for y in ("?", '{"name":"wait","name":"wait","arguments":{}}', '{"finish":true}'):
            self.assertFalse(evaluate(self.delta, y)["valid"])

    def test_missing_motion_and_threshold(self):
        x = self.absolute
        cmd = json.loads(json.dumps(expert(x)))
        cmd["arguments"]["position_m"][0] += 0.0015
        good = evaluate(x, cmd)
        bad = evaluate(x, dict(name="observe_scene", arguments={}))
        s = spatial([good, bad])
        self.assertEqual((s["n"], s["emitted"], s["within_1mm"], s["within_2mm"]), (2, 1, 0, 1))
        self.assertAlmostEqual(s["error"]["mean"], 1.5)
        self.assertAlmostEqual(flatten(good)["dx_mm"], 1.5)

    def test_terminal(self):
        x = next(r for r in self.v if target(r) == "finish")
        wrong = dict(finish=True, status="unable", reason="test")
        self.assertFalse(evaluate(x, wrong)["close"])
        self.assertTrue(evaluate(self.delta, expert(x))["premature"])
        self.assertFalse(evaluate(self.delta, wrong)["premature"])

    def test_pair_bootstrap(self):
        a = [evaluate(r, expert(r)) for r in (self.absolute, self.delta)]
        b = [dict(x, tool=False) for x in a]
        s = paired(a, b, "tool", iterations=50)
        self.assertEqual(s["ci95"], [-1.0, -1.0])
        self.assertEqual(s["scenes"], len({x["seed"] for x in a}))
        with self.assertRaises(ValueError):
            paired(a, b[::-1], "tool")

    def test_label_parts(self):
        enc = Encoder(DATA)
        for x in [
            self.absolute,
            self.delta,
            next(r for r in self.v if target(r) == "finish"),
            next(r for r in self.v if "quaternion_wxyz" in expert(r).get("arguments", {})),
        ]:
            ids = enc.tok.encode(
                enc.render(x["messages"]).rpartition(HEADER)[2].removesuffix("\n"),
                add_special_tokens=False,
            )
            labels = partitions(enc.tok, ids)
            self.assertEqual(len(labels), x["layout"]["label_end"] - x["layout"]["label_start"])
            self.assertEqual("xyz" in labels, target(x) in MOVES)
            self.assertEqual(
                "rotation" in labels, "quaternion_wxyz" in expert(x).get("arguments", {})
            )

    def test_interrupted_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.jsonl"
            p.write_text('{"model":"m","index":0,"id":"i"}\n{"model":')
            self.assertEqual(completed(p, [dict(id="i")], "m"), 1)
            self.assertTrue(p.read_bytes().endswith(b"\n"))
            self.assertEqual(len(list(p.parent.glob("*.partial-*"))), 1)
            with self.assertRaises(ValueError):
                completed(p, [dict(id="x")], "m")
