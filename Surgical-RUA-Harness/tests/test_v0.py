"""CPU checks for the V0 run. Only the 12-R split is loaded."""

import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from training.sft.train import groups, schedule, total_labels
from training.sft.v0_audit import inspect_steps, weighted
from training.sft.v0_data import DATA, KINDS, config, hashes, plans, rows
from training.sft.v0_gallery import judgment
from training.sft.v0_model import compare_action
from training.sft.v0_store import atomic_dir, valid_dir


class V0Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = list(rows(DATA / "train.jsonl"))
        cls.val = list(rows(DATA / "validation.jsonl"))
        cls.cfg = config("sft_v0")
        cls.plan = plans(cls.train, cls.val, cls.cfg)

    def test_split(self):
        self.assertIn("train.jsonl", hashes())
        seeds = [{x["seed"] for x in split} for split in (self.train, self.val)]
        self.assertEqual((len(seeds[0]), len(seeds[1])), (80, 20))
        self.assertTrue(seeds[0].isdisjoint(seeds[1]))
        self.assertTrue(all(310000 <= s < 400000 for group in seeds for s in group))

    def test_formal_natural_order(self):
        self.assertEqual(self.plan, plans(self.train, self.val, self.cfg))
        self.assertEqual(len(self.plan["epochs"]), 3)
        self.assertNotEqual(self.plan["epochs"][0], self.plan["epochs"][1])
        for epoch in self.plan["epochs"]:
            self.assertEqual(sorted(epoch), list(range(8795)))
            updates = groups(epoch, self.cfg["accumulate"])
            self.assertEqual(len(updates), 1100)
            self.assertEqual(len(updates[-1]), 3)
            self.assertEqual(sum(total_labels([self.train[i] for i in g]) for g in updates), 397762)

    def test_fixed_validation(self):
        for key, n in [("subset", 25), ("generation", 5)]:
            indices = self.plan[key]
            self.assertEqual(len(indices), len(set(indices)))
            self.assertEqual(Counter(self.val[i]["kind"] for i in indices), dict.fromkeys(KINDS, n))
        panel = [self.val[i] for i in self.plan["generation"]]
        self.assertEqual({x["layout"]["images"] for x in panel}, {1, 2})
        self.assertTrue(any("tool_calls" not in x["messages"][-1] for x in panel))

    def test_smoke_coverage(self):
        cfg = config("sft_smoke")
        order = plans(self.train, self.val, cfg)["epochs"][0]
        self.assertEqual(len(order), 800)
        self.assertEqual(len(set(order)), 800)
        self.assertEqual({self.train[i]["kind"] for i in order}, set(KINDS))
        self.assertEqual({self.train[i]["layout"]["images"] for i in order}, {0, 1, 2})
        self.assertEqual(max(self.train[i]["layout"]["tokens"] for i in order), 4081)

    def test_loss_normalization(self):
        self.assertAlmostEqual(
            weighted(
                [dict(loss_sum=8, supervised_tokens=2), dict(loss_sum=3, supervised_tokens=3)]
            ),
            2.2,
        )
        train = [
            dict(
                id=str(i),
                kind="normal",
                layout=dict(tokens=10, label_start=i + 1, label_end=9, images=1),
            )
            for i in range(3)
        ]
        micro = [
            dict(**x["layout"], id=x["id"], kind=x["kind"], duration_s=1.0, loss_sum=1.0)
            for x in train
        ]
        count = total_labels(train)
        step = dict(
            step=1,
            epoch=1,
            visits=3,
            micro=micro,
            loss_sum=3.0,
            loss=3 / count,
            supervised_tokens=count,
            seconds=1.0,
            lr=0.001,
            grad_norm=1.0,
            input_tokens=30,
        )
        inspect_steps([step], [[0, 1, 2]], train, self.cfg)
        for wrong in (
            dict(loss=3 / 8),
            dict(grad_norm=math.inf),
            dict(micro=micro[::-1]),
            dict(visits=8),
        ):
            with self.assertRaises(ValueError):
                inspect_steps([{**step, **wrong}], [[0, 1, 2]], train, self.cfg)

    def test_schedule(self):
        self.assertAlmostEqual(schedule(0, 3300, 165), 1 / 165)
        self.assertEqual(schedule(164, 3300, 165), 1.0)
        self.assertGreater(schedule(3299, 3300, 165), 0)
        self.assertEqual(schedule(3300, 3300, 165), 0)
        continuous = [schedule(i, 100, 5) for i in range(100)]
        resumed = [schedule(i, 100, 5) for i in range(50, 100)]
        self.assertEqual(continuous[50:], resumed)

    def test_tool_grading(self):
        for i in self.plan["generation"]:
            row = self.val[i]
            msg = row["messages"][-1]
            answer = (
                msg["content"]
                if not msg.get("tool_calls")
                else "<tool_call>\n"
                + json.dumps(msg["tool_calls"][0]["function"])
                + "\n</tool_call>"
            )
            self.assertTrue(compare_action(row, answer)["arguments_exact"])
            for bad in (
                "",
                '{"name":"unknown","arguments":{}}',
                '{"finish":true}',
                '{"name":"wait","arguments":{"duration_s":NaN}}',
            ):
                self.assertFalse(compare_action(row, bad)["valid"])

    def test_distance_grading(self):
        def call(delta):
            return dict(name="move_relative", arguments=dict(delta_m=[delta, 0, 0], speed_m_s=0.02))

        row = {"messages": [dict(tool_calls=[dict(function=call(0.005))])]}
        small = compare_action(row, json.dumps(call(0.0059)))
        large = compare_action(row, json.dumps(call(0.015)))
        self.assertTrue(small["arguments_close"])
        self.assertFalse(small["arguments_exact"])
        self.assertFalse(large["arguments_close"])
        self.assertIn("10.000 mm", judgment(large))

    def test_atomic_integrity(self):
        def write(folder):
            (folder / "adapter_config.json").write_text("{}")
            (folder / "adapter_model.safetensors").write_bytes(b"test fixture")

        with tempfile.TemporaryDirectory() as d:
            destination = Path(d) / "unit"
            atomic_dir(destination, write)
            self.assertTrue(valid_dir(destination))
            (destination / "adapter_model.safetensors").write_bytes(b"")
            self.assertFalse(valid_dir(destination))


if __name__ == "__main__":
    unittest.main()
