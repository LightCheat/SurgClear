"""Acceptance coverage for the 12.4.3 protocol. Does not invoke a simulator or GPU."""

import json
import unittest
from collections import Counter

from training.offline.ablation import change_rgb, prepare
from training.offline.diagnostics import (
    TOOLS,
    after_intake,
    classify,
    feedback_categories,
    matrix,
    prf,
    terminal,
)
from training.offline.extra import metricrow
from training.offline.geometry import CASES, describe, diagnose, project
from training.offline.metrics import movement
from training.offline.probes import prompts, response_ok
from training.offline.protocol import DATA, MODELS, MOVES, OUT, expert, rows, target
from training.offline.run import signature
from training.sft.encoding import images
from training.sft.v0_model import compare_action


class OfflineStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.val = list(rows(DATA / "validation.jsonl"))
        cls.byid = {v["id"]: v for v in cls.val}
        cls.panel, cls.info = prepare(cls.val)
        cls.refs = {r["id"]: describe(r) for r in cls.val if target(r) in MOVES}

    def test_pretest_hashes(self):
        from training.offline.protocol import V0, load

        for m in MODELS:
            actual = list(rows(OUT / m / "repro_repro.jsonl"))
            expected = load(V0 / f"examples/{m}.json")
            self.assertEqual(
                [(r["id"], r["output"]["token_hash"]) for r in actual],
                [(r["id"], r["output"]["token_hash"]) for r in expected],
            )

    def test_centimeter_cases(self):
        expected = dict(
            zip(CASES, [(12.1302, 10.6819, 5.7479), (14.1239, -3.7455, 13.6182)], strict=True)
        )
        for item in rows(OUT / "epoch_1/repro_repro.jsonl"):
            k = item["id"]
            if k not in expected:
                continue
            r = self.byid[k]
            m = metricrow(r, item)["motion"]
            d = diagnose(self.refs[k], item["output"]["parsed"], m)
            for a, b in zip(
                expected.pop(k), [m["error_mm"], d["normal_mm"], d["tangent_mm"]], strict=True
            ):
                self.assertAlmostEqual(a, b, places=3)
        self.assertFalse(expected)

    def test_all_correspondences(self):
        self.assertEqual(len(self.refs), 510)
        self.assertEqual(sum(v["normal"] is not None for v in self.refs.values()), 496)
        for k, v in self.refs.items():
            r = self.byid[k]
            y = movement(r, expert(r))
            self.assertAlmostEqual(y["error_mm"], 0)
            self.assertEqual(diagnose(v, expert(r), y)["classification"], "within_1mm")

    def test_projection(self):
        self.assertEqual(project([3, 4, -6], [0, 0, 7]), (-6.0, 5.0))
        self.assertEqual(project([3, 4, 0], None), (None, None))

    def test_type_and_missing(self):
        r = next(x for x in self.val if target(x) == "move_relative")

        def grade(args):
            text = json.dumps(dict(name="move_relative", arguments=args))
            return classify(r, compare_action(r, text))

        self.assertTrue(grade({})["missing"])
        self.assertTrue(grade({"delta_m": [0, 1, True]})["type_error"])
        self.assertTrue(grade({"delta_m": [0, 1, 1]})["ref_missing"])
        self.assertFalse(grade({"delta_m": [0, 1, 1]})["missing"])

    def test_no_false_coverage(self):
        count = Counter(k for r in self.val for k in feedback_categories(r)[0])
        self.assertEqual(count["MOTION_REJECTED"], 60)
        self.assertEqual(count["TARGET_LOST"], 0)
        self.assertEqual(count["NO_SUCTION_PROGRESS"], 6)
        review = Counter(after_intake(r) for r in self.val)
        self.assertEqual(review["observe_scene"], 90)
        self.assertEqual(review["continue_cleaning"], 50)

    def test_three_way_exit(self):
        a = [
            dict(ref_status=x, action_status=y)
            for x, y in [
                ("continue", "completed"),
                ("continue", "unable"),
                ("completed", "continue"),
                ("completed", "completed"),
                ("unable", "invalid"),
            ]
        ]
        d = terminal(a)
        self.assertEqual(d["accuracy"], 0.2)
        self.assertEqual(d["false_rate"], 0.5)
        self.assertEqual(d["early_rate"], 1)
        self.assertEqual(d["not_ended_rate"], 1 / 3)
        self.assertEqual(d["invalid"], 1)

    def test_zero_support(self):
        mat = matrix([dict(a="finish", b="invalid")], "a", "b", TOOLS)
        self.assertEqual(len(mat), 15)
        self.assertEqual(len(mat["finish"]), 16)
        self.assertIsNone(prf(mat)["get_robot_state"]["recall"])
        self.assertEqual(prf(mat)["finish"]["recall"], 0)

    def test_vision_protocol(self):
        self.assertEqual(len(self.panel), 200)
        self.assertEqual(
            set(Counter((x["kind"], x["seed"]) for x in self.info["selected"]).values()), {2}
        )
        for item in self.info["selected"]:
            self.assertNotEqual(item["seed"], item["donor_seed"])
            g = self.panel[item["id"]]
            self.assertEqual(g["A"], self.byid[item["id"]]["messages"][:-1])
            self.assertEqual(change_rgb(g["C"]), g["B"])
            self.assertEqual(images(g["B"]), [])
            self.assertNotEqual(images(g["C"]), images(g["A"]))
            self.assertLess(len(g["D"]), len(g["A"]))
            self.assertEqual(images(g["D"]), images(g["A"]))
            self.assertCountEqual(g["F"], g["A"])
            for m in g["D"]:
                if m["role"] == "assistant":
                    self.assertIn("tool_calls", m)

    def test_feedback_probes(self):
        probes = prompts(self.val)
        self.assertEqual(len(probes), 60)
        for p in probes:
            last = json.loads(p["prompt"][-1]["content"])
            self.assertFalse(last["ok"])
            self.assertEqual(last["error"], p["code"])
            self.assertFalse(response_ok(p, dict(name="set_suction", arguments=dict(enabled=True))))
            if p["code"] == "TARGET_LOST":
                self.assertFalse(
                    response_ok(
                        p, dict(name="localize_blood", arguments=dict(target_id="blood_999"))
                    )
                )

    def test_model_and_input_scope(self):
        h = next(iter(self.panel.values()))
        self.assertEqual(len({signature([v, k, h[k]]) for v in MODELS for k in h}), 24)


if __name__ == "__main__":
    unittest.main()
