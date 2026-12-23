from copy import deepcopy
import unittest

from phase1281.v1.audit import audit_case
from phase1281.v1.common import P, V6, lines, load
from phase1281.v1.metrics import trigger, paired, _independent, scene


class Audit(unittest.TestCase):
    def test_history_and_counterfactual(self):
        folder = P / "runs/D/12630007"
        atoms = list(lines(folder / "interactions.jsonl"))
        post = list(lines(folder / "post.jsonl"))
        initial = load(folder / "initial.json")
        score = load(folder / "metrics.json")
        self.assertEqual(trigger(atoms), dict(k=81, kind="R"))
        timeline = deepcopy(atoms[:82])
        timeline[-1] = {
            "feedback": {},
            "executed": False,
            "command": None,
            "frame_after": None,
        }
        self.assertEqual(trigger(timeline), trigger(atoms))
        self.assertIsNone(trigger(atoms[:81])["k"])
        baseline, extra = _independent(atoms, post, initial, score, 81)
        self.assertTrue(baseline["strict"])
        self.assertTrue(extra["at90"])
        self.assertEqual(
            extra["at_clearance"],
            post[atoms[80]["step"] - 1]["sucked"] / initial["initial_ml"],
        )
        stale = deepcopy(atoms)
        for a in stale:
            if (a["command"] or {}).get("name") == "detect_blood":
                a["feedback"]["frame_id"] = -1
        missing, _ = _independent(stale, post, initial, score, 81)
        self.assertTrue(missing["legacy"] and missing["claim"])
        self.assertFalse(missing["strict"] or missing["review"])
        wrong, _ = _independent(
            atoms, post, dict(initial, initial_ml=initial["initial_ml"] * 2), score, 81
        )
        self.assertTrue(wrong["wrong"] and not wrong["strict"])
        with self.assertRaises(RuntimeError):
            _independent(atoms, post, initial, dict(score, before_cleanup={}), 81)

    def test_branch_alignment(self):
        folder = P / "runs/D/12630014"
        r = scene(folder, "D", 12630014, 115)
        self.assertEqual(r["trigger_kind"], "L7")
        self.assertEqual(r["suffix_rounds"], 14)
        self.assertEqual(r["suffix_requests"], 14)
        self.assertLess(r["suffix_input_tokens"], r["input_tokens"])
        with self.assertRaises(RuntimeError):
            scene(folder, "D", 12630014, 116)
        improved = paired([r], [dict(r, strict=True)])
        self.assertEqual(improved["gained_seeds"], [12630014])
        self.assertEqual(improved["delta_strict"]["ci95"], [1.0, 1.0])
        self.assertIsNone(improved["shared"]["delta_strict"]["difference"])
        self.assertEqual(improved["mcnemar_p"], 1.0)
        with self.assertRaises(RuntimeError):
            paired([r], [dict(r, state="different")])
        with self.assertRaises(RuntimeError):
            paired([r, r], [r, r])

    def test_original_a_and_d(self):
        for root, g in [(P / "runs/D", "D"), (V6 / "development/new/R1", "A")]:
            a = audit_case(root / "12630000", g)
            self.assertTrue(a["ok"] and a["verified"] and a["strict"])
            self.assertEqual(a["requests"], a["row"]["suffix_requests"])
