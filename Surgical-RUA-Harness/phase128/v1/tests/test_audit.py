"""CPU only. Historical checks read exclusively the 30 R1 new-development episodes."""

import csv
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from phase128.v1 import audit, baseline, metrics
from phase128.v1.common import ROOT, SEEDS, P, load


def cycle():
    # Threshold at t=2, substep 2. Substep 3 is billed, but its generation predates crossing.
    atoms = []

    def add(turn, index, name, t, pump, removed, **other):
        k = len(atoms) + 1
        atom = {
            "round": turn,
            "step": k,
            "substep_index": index,
            "executed": True,
            "source": "composite" if turn < 4 else "model",
            "command": {"name": name, "arguments": {}},
            "feedback": {"ok": True},
            "image": None,
            "frame_before": None,
            "frame_after": None,
            "start_s": t,
            "end_s": t,
        }
        atom.update(other)
        atoms.append(atom)
        return {
            "sucked": removed,
            "pump": pump,
            "collision": {"collision": False, "unsafe": False},
            "tcp": [0.0, 0.0, 1.0],
        }

    post = [
        add(1, 1, "set_suction", 0, True, 0),
        add(1, 2, "wait", 0, True, 0.95, end_s=2),
        add(1, 3, "set_suction", 2, False, 0.95),
        add(2, 1, "retreat", 2, False, 0.95),
        add(
            3, 1, "observe_scene", 2, False, 0.95, image="rgb/000001.png", frame_after=1
        ),
        add(
            3,
            2,
            "detect_blood",
            2,
            False,
            0.95,
            frame_before=1,
            frame_after=1,
            feedback={"ok": True, "frame_id": 1},
        ),
    ]
    atoms.append(
        {
            "round": 4,
            "step": None,
            "executed": False,
            "command": {"status": "completed"},
            "feedback": {"finished": True},
        }
    )
    ds = [{"latency_s": x} for x in (11, 5, 3, 2)]
    ds[-1].update(atoms[-1])
    m = {
        "before_cleanup": post[-1],
        "remaining_ml": 0.05,
        "overflow_ml": 0,
        "clearance_ratio": 0.95,
        "safety_stopped": False,
        "flags": {},
        "reason": "model_completed",
        "success": True,
        "model_finish": {"status": "completed"},
        "explicit_complete": True,
        "watchdog_calls": [],
        "tool_calls": 6,
    }
    return atoms, ds, post, {"initial_ml": 1, "home_z": 1}, m


class AtomicScoring(unittest.TestCase):
    def test_pivot_inside_composite(self):
        r = metrics.derive(*cycle())
        self.assertTrue(r["strict"])
        self.assertFalse(r["strict_single"])
        self.assertEqual(
            (r["post90_round"], r["post90_substep"], r["post90_step"]), (1, 2, 2)
        )
        self.assertEqual(
            (r["post90_rounds"], r["post90_inference_s"], r["post90_executed"]),
            (3, 10, 4),
        )
        self.assertEqual(r["post_pump_executed"], 3)

    def test_rejected_or_expired_review_not_strict(self):
        for bad in (
            {"start_s": 3},
            {"frame_after": 2},
            {"feedback": {"ok": False, "frame_id": 1}},
        ):
            args = cycle()
            args[0][-2].update(bad)
            r = metrics.derive(*args)
            self.assertTrue(r["legacy"])
            self.assertFalse(r["review"])
            self.assertFalse(r["strict"])

    def test_last_pump_only(self):
        args = cycle()
        args[2][4]["pump"] = True
        args[0][4]["command"]["name"] = "set_suction"
        args[0][5]["command"]["name"] = "set_suction"
        r = metrics.derive(*args)
        self.assertTrue(r["active_off"])
        self.assertFalse(r["retreat"] or r["review"] or r["strict"])

    def test_emergency_never_voluntary(self):
        for emergency_atom in (True, False):
            args = cycle()
            if emergency_atom:
                args[0][2]["source"] = "emergency"
            else:
                args[1][0]["composite"] = {"emergency": True}
            r = metrics.derive(*args)
            self.assertTrue(r["emergency"] and r["forced"])
            self.assertFalse(r["active_off"] or r["strict"])

    def test_wrong_claim_no_crossing(self):
        args = cycle()
        for x in args[2]:
            x["sucked"] = 0.0
        args[-1].update(success=False, clearance_ratio=0.0, remaining_ml=1.0)
        r = metrics.derive(*args)
        self.assertTrue(r["wrong"])
        self.assertFalse(r["strict"])
        self.assertIsNone(r["post90_rounds"])
        self.assertIsNone(r["post_gain_inference_s"])

    def test_false_score_must_raise(self):
        args = cycle()
        args[-1]["success"] = False
        with self.assertRaisesRegex(ValueError, "physical"):
            metrics.derive(*args)


class Audit(unittest.TestCase):
    def test_private_fields_and_paths(self):
        for text in (
            "removed_ml",
            "truth_pixels",
            "oracle_decision",
            "initial_ml",
            "/home/private",
            "rgb/1.png",
            "12630000",
        ):
            with self.assertRaisesRegex(RuntimeError, "private"):
                audit.clean_text([{"content": text}], SEEDS[0])
        self.assertEqual(
            audit.clean_text(
                [{"content": [{"type": "image", "image": "rgb/000001.png"}]}], SEEDS[0]
            ),
            ["rgb/000001.png"],
        )

    def test_edited_or_future_tool_pair(self):
        path = P / "development/new/R1" / str(SEEDS[0])
        _, ds, _ = metrics.streams(path)
        d = deepcopy(ds[2])
        history = [audit._pair(x, False) for x in ds[:2]]
        args = (d, SEEDS[0], "A", history, ["rgb/000001.png"], None, None)
        audit.check_prompt(*args)
        d["messages"][-3]["content"][-1]["image"] = "rgb/000002.png"
        with self.assertRaisesRegex(RuntimeError, "future"):
            audit.check_prompt(*args)
        d["messages"][-3]["content"][-1]["image"] = "rgb/000001.png"
        d["messages"][-2:] = audit._pair(ds[2], False)
        with self.assertRaisesRegex(RuntimeError, "latest"):
            audit.check_prompt(*args)

    def test_composite_preflight_and_expansion(self):
        from phase128.v1.composites import run

        c = {"name": "suction_for_duration", "arguments": {"duration_s": 0.1}}
        child = []

        def callback(cmd, source):
            v = [{"enabled": True}, {"pump": True}, {"enabled": False}][len(child)]
            fb = dict(v, ok=True)
            child.append(
                {
                    "command": cmd,
                    "feedback": fb,
                    "executed": True,
                    "source": source,
                    "start_s": 1.0,
                    "stop": None,
                }
            )
            return fb, None

        combo = run(
            c, callback, remaining_sim_s=1.0, remaining_requests=3, pump_enabled=False
        )
        audit.check_plan(c, combo, child, 237, False)
        with self.assertRaisesRegex(RuntimeError, "unreserved"):
            audit.check_plan(c, combo, child, 238, False)
        with self.assertRaisesRegex(RuntimeError, "unreserved"):
            audit.check_plan(c, combo, child, 237, True)
        combo["feedback"]["results"][0]["enabled"] = False
        with self.assertRaisesRegex(RuntimeError, "fabricated"):
            audit.check_plan(c, combo, child, 237, False)

    def test_hash_rejects_corruption(self):
        folder = P / "development/new/R1" / str(SEEDS[0])
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            baseline._files(folder, {"score.json": "0" * 64})

    def test_historical_a_all_30_against_original_review(self):
        from closed_loop import review

        # measure() constructs only a reporting path. Never call freeze_metrics.
        with (P / "results/new/scenes.csv").open(encoding="utf-8-sig") as src:
            old = {int(r["seed"]): r for r in csv.DictReader(src) if r["model"] == "R1"}
        self.assertEqual(sorted(old), list(SEEDS))
        with patch.object(review, "OUT", ROOT):
            for seed in SEEDS:
                path = P / "development/new/R1" / str(seed)
                actual = metrics.scene(path, "A", seed)
                prior = review.measure(path)["metrics"]
                for k, v in {
                    "active_off": "active_off",
                    "review": "reviewed",
                    "retreat": "retreat",
                    "claim": "explicit_complete",
                    "wrong": "wrong_claim",
                    "forced": "forced",
                    "collision": "contacts",
                    "legacy": "success",
                }.items():
                    self.assertEqual(actual[k], prior[v], (seed, k))
                self.assertEqual(
                    actual["strict"],
                    prior["closed_cycle"] and prior["explicit_complete"],
                )
                self.assertEqual(str(actual["strict"]), old[seed]["strict"])
                self.assertEqual(actual["reason"], old[seed]["end"])

    def test_rollback_and_frame_clock(self):
        seed = SEEDS[12]
        path = P / "development/new/R1" / str(seed)
        safety = load(path / "safety.json")
        self.assertTrue(any(x["kind"] == "rollback" for x in safety["events"]))
        self.assertTrue(audit.check(path, "A", seed)["ok"])


class Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = metrics.scene(P / "development/new/R1" / str(SEEDS[0]), "A", SEEDS[0])

    def test_paired_deltas_no_imputation(self):
        series = []
        for seed in range(6):
            series.append(dict(self.row, seed=seed, strict=False))
            if seed < 5:
                series.append(dict(self.row, group="E", seed=seed, strict=True))
        s = metrics.summarize(series)
        pair = s["paired"]["E_A"]
        self.assertEqual((pair["n"], pair["gained"], pair["lost"]), (5, 5, 0))
        self.assertEqual(pair["delta_strict"]["ci95"], [1.0, 1.0])
        self.assertEqual(pair["mcnemar_p"], 0.0625)
        self.assertEqual(pair["shared"]["n"], 0)
        self.assertIsNone(pair["shared"]["before"]["rounds"]["mean"])
        json.dumps(s, allow_nan=False)
        self.assertEqual(metrics.summarize(series[::-1])["paired"], s["paired"])

    def test_scene_pair_must_be_unique_and_matched(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            metrics.summarize([self.row, self.row])
        with self.assertRaisesRegex(ValueError, "unequal"):
            metrics.pairs([self.row, dict(self.row, group="E", state="wrong")])

    def test_empty_partial_panel(self):
        self.assertEqual(metrics.summarize([])["groups"], {})
        self.assertEqual(metrics.pairs([self.row]), [])
        self.assertEqual(metrics.distribution([None])["n"], 0)
