"""Black-box timing and progress checks. The path column is synthetic text."""
import json
import unittest
from pathlib import Path

from phase127.v1 import contracts, perf, progress


def scene(seed, wall, inference, arm="F"):
    model = "epoch_2"
    label = (f"outputs/closed_loop/v0_02/main/{model}/{seed}" if arm == "A"
             else f"outputs/phase12_5/v1/main/{model}/{arm}/{seed}")
    return dict(model=model, seed=str(seed), arm=arm, path=label,
                wall_s=str(wall), inference_s=str(inference), sim_s="21",
                tokens="100", generated="7", rounds="2", calls="3")


def main_stream(durations):
    plan, events = [], [dict(stage="main", event="start", time=0, total=len(durations))]
    t = 0
    for n, d in enumerate(durations, 1):
        plan.append(dict(stage="main", group="epoch_2/F", split="main", task_id=str(n)))
        identity = dict(stage="main", model="epoch_2", arm="F", seed=n, index=n)
        events.append(dict(identity, event="start_case", time=t))
        t += d
        events.append(dict(identity, event="done", time=t, seconds=d-1, replay_s=1, rounds=2))
    events.append(dict(stage="main", event="complete", time=t, total=len(durations)))
    return plan, events


def dev(group="g", split="new", n=1):
    return dict(stage="dev", group=group, split=split, task_id=str(n))


def evidence(event, t, group="g", split="new", n=1):
    return dict(event=event, utc_s=t, group=group, split=split, n=n)


class Timing(unittest.TestCase):
    def test_weighted_ratio_reuse_and_separate_replay(self):
        rows = [scene(1, 2, 1), scene(2, 8, 8), scene(1, 90, 1, "A")]
        context = [{key: r[key] for key in ("model", "arm", "seed", "rounds")} for r in rows[:2]]
        _, events = main_stream([3, 9])
        events.append(dict(events[2], stage="branch", replay_s=99))
        events.append(dict(events[4], stage="pilot", replay_s=99))
        result = perf.analyze(rows, events, context)
        self.assertEqual(result["schema_version"], contracts.SCHEMA_VERSION)
        self.assertEqual(result["reuse"]["count"], 1)
        self.assertEqual(result["all"]["wall_s"], 100)
        new = result["new"]
        expected = dict(count=2, wall_s=10, inference_s=9, residual_s=1,
                        replay_s=2, rounds=4, calls=6, tokens=200, generated=14,
                        median_wall_s=5)
        for key, value in expected.items():
            self.assertEqual(new[key], value, key)
        self.assertAlmostEqual(new["inference_ratio"], 0.9)
        self.assertNotAlmostEqual(new["inference_ratio"], 0.75)
        self.assertEqual(result["by_arm"]["F"]["count"], 2)
        json.dumps(result, allow_nan=False)

    def test_zero_denominator(self):
        result = perf.analyze([scene(1, 0, 0)], [], [])
        self.assertIsNone(result["new"]["inference_ratio"])
        self.assertTrue(result["issues"])
        json.dumps(result, allow_nan=False)

    def test_missing_excluded_from_ratio_on_both_sides(self):
        bad = scene(2, 100, 0)
        del bad["inference_s"]
        result = perf.analyze([scene(1, 2, 1), bad], [], [])
        self.assertAlmostEqual(result["new"]["inference_ratio"], 0.5)
        self.assertTrue(result["issues"])
        json.dumps(result, allow_nan=False)

    def test_duplicate_cannot_inflate_totals(self):
        row = scene(1, 2, 1)
        result = perf.analyze([row, row.copy(), scene(2, 8, 8)], [], [])
        self.assertEqual(result["new"]["count"], 2)
        self.assertEqual(result["new"]["wall_s"], 10)
        self.assertTrue(result["issues"])

    def test_invalid_and_conflicting_times_reported(self):
        for bad in ("NaN", "-2", "Infinity", "3"):
            with self.subTest(inference_s=bad):
                row = scene(1, 2, bad)
                _, events = main_stream([3])
                result = perf.analyze([row], events, [row])
                self.assertIsNone(result["new"]["inference_ratio"])
                self.assertTrue(result["issues"])
                json.dumps(result, allow_nan=False)


class Progress(unittest.TestCase):
    def test_bad_json_tail_reordering_duplicate_index_and_group_identity(self):
        fixture = Path(__file__).absolute().parents[1] / "fixtures/truncated.jsonl"
        data = contracts.read_bytes(fixture).decode("utf-8")
        events, issues = contracts.parse_events(data)
        self.assertEqual([e["line"] for e in issues], [2, 6])
        self.assertEqual(len(events), 4)
        plan = [dev(), dev("h")]
        early = progress.summarize(events, plan, 2)
        self.assertEqual((early["done"], early["running"]), (0, 1))
        late = progress.summarize(events, plan, 9)
        self.assertEqual((late["total"], late["done"], late["running"]), (2, 1, 1))
        self.assertEqual(len(late["groups"]), 2)
        self.assertIsNone(late["eta_s"])
        self.assertEqual(late["schema_version"], contracts.SCHEMA_VERSION)

    def test_cache_commit_recycle_and_panel_are_distinct(self):
        plan = [dev(), dev(split="old"), dev(n=2), dev(n=3)]
        events = [evidence("cache_hit", 1, split="old"), evidence("cache_hit", 1, split="old"),
                  dict(event="independent_load", utc_s=2, group="g"),
                  evidence("dev_start", 3),
                  dict(event="release_after_commit", utc_s=4, task="dev", args=["g"]),
                  evidence("commit", 5, n=2),
                  dict(event="panel_complete", utc_s=6, task="dev", group="g")]
        before = progress.summarize(events, plan, 4)
        self.assertEqual((before["done"], before["cached"]), (1, 1))
        self.assertEqual((before["running"], before["unknown"]), (0, 1))
        final = progress.summarize(events, plan, 6)
        self.assertEqual((final["total"], final["done"], final["cached"]), (4, 2, 1))
        self.assertEqual(final["unknown"], 2)
        self.assertIsNone(final["eta_s"])

    def test_retries_and_skips(self):
        def at(task, event, t, attempt):
            return dict(task, event=event, source="synthetic", time_s=t, attempt=attempt)

        plan = [dev(), dev(n=2)]
        events = [at(plan[0], "start_case", 1, 1), at(plan[0], "failed", 2, 1),
                  at(plan[0], "start_case", 3, 2), at(plan[0], "done", 4, 2),
                  at(plan[0], "done", 4, 2), at(plan[1], "skipped", 5, 1)]
        failed = progress.summarize(events, plan, 2)
        self.assertEqual((failed["failed"], failed["done"]), (1, 0))
        recovered = progress.summarize(events, plan, 5)
        self.assertEqual((recovered["done"], recovered["failed"], recovered["skipped"]), (1, 0, 1))

    def test_no_plan_no_eta(self):
        result = progress.summarize([evidence("dev_done", 4)], None, 6)
        self.assertIsNone(result["total"])
        self.assertIsNone(result["eta_s"])

    def test_superseded_attempt_cannot_complete_a_retry(self):
        plan = [dev()]
        events = [dict(plan[0], event=kind, source="synthetic", time_s=t, attempt=a)
                  for t, a, kind in ((1, 1, "start_case"), (2, 1, "failed"),
                                     (3, 2, "start_case"), (4, 1, "done"), (5, 2, "done"))]
        pending = progress.summarize(events, plan, 4)
        self.assertEqual((pending["done"], pending["running"], pending["samples"]), (0, 1, 0))
        final = progress.summarize(events, plan, 5)
        self.assertEqual((final["done"], final["running"]), (1, 0))

    def test_missing_final_evidence_does_not_define_actual_runtime(self):
        plan, events = main_stream([10] * 20)
        result = progress.backtest(events[:-2], plan)
        self.assertTrue(result["points"])
        self.assertIsNone(result["mae_s"])
        for point in result["points"]:
            self.assertIsNone(point["actual_s"])
            self.assertIsNone(point["abs_error_s"])

    def test_backtest_resists_future_changes(self):
        plan, events = main_stream([10] * 20)
        _, altered = main_stream([10] * 10 + [30] * 10)
        result = progress.backtest(events, plan)
        self.assertEqual(result["schema_version"], contracts.SCHEMA_VERSION)
        points = result["points"]
        self.assertEqual([p["fraction"] for p in points], [0.25, 0.5, 0.75, 0.9])
        first = points[0]
        other = progress.backtest(altered, plan)["points"][0]
        self.assertEqual(first["as_of_s"], 50)
        self.assertIsNotNone(first["predicted_s"])
        self.assertEqual(first["predicted_s"], other["predicted_s"])
        self.assertEqual((first["actual_s"], other["actual_s"]), (150, 350))
        prefix = [e for e in events if e["time"] <= first["as_of_s"]]
        self.assertEqual(first["predicted_s"], progress.summarize(prefix, plan, 50)["eta_s"])
        errors = []
        for p in points:
            err = abs(p["predicted_s"] - p["actual_s"])
            self.assertAlmostEqual(p["abs_error_s"], err)
            errors.append(err)
        self.assertAlmostEqual(result["mae_s"], sum(errors) / 4)
        json.dumps(result, allow_nan=False)
