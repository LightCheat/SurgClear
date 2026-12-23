"""Chronology, retained histories and evidence from actual read-only records."""

from copy import deepcopy
import json
import unittest

from phase1281.v1.cases import build, _compare, _read, _view
from phase1281.v1.common import OUT, P, SEEDS, lines, load
from phase1281.v1.metrics import scene, trigger


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = []
        for seed in SEEDS:
            p = P / "runs" / "D" / str(seed)
            k = trigger(list(lines(p / "interactions.jsonl")))["k"]
            if k:
                cls.rows.append(scene(p, "D", seed, k))
        cls.story = build(dict(branch=cls.rows))

    def test_crossed_bins(self):
        by_bin = {(b["at90"], b["original_strict"]): b for b in self.story["strata"]}
        self.assertEqual(
            {k: v["n"] for k, v in by_bin.items()},
            {(True, True): 5, (True, False): 6, (False, True): 2, (False, False): 3},
        )
        self.assertEqual(sum(v["missing"] for v in by_bin.values()), 0)
        self.assertEqual(sum(v["missing_home"] for v in by_bin.values()), 15)
        self.assertEqual(by_bin[(False, False)]["gain"], 0)
        self.assertEqual(by_bin[(False, True)]["gain"], 2)
        self.assertTrue(all(not case["pairs"] for case in self.story["branch"]))
        self.assertEqual(self.story["fresh"], [])
        with self.assertRaises(RuntimeError):
            build(dict(branch=self.rows[:1] * 2))
        json.dumps(self.story, allow_nan=False)

    def test_historical_cases(self):
        cases = {x["seed"]: x for x in self.story["branch"] if x["focus"]}
        self.assertEqual(set(cases), {12630014, 12630015, 12630019})
        cyc = cases[12630014]
        self.assertEqual(
            (cyc["k"], cyc["trigger"]["period"], len(cyc["trigger"]["targets"])),
            (115, 7, 7),
        )
        self.assertEqual(cyc["groups"]["D"]["suffix_repeat_rounds"], 14)
        self.assertTrue(cyc["groups"]["D"]["loop"])
        low = cases[12630015]
        self.assertFalse(low["at90"])
        self.assertEqual(low["groups"]["D"]["suffix_rejections"], 22)
        high = cases[12630019]
        self.assertTrue(high["at90"])
        self.assertTrue(high["groups"]["D"]["limit"])
        self.assertFalse(high["groups"]["D"]["gain"])

    def test_split_or_no_split(self):
        row = next(r for r in self.rows if r["seed"] == 12630007)
        k = row["k"]
        before = _read("branch", row)
        after = deepcopy(before)
        after["group"]["group"] = "alt"
        after["ds"][-1]["command"]["reason"] = "a different explanation"
        self.assertIsNone(_compare(before, after, k)["first_round"])
        after["view"][k]["prompt"] = "changed"
        after["view"][k + 1]["history"] = "changed"
        after["ds"][k + 1]["command"] = dict(name="wait", arguments={"seconds": 1.0})
        after["view"][k + 2]["history"] = "later"
        diff = _compare(before, after, k)
        self.assertEqual(diff["first_prompt_round"], k + 1)
        self.assertEqual(diff["first_round"], k + 2)
        self.assertEqual(diff["history_rounds"], [k + 2])
        self.assertEqual(diff["prior"]["D"]["round"], k + 1)
        self.assertEqual(diff["actions"]["alt"]["command"]["name"], "wait")

    def test_rgb_identity(self):
        path = P / "runs/D/12630007"
        first_img = next(
            a
            for a in lines(path / "decisions.jsonl")
            if any(isinstance(m["content"], list) for m in a["messages"])
        )
        files = load(path / "complete.json")["files"]
        v = _view(first_img, files)
        self.assertTrue(v["images"])
        alternative = _view(first_img, {**files, v["images"][0]: "other RGB"})
        self.assertNotEqual(v["history"], alternative["history"])
        self.assertNotEqual(v["prompt"], alternative["prompt"])

    def test_committed_branches(self):
        rows = self.rows.copy()
        for marker in (OUT / "branch").glob("D*/*/complete.json"):
            rows.append(load(marker.parent / "row.json"))
        report = build(dict(branch=rows))
        for case in report["branch"]:
            n = len(case["groups"])
            self.assertEqual(len(case["pairs"]), n * (n - 1) // 2)
            for pair in case["pairs"]:
                self.assertEqual(pair["first_prompt_round"], case["k"] + 1)
                f = pair["first_round"]
                if f:
                    self.assertGreater(f, case["k"])
                    self.assertEqual(pair["prior"][pair["before"]]["round"], f - 1)
                    self.assertTrue(
                        pair["events"][pair["before"]] or pair["events"][pair["after"]]
                    )
