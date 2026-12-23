"""Artifact-level tests. Run after the four batches and report build."""

import base64
import csv
import hashlib
import io
import json
import math
import re
import unittest

from PIL import Image

from training.offline.ablation import CONDITIONS
from training.offline.geometry import CASES
from training.offline.protocol import DATA, MODELS, OUT, load, rows
from training.offline.run import signature


class OfflineArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = load(OUT / "all_results.json")
        cls.val = list(rows(DATA / "validation.jsonl"))
        cls.meta = load(OUT / "manifest.json")
        cls.fingerprint = signature(cls.meta)

    def test_stages(self):
        self.assertEqual(
            [load(OUT / f"{k}_done.json")["done"] for k in ("repro", "full", "vision", "probes")],
            [100, 28944, 2400, 240],
        )
        self.assertLess(
            load(OUT / "repro_done.json")["time"], load(OUT / "full_done.json")["start"]
        )

    def test_unmodified_validation(self):
        for m in MODELS:
            total = 0
            for rec, r in zip(rows(OUT / m / "generate_validation.jsonl"), self.val, strict=True):
                self.assertEqual(rec["id"], r["id"])
                self.assertEqual(
                    rec["cache_key"],
                    signature(
                        [self.fingerprint, m, "generate", "validation", r["id"], r["messages"][:-1]]
                    ),
                )
                t = rec["output"]
                self.assertEqual(t["input_tokens"], r["layout"]["label_start"])
                self.assertEqual(len(t["token_ids"]), t["generated_tokens"])
                self.assertEqual(
                    t["token_hash"],
                    hashlib.sha256(
                        b"".join(i.to_bytes(8, "little") for i in t["token_ids"])
                    ).hexdigest(),
                )
                total += 1
            self.assertEqual(total, 2242)

    def test_counts(self):
        for s in self.stats["models"].values():
            d = s["diagnostics"]
            self.assertEqual(s["n"], 2242)
            self.assertEqual(s["repeat_25"], 25)
            self.assertEqual(sum(v["n"] for v in s["kind"].values()), 2242)
            self.assertEqual(d["cohorts"]["with_parameters"]["n"], 1169)
            for matrix in [d["named"], d["legal"], d["terminal"]["matrix"]]:
                self.assertEqual(sum(sum(row.values()) for row in matrix.values()), 2242)
            self.assertEqual(d["terminal"]["expected_stop"], 20)
            self.assertEqual(sum(s["errors"].values()), 2242)
            self.assertEqual(s["motion"]["all"]["n"], 510)
            self.assertEqual(s["validation_loss"]["all"]["tokens"], 101407)
            self.assertAlmostEqual(
                sum(v["contribution"] for v in s["validation_loss"]["all"]["fields"].values()),
                s["validation_loss"]["all"]["loss"],
            )

    def test_interventions(self):
        for m in MODELS[:2]:
            baseline = {
                x["id"]: x["output"]["token_hash"]
                for x in rows(OUT / m / "generate_validation.jsonl")
            }
            for c in CONDITIONS:
                g = self.stats["vision"][m][c]
                a = list(rows(OUT / m / f"vision_{c}.jsonl"))
                self.assertEqual(len(a), 200)
                if c == "A":
                    self.assertTrue(all(baseline[x["id"]] == x["output"]["token_hash"] for x in a))
                before = self.stats["vision"][m]["A"]["all"]["close"]
                self.assertEqual(g["all"]["close"] - before, g["all"]["gained"] - g["all"]["lost"])

    def test_report_and_rgb(self):
        html = (OUT / "report.html").read_text()
        data = json.loads(html.split('id="payload">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(len(data["cases"]), 2242)
        self.assertEqual(list(CASES), data["focus"])
        for k, v in data["rgb"].items():
            self.assertEqual(base64.b64decode(v), (DATA / k).read_bytes())
        for x, r in zip(data["cases"], self.val, strict=True):
            self.assertEqual(x["history"], r["messages"][:-1])
            self.assertEqual(set(x["predictions"]), set(MODELS))
        self.assertEqual(len(data["charts"]), 7)
        for v in data["charts"].values():
            with Image.open(io.BytesIO(base64.b64decode(v))) as im:
                im.verify()
        for md in ("spatial.md", "vision.md"):
            for link in re.findall(r"\]\(([^)]+)\)", (OUT / md).read_text()):
                self.assertTrue((OUT / link).exists(), link)

    def test_all_projections(self):
        with (OUT / "geometry.csv").open(encoding="utf-8-sig") as f:
            motion = list(csv.DictReader(f))
        self.assertEqual(len(motion), 2040)
        for row in motion:
            if row["normal_mm"]:
                self.assertAlmostEqual(
                    float(row["error_mm"]),
                    math.hypot(float(row["normal_mm"]), float(row["tangent_mm"])),
                    places=7,
                )
        for m, v in self.stats["geometry"].items():
            self.assertEqual(
                v["all"]["projectable"],
                sum(x["model"] == m and bool(x["normal_mm"]) for x in motion),
            )


if __name__ == "__main__":
    unittest.main()
