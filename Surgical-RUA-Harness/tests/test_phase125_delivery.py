"""Checks for paired units, fork reproduction and file:// viewing. No private test set."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from closed_loop.__main__ import check_cache
from phase125.common import ARMS, MODELS, OLD, OUT, load, sha, signature
from phase125.runner import cache, jobs, path_for


@unittest.skipUnless((OUT / "summary.json").is_file(), "complete experiment first")
class Evidence(unittest.TestCase):
    def test_all_pairs_accounted(self):
        d = load(OUT / "scenes.json")
        s = load(OUT / "summary.json")
        self.assertEqual(len(d), 160)
        self.assertEqual(len(set((x["model"], x["arm"], x["seed"]) for x in d)), 160)
        for k in MODELS:
            self.assertEqual(s["preF_identical"][k], 20)
            for a in ARMS:
                sub = [x for x in d if x["model"] == k and x["arm"] == a]
                self.assertEqual(len(sub), 20)
                self.assertEqual(
                    sum(x["strict"] for x in sub), s["groups"][k][a]["all"]["strict"]
                )
                if a != "A":
                    p = s["paired"][k][a]["strict"]
                    self.assertEqual(
                        sum(len(p[v]) for v in ["both", "neither", "added", "lost"]), 20
                    )
                    self.assertEqual(
                        len(p["added"]) - len(p["lost"]),
                        sum(x["strict"] for x in sub)
                        - s["groups"][k]["A"]["all"]["strict"],
                    )
        for x in d:
            if x["strict"]:
                self.assertTrue(
                    x["claim"]
                    and x["off"]
                    and x["home"]
                    and x["review"]
                    and x["success"]
                    and not x["forced"]
                )
            if x["forced"] or x["unable"]:
                self.assertFalse(x["success"])

    def test_branch_rng_and_match(self):
        r = load(OUT / "branch_summary.json")
        self.assertEqual(r["result"]["n"], 13)
        for e in r["records"]:
            path = path_for("branch", "epoch_2", e["arm"], e["seed"])
            self.assertEqual(e["snapshot"], signature(load(path / "at_fork.json")))
            self.assertEqual(len(e["first6"]), min(6, e["actual_rounds"]))
            if e["arm"] == "B":
                self.assertTrue(load(path / "match.json")["matched_to_A"])
        self.assertEqual(r["result"]["matched"], 13)

    def test_content_and_replay(self):
        m = load(OUT / "freeze.json")
        self.assertEqual(
            m["protocol"]["original"], load(OLD / "main.json")["fingerprint"]
        )
        self.assertEqual(
            sha(OUT.parents[2] / "phase125/analysis.py"),
            load(OUT / "analysis_config.json")["sha256"],
        )
        for stage in ("branch", "main"):
            for k, a, s, n in jobs(m, stage):
                path = path_for(stage, k, a, s["seed"])
                self.assertTrue(check_cache(cache(m, stage, k, a, s, n), k, s, path))
                self.assertEqual(load(path / "initial.json"), s["initial"])
                replay = load(path / "replay.json")
                self.assertTrue(replay["same_guard"] and replay["verified"])
                self.assertFalse(load(path / "cleanup.json")["after"]["pump"])

    @unittest.skipUnless(shutil.which("microsoft-edge"), "Edge unavailable")
    def test_local_report(self):
        js = """<script>
function test(v,t){if(!v)throw Error(t)}
window.addEventListener("load",async()=>{
 try{
 test(document.querySelectorAll('#overview tbody tr').length===4,'overview');
 test(document.querySelectorAll('#grid button').length===80,'grid');
 await compare('epoch_2','FT',12444201);
 test(right.r.seed===12444201 && cursor===right.r.first_key,'first difference');
 test(left.r.first===70 && right.r.first===57,'real rejections');
 $('protected').click();test(cursor===70,'seek rejection');
 test($('left').textContent.includes('INSUFFICIENT_CLEARANCE'),'raw reply');
 test(document.querySelector('#left details.context').textContent.includes('role'),'context');
 $('next').click();test(cursor===71,'next');
 await compare('epoch_3','T',12444200);test(left.r.model==='epoch_3','epoch change');
 await compare('epoch_2','B',12444200);
 seek(40);test($('right').textContent.includes('拒绝记录'),'actual F');
 test($('left').querySelector('.scene img').getAttribute('src').includes('rgb/'),'RGB reference');
 test(left.d[38].prefix && !right.d[39].prefix,'branch boundary');
 $('filter').value='diff';grid();test(document.querySelectorAll('#grid tr').length>1,'outcomes');
 $('subset').value='common';efficiency();test($('efficiency').textContent.includes('71.50'),'common subset');
 document.body.textContent='PHASE125_OK';
 }catch(e){document.body.textContent='FAILED '+e.message}
});
</script>"""
        self.assertEqual(len(list((OUT / "traces").glob("*.js"))), 186)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            path = Path(tmp) / "index.html"
            page = (OUT / "report.html").read_text()
            path.write_text(
                page.replace("<head>", '<head><base href="../">').replace(
                    "</html>", js + "</html>"
                )
            )
            p = subprocess.run(
                [
                    "microsoft-edge",
                    "--headless",
                    "--no-first-run",
                    "--disable-background-networking",
                    "--disable-sync",
                    "--disable-gpu",
                    "--user-data-dir=" + tmp + "/profile",
                    "--virtual-time-budget=12000",
                    "--dump-dom",
                    path.as_uri(),
                ],
                capture_output=True,
                timeout=90,
            )
            self.assertIn(b"<body>PHASE125_OK", p.stdout, p.stdout[-450:])
