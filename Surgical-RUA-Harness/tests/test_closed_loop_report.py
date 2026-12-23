"""End-to-end audit. Reads only the named development ledger, never other splits."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from closed_loop.protocol import OUT, load, sha
from closed_loop.report import assemble, paired, samples
from closed_loop.review import reviewed, stale_events


class DiagnosticTests(unittest.TestCase):
    def test_fault_copy(self):
        data = load(OUT / "risk.json")["fault_copy"]
        calls = [
            dict(
                round=i,
                command=x["command"],
                feedback=x["feedback"],
                executed=x["sent"],
                frame_before=x["before"],
                frame_after=x["after"],
                start_s=x["sim_s"],
                end_s=x["sim_s"],
                image="observation" if x["new_rgb"] else None,
            )
            for i, x in enumerate(data, 1)
        ]
        events = stale_events(calls)
        self.assertEqual(
            [e["kind"] for e in events],
            ["wrong_id", "no_current_frame", "no_current_frame", "wrong_id"],
        )
        self.assertEqual([e["reused"] for e in events], [True, False, False, True])
        self.assertEqual(events[1]["fresh_round"], 9)
        self.assertEqual(events[1]["valid_use_round"], 11)
        self.assertTrue(reviewed(calls, 5))
        self.assertFalse(reviewed(calls, 11))

    @unittest.skipUnless(
        (OUT / "debug_pass.json").is_file(), "debug check after replay"
    )
    def test_pilot(self):
        from training.sft.encoding import images
        from trajectory_collection.trajectory_schema import rows

        d = samples("debug")
        self.assertEqual(len(d), 5)
        self.assertEqual({x["metrics"]["group"] for x in d}, {"epoch_2"})
        self.assertTrue(all(x["metrics"]["replay"]["verified"] for x in d))
        self.assertTrue(
            any(
                len(images(x["messages"])) == 2
                for a in d
                for x in rows(OUT / a["metrics"]["relative"] / "interactions.jsonl")
            )
        )
        calls = set().union(*(a["metrics"]["tool_counts"] for a in d))
        self.assertFalse(
            set(
                "observe_scene detect_blood localize_blood move_relative move_to_pose set_suction wait retreat".split()
            )
            - calls
        )

    @unittest.skipUnless((OUT / "main_pass.json").is_file(), "requires complete main")
    def test_pairing_and_accounting(self):
        d = samples("main")
        self.assertEqual(len(d), 100)
        self.assertEqual(
            len({(a["metrics"]["group"], a["metrics"]["seed"]) for a in d}), 100
        )
        self.assertEqual(len({a["metrics"]["state"] for a in d}), 20)
        self.assertEqual(len({a["metrics"]["fingerprint"] for a in d}), 1)
        seeds = {s["seed"] for s in load(OUT / "debug.json")["scenarios"]}
        self.assertTrue(all(x["metrics"]["seed"] not in seeds for x in d))
        self.assertEqual(
            sha(Path(__file__).resolve().parents[1] / "closed_loop/review.py"),
            load(OUT / "analysis.json")["sha256"],
        )
        summary = load(OUT / "summary.json")
        self.assertEqual(assemble(d), summary["groups"])
        self.assertEqual(paired(d), summary["paired"])
        for a in d:
            m = a["metrics"]
            self.assertEqual(m["success"], all(m["conditions"].values()))
            if m["success"]:
                self.assertFalse(m["forced"])
            self.assertAlmostEqual(
                sum(p["removed_ml"] for p in a["pumps"]), m["removed_ml"], places=8
            )
            self.assertTrue(m["replay"]["verified"])
        for pair in summary["paired"].values():
            self.assertEqual(
                sum(
                    pair[k]
                    for k in (
                        "only_epoch2",
                        "only_control",
                        "both_success",
                        "both_failure",
                    )
                ),
                20,
            )

    @unittest.skipUnless(
        (OUT / "report.html").is_file() and shutil.which("microsoft-edge"),
        "requires report and Edge",
    )
    def test_offline_dom(self):
        check = """<script>
try{
const assert=(b,t)=>{if(!b)throw Error(t)};
assert(document.querySelectorAll('#overview tbody tr').length===5,'models');
assert(document.querySelectorAll('#matrix button').length===100,'pairs');
assert(document.querySelectorAll('#seed option').length===20,'seeds');
const select=(k,v)=>{const el=document.getElementById(k);el.value=v;el.onchange()};
select('model','visual');assert(document.querySelector('#outcome').textContent.includes('Visual Expert'),'model selector');
let testImage=document.querySelector('#frame img');assert(testImage,'rgb');
document.getElementById('prev').click();
select('filter','diff');select('kind','double');select('subset','successful');select('filter','all');select('kind','all');
document.querySelector('#matrix button').click();
assert(document.querySelectorAll('#timeline tbody tr').length>0,'timeline');
const last=document.querySelector('#timeline tbody tr:last-child');last.click();
assert(document.querySelector('#next').disabled,'last step');
assert(document.getElementById('feedback').textContent.length>2,'feedback');
document.body.textContent='CLOSED_LOOP_VERIFIED';
}catch(err){document.body.textContent='CHECK_FAILED '+err.message}
</script>"""
        with tempfile.TemporaryDirectory(dir=OUT) as name:
            p = Path(name)
            html = (OUT / "report.html").read_text()
            self.assertNotIn("https://", html.split('<script id="dataset"')[0])
            path = p / "test.html"
            path.write_text(
                html.replace("<head>", '<head><base href="../">').replace(
                    "</html>", check + "</html>"
                )
            )
            out = subprocess.run(
                [
                    "microsoft-edge",
                    "--headless",
                    "--no-first-run",
                    "--disable-background-networking",
                    "--disable-sync",
                    "--disable-gpu",
                    "--user-data-dir=" + str(p / "session"),
                    "--dump-dom",
                    path.as_uri(),
                ],
                capture_output=True,
                timeout=120,
            )
            self.assertIn(b"<body>CLOSED_LOOP_VERIFIED", out.stdout, out.stdout[-300:])
