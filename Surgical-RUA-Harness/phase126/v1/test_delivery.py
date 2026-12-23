"""Standalone, offline local report and manifest checks for Phase 12.6."""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import unittest
from .report import RESULT, WEB
from .common import OUT, load, sha
from .train import NAMES
from .evaluate import dev_path

CHECK = r"""
<script>
window.addEventListener('load',async()=>{
 function ok(x,msg){if(!x)throw Error(msg)}
 const until=async f=>{for(let i=0;i<200;i++){if(f())return;await new Promise(r=>setTimeout(r,30))}throw Error('timeout: '+String(f))};
 try{
 ok(document.querySelectorAll('#cards .box').length===3,'cards');
 ok(document.querySelectorAll('#heat button').length===90,'scene grid');
 ok(D.index.length===597,'rollouts');
 ok(D.tools.length===14 && D.videos.length===9,'tools and video');
 await until(()=>log?.name===active.name);
 document.querySelector('[data-case="new_R1_12630003"]').click();
 await until(()=>log.name==='new_R1_12630003');
 $('pivot').click();
 ok($('feedback').textContent.includes('error'),'rejection');
 ok($('input').textContent.includes('"role": "system"'),'prompt');
 await until(()=>document.querySelector('#frame img')?.naturalWidth>10);
 let k=index;$('forward').click();ok(index===k+1,'forward');
 $('last').click();ok(log.steps.length===index,'end');
 document.querySelector('[data-panel="branches"]').click();
 await until(()=>log.name===active.name&&active.m.split==='branches');
 ok(document.querySelectorAll('#heat button').length===72,'fork grid');
 let teacher=document.querySelector('#siblings [data-case^="teacher_validation"]');
 ok(teacher,'teacher sibling');teacher.click();
 await until(()=>active.m.model==='teacher'&&active.name===log.name);
 ok(index===active.m.pivot,'prefix anchor');
 $('forward').click();ok(log.steps[index-1].raw.origin==='teacher','teacher suffix');
 $('source').value='special';offline();$('number').value=991;check();
 await until(()=>$('decision').textContent.includes('R1'));
 ok($('decision').textContent.includes('B0'),'offline prediction');
 document.querySelector('[data-panel="old"]').click();
 await until(()=>log.name===active.name&&active.m.split==='old');
 ok(document.querySelectorAll('#heat button').length===60,'old grid');
 document.body.textContent='PHASE126_OK'
 }catch(e){document.body.textContent='FAIL '+e.stack}
});
</script>"""


class Delivery(unittest.TestCase):
    def test_verified_movies(self):
        for r in load(RESULT / "video_cases.json"):
            for g in NAMES:
                x = OUT / "video" / f"{g}_{r['split']}_{r['seed']}.mp4"
                info = load(x.with_suffix(".json"))
                self.assertEqual(info["video"], sha(x))
                self.assertEqual(
                    info["source"],
                    sha(dev_path(g, r["split"], r["seed"]) / "complete.json"),
                )
                self.assertTrue(info["replay"]["verified"])
                result = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=width,height,nb_frames",
                        "-of",
                        "csv=p=0",
                        str(x),
                    ]
                )
                w, h, n = map(int, result.split(b","))
                self.assertGreater(w, h)
                self.assertGreater(n, 1)

    def test_independent_outcomes(self):
        p = load(RESULT / "summary.json")
        for split, n in [("branches", 24), ("old", 20), ("new", 30)]:
            seen = load(RESULT / split / "scenes.json")
            for key, r in p["panels"][split]["paired"].items():
                a, b = key.split("_")
                f = {
                    g: {x["seed"] for x in seen if x["strict"] and x["model"] == g}
                    for g in (a, b)
                }
                self.assertEqual(r["gained"], len(f[b] - f[a]))
                self.assertEqual(r["lost"], len(f[a] - f[b]))
                self.assertEqual(r["both"] + r["neither"] + r["gained"] + r["lost"], n)
            self.assertFalse(
                any(
                    t["strict"] and (t["forced"] or t["unable"] or not t["review"])
                    for t in seen
                )
            )
        self.assertFalse(
            any(load(RESULT / "new_pixel_audit.json")["collisions"].values())
        )

    def test_browser(self):
        with TemporaryDirectory(dir=OUT) as d:
            page = Path(d) / "page.html"
            text = (
                (WEB / "index.html")
                .read_text()
                .replace("<head>", '<head><base href="../viewer/">')
            )
            page.write_text(text.replace("</html>", CHECK + "</html>"))
            r = subprocess.run(
                [
                    "microsoft-edge",
                    "--headless",
                    "--disable-background-networking",
                    "--no-first-run",
                    "--disable-sync",
                    "--disable-gpu",
                    "--user-data-dir=" + d + "/profile",
                    "--virtual-time-budget=20000",
                    "--dump-dom",
                    page.as_uri(),
                ],
                capture_output=True,
                timeout=90,
            )
            self.assertIn(b"<body>PHASE126_OK", r.stdout, r.stdout[-600:])


if __name__ == "__main__":
    unittest.main()
