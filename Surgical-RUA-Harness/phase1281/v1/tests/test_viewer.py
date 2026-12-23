"""Only CPU. Test local report with real episodes, including browser navigation."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from phase1281.v1 import metrics, viewer
from phase1281.v1.common import OUT, P, lines, load, sha

WORK = OUT / "agent4"


def panel():
    if (OUT / "summary.json").is_file():
        data = load(OUT / "summary.json")
        if data.get("branch") or data.get("fresh"):
            return data
    # While the queue is running, first exercise the real committed pilot(s).
    # Even with no candidate trajectory, archived D provides local RGB and raw calls.
    seeds = (12630007, 12630014, 12630019)
    complete = [
        n
        for n in seeds
        if all(
            (viewer.folder("branch", g, n) / "complete.json").is_file()
            for g in ("D1", "D2")
        )
    ]
    selected = complete or seeds
    groups = ("D", "D1", "D2") if complete else ("D",)
    rows = {g: [] for g in groups}
    for n in selected:
        k = metrics.trigger(list(lines(P / f"runs/D/{n}/interactions.jsonl")))["k"]
        for g in groups:
            rows[g].append(metrics.scene(viewer.folder("branch", g, n), g, n, k))
    pairs = {
        b + "-" + a: metrics.paired(rows[a], rows[b])
        for i, a in enumerate(groups)
        for b in groups[i + 1 :]
    }
    return dict(branch=sum(rows.values(), []), fresh=[], comparisons=dict(branch=pairs))


def script(p, prefix, suffix):
    text = p.read_text()
    if not (text.startswith(prefix) and text.endswith(suffix)):
        raise ValueError(p)
    return json.loads(text[len(prefix) : -len(suffix)])


TEST = r"""
window.addEventListener("load", async()=>{
const by=id=>document.getElementById(id);
const expect=(v,m)=>{if(!v)throw Error(m);};
const click=s=>{let n=document.querySelector(s);expect(n&&!n.disabled,s);n.click();};
const wait=async fn=>{
  for(let i=0;i<400;i++){
    if(fn())return;
    await new Promise(resolve=>setTimeout(resolve,25));
  }
  throw Error("timeout "+fn+" "+by("error").textContent);
};
const layout=()=>expect(document.documentElement.scrollWidth<=innerWidth+1,"overflow "+innerWidth);
try{
  expect(by("error").hidden,"app init "+by("error").textContent);
  expect(document.querySelectorAll("#overviewRows tr").length>0,"overview");
  layout();
  for(const st of ["fresh","branch"]){
    if(!grouped(st).length)continue;
    click('#stage button[data-stage="'+st+'"]');
    expect(document.querySelectorAll("#matrix button").length===seeds(st).length,"matrix");
    for(const k in (D.comparisons[st]||{})){
      by("pair").value=k; by("pair").dispatchEvent(new Event("change"));
      expect(document.querySelectorAll("#paired [data-filter]").length===4,"paired cells");
      expect(document.querySelectorAll("#paired svg circle").length===2,"intervals");
    }
    location.hash="#cases";
    await wait(()=>!by("cases").hidden);
    const [g]=pair.split("-");
    const rr=grouped(st,g);
    expect(document.querySelectorAll("#caseGrid button").length===rr.length,"all cases");
    for(const filter of ["strict","fail","wrong","gap","limit"]){
      by("result").value=filter;by("result").dispatchEvent(new Event("input"));
      const match=rr.filter(r=>({strict:r.strict,fail:!r.strict,wrong:r.wrong,gap:r.evidence_gap,limit:r.request_limit})[filter]);
      expect(document.querySelectorAll("#caseGrid button").length===match.length,"filter "+filter);
    }
    click("#reset");
    const r=rr.find(x=>D.index[x.key].frames>0)||rr[0];
    by("seedSearch").value=String(r.seed);by("seedSearch").dispatchEvent(new Event("input"));
    expect(document.querySelectorAll("#caseGrid button").length===1,"seed");
    layout();
    click("#caseGrid button");
    await wait(()=>!by("trace").hidden&&!by("play").hidden&&traces.some(t=>t.key===r.key));
    const key=r.key,idx=traces.findIndex(t=>t.key===key),t=traces[idx];
    const dif=divergence();
    if(dif)expect(round===dif,"first action difference");
    const matched=D.diagnoses[st+"_"+r.seed]?.pairs?.[by("matchup").value];
    if(matched)expect(matched.first_round===dif,"report divergence differs from logs");
    expect(document.querySelectorAll("#side .card").length===traces.length,"aligned cards");
    const chart=document.querySelector("#curve svg"),area=chart.getBoundingClientRect();
    chart.dispatchEvent(new MouseEvent("click",{clientX:area.left+area.width/2}));
    if(Number(by("seek").max)>3)expect(round>1&&round<Number(by("seek").max),"round from chart");
    const pic=t.turns.find(d=>d.inputs.length);
    if(pic){
      by("round").value=pic.round;by("round").dispatchEvent(new Event("change"));
      await wait(()=>document.querySelectorAll("#side .card")[idx].querySelector("img")?.naturalWidth>1);
    }
    const note=t.turns.find(d=>(d.context_audit?.notes||[]).length>2);
    if(note){
      showRound(note.round);
      expect(document.querySelectorAll("#side .card")[idx].querySelector(".extra").textContent===note.context_audit.notes[2],"note");
    }
    layout();
    click('#jump [data-go="1"]');
    expect(round===1,"jump");
    click("#forward");
    if(r.rounds>1)expect(round===2,"step");
    showRound(r.rounds);
    const card=document.querySelectorAll("#side .card")[idx];
    expect(card.querySelector(".raw").textContent===t.turns.at(-1).output.raw_text,"raw output");
    layout();
    location.hash="#overview";
    await wait(()=>!by("overview").hidden);
  }
  location.hash="#evidence";
  await wait(()=>!by("evidence").hidden);
  expect(document.querySelectorAll("#archive [data-open]").length===rows.length,"index");
  layout();
  click("#archive [data-open]");
  await wait(()=>!by("trace").hidden&&!by("play").hidden&&traces.some(t=>t.key===rows[0].key));
  expect(by("error").hidden,"report error");
  document.body.innerHTML="LOCAL_OK_1281";
}catch(e){document.body.textContent="LOCAL_FAIL_1281 "+e.message+" "+e.stack;}
});
"""


class TestViewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(exist_ok=True)
        cls.summary = panel()
        cls.web = WORK / "viewer"
        with patch.object(viewer, "WEB", cls.web):
            cls.receipt = viewer.build(cls.summary)

    def test_all_links_and_decision_evidence(self):
        data = script(self.web / "data.js", "window.RESULTS=", ";\n")
        self.assertEqual(len(data["rows"]), self.receipt["cases"])
        for rel in data["sources"].values():
            self.assertTrue((self.web / rel).is_file())
        pictures = 0
        for row in data["rows"]:
            key = row["key"]
            ix = data["index"][key]
            root = self.web / ix["path"]
            self.assertEqual(
                root.resolve(),
                viewer.folder(row["stage"], row["group"], row["seed"]).resolve(),
            )
            for rel in ix["files"]:
                self.assertTrue((root / rel).is_file())
            self.assertEqual(sha(self.web / ix["script"]), ix["hash"])
            case = script(self.web / ix["script"], "window.showCase(", ");\n")
            self.assertEqual(case["key"], key)
            self.assertEqual(len(case["turns"]), row["rounds"])
            for x, d in zip(
                case["turns"], lines(root / "decisions.jsonl"), strict=True
            ):
                self.assertEqual(x["command"], d["command"])
                self.assertEqual(x["output"]["raw_text"], d["output"]["raw_text"])
                self.assertEqual(x["feedback"], d["feedback"])
                self.assertEqual([case["messages"][j] for j in x["msg"]], d["messages"])
                self.assertEqual(x["context_audit"], d["context_audit"])
            files = load(root / "complete.json")["files"]
            for rel in case["frames"]:
                pictures += 1
                self.assertEqual(sha(root / rel), files[rel])
        self.assertEqual(pictures, self.receipt["frames"])

    def test_incremental_and_script_encoding(self):
        with patch.object(viewer, "WEB", self.web):
            self.assertEqual(viewer.build(self.summary)["rebuilt"], 0)
        payload = "</script><img onerror='1'>\u2028"
        self.assertNotIn("<", viewer.encode(payload))
        self.assertEqual(json.loads(viewer.encode(payload)), payload)

    def test_local_browser(self):
        edge = shutil.which("microsoft-edge")
        self.assertIsNotNone(edge)
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            root = Path(d)
            test = root / "checks.js"
            test.write_text(TEST)
            page = root / "test.html"
            html = (self.web / "index.html").read_text()
            page.write_text(
                html.replace(
                    "<title>", '<base href="' + self.web.as_uri() + '/"><title>'
                ).replace(
                    "</head>",
                    '<script defer src="' + test.as_uri() + '"></script></head>',
                )
            )
            for size in ("1440,960", "390,850"):
                with self.subTest(size=size):
                    x = subprocess.run(
                        [
                            edge,
                            "--headless",
                            "--no-first-run",
                            "--disable-sync",
                            "--disable-background-networking",
                            "--disable-extensions",
                            "--disable-component-update",
                            "--disable-gpu",
                            "--host-resolver-rules=MAP * ~NOTFOUND",
                            "--user-data-dir=" + str(root / size),
                            "--virtual-time-budget=30000",
                            "--window-size=" + size,
                            "--dump-dom",
                            page.as_uri(),
                        ],
                        cwd=d,
                        env={
                            **os.environ,
                            "CUDA_VISIBLE_DEVICES": "",
                            "HOME": d,
                            "XDG_CACHE_HOME": d + "/cache",
                            "XDG_CONFIG_HOME": d + "/config",
                        },
                        timeout=55,
                        capture_output=True,
                        check=True,
                    )
                    self.assertIn(b"<body>LOCAL_OK_1281", x.stdout, x.stdout[-550:])
