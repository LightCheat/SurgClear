"""Offline report: validate all references and exercise a browser with no GPU."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from phase128.v1 import viewer
from phase128.v1.common import OUT, lines, load, sha
from phase128.v1.metrics import summarize

WORK = OUT / "viewer_test"


def script_data(path, prefix, ending):
    js = path.read_text(encoding="utf-8").strip()
    if not js.startswith(prefix) or not js.endswith(ending):
        raise ValueError(path)
    return json.loads(js[len(prefix) : -len(ending)])


CHECK = r"""
window.addEventListener("load",async()=>{
  const expect=(ok,reason)=>{if(!ok) throw new Error(reason)};
  const wait=async test=>{
    for(let i=0;i<500;i++){
      if(test())return;
      await new Promise(resolve=>setTimeout(resolve,20));
    }
    throw new Error("timed out "+String(test));
  };
  const click=s=>{const el=document.querySelector(s);expect(el&&!el.disabled,s);el.click()};
  const width=()=>expect(document.documentElement.scrollWidth <= innerWidth+1, "layout overflow "+innerWidth);
  try{
    expect($("error").hidden,"render");
    expect(document.querySelectorAll("#groups tr").length===5,"5 groups");
    expect(document.querySelectorAll("#goals div").length===6,"6 goals");
    expect(document.querySelectorAll("#matrix button").length===150,"30 x 5 matrix");
    expect(document.querySelectorAll("#matrix button:enabled").length===rows.length,"commits");
    expect($("total").textContent===rows.length+" / 150","progress");
    if(rows.length===150&&!sum(subset("E"),"opened")){
      expect(!$("findings").hidden&&$("interpret").textContent.includes("均未开泵"),"interpretation");
      const picks=[...$("examples").querySelectorAll("[data-pick]")];
      expect(picks.length===6&&picks.every(el=>byID[el.dataset.pick]),"example links");
      picks[0].click();
      await wait(()=>trace?.key===picks[0].dataset.pick&&!$("trace").hidden);
      expect(!trace.frames.length&&trace.turns.length===6,"early exit case");
      location.hash="#overview";
      await wait(()=>!$("overview").hidden);
    }
    $("aggregate").value="median"; $("aggregate").dispatchEvent(new Event("change"));
    expect($("cost").textContent.includes("模型")||$("cost").textContent.includes("主动请求"),"cost");
    $("landmark").value="post_gain"; $("landmark").dispatchEvent(new Event("change"));
    expect($("suffix").textContent.includes("复查"),"suffix");
    width();
    location.hash="#paired";
    await wait(()=>!$("paired").hidden);
    for(const g of "EBCD"){
      $("compare").value=g; $("compare").dispatchEvent(new Event("change"));
      const p=D.summary.paired?.[g+"_A"];
      if(!p){
        expect($("outcomes").textContent.includes("尚无"),"missing pair");
        continue;
      }
      expect(document.querySelectorAll("#contrasts [data-pick]").length===p.n,"pairs");
      const compared=rows.filter(r=>r.group===g&&byID["A_"+r.seed]);
      for(const code of ["both","neither","gained","lost"]){
        click('#outcomes [data-pair="'+code+'"]');
        const selected=compared.filter(r=>{
          const base=byID["A_"+r.seed];
          return (base.strict?(r.strict?"both":"lost"):(r.strict?"gained":"neither"))===code;
        });
        expect(selected.length===p[code],"pair totals");
        expect(document.querySelectorAll("#contrasts [data-pick]").length===selected.length,code);
        for(const r of selected)expect(document.querySelector('#contrasts [data-pick="'+g+'_'+r.seed+'"]'),"pair seed");
      }
      expect($("outcomes").textContent.includes(num(p.mcnemar_p,4)),"exact p");
    }
    width();
    location.hash="#trace";
    await wait(()=>!$("trace").hidden && trace);
    click('#matrix [data-pick="A_12630000"]');
    await wait(()=>trace?.key==="A_12630000");
    expect($("raw").textContent===trace.turns[0].output.raw_text,"exact raw");
    expect($("content").textContent.includes("feedback"),"atomic reply");
    await wait(()=>document.querySelector("#frame img")?.naturalWidth>32);
    click("#forward");expect(turn===2,"next");
    click("#back");expect(turn===1,"back");
    click('[data-jump="post90"]');expect(turn===byID[trace.key].post90_round,"milestone");
    click('[data-jump="fail"]');expect(failure(trace.turns[turn-1]),"failure");
    click('[data-jump="end"]');expect(turn===trace.turns.length,"end");
    click('[data-tab="score"]');expect($("content").textContent.includes("same_guard"),"replay");
    click("#thumbnails button");expect(turn===trace.frames[0].round,"image navigation");
    click("#nextSeed");await wait(()=>trace?.key==="A_12630001");
    click("#prevSeed");await wait(()=>trace?.key==="A_12630000");
    for(const g of "BCDE"){
      const r=byID[g+"_12630000"]||rows.find(x=>x.group===g);
      if(!r)continue;
      const key=g+"_"+r.seed;
      click('#matrix [data-pick="'+key+'"]');
      await wait(()=>trace?.key===key);
      click('[data-jump="end"]');
      click('[data-tab="memory"]');
      if(g!=="C"){
        expect($("content").textContent.includes("本轮提供的补充信息"),"public notes");
        const notes=trace.turns.at(-1).context.notes.filter(Boolean);
        expect(notes.length===(g==="E"?2:1),"enabled notes");
        for(const note of notes)expect($("content").textContent.includes(note),"precise public note");
      }
      if(!trace.frames.length)expect(!$("frame").querySelector("img"),"previous scene leaked RGB");
      if(r.composite_calls){
        click('[data-tab="feedback"]');
        for(const step of trace.turns.filter(t=>t.composite)){
          click('[data-jump="combo"]');
          expect(turn===step.round&&$("raw").textContent===step.output.raw_text,"composite command");
          expect($("content").textContent.includes("组合计划"),"expansion");
          const blocks=[...document.querySelectorAll("#content details pre")];
          expect(blocks.length===1+step.atoms.length,"all composite children");
          expect(blocks[0].textContent===JSON.stringify(step.composite,null,2),"frozen plan");
          for(const [i,a] of step.atoms.entries()){
            expect(blocks[i+1].textContent===JSON.stringify({command:a.command,feedback:a.feedback,stop:a.stop},null,2),"raw child");
          }
          if(step.atoms.some(a=>a.image)){
            const image=step.atoms.find(a=>a.image).image;
            await wait(()=>document.querySelector("#frame img")?.naturalWidth>32);
            expect(document.querySelector("#frame img").src.endsWith("/"+key.slice(2)+"/"+image),"image link");
          }
        }
      }
    }
    width();
    location.hash="#sources";
    await wait(()=>!$("sources").hidden);
    expect(document.querySelectorAll("#files a").length>0,"source files");
    width();
    expect(![...document.querySelectorAll("a,img,script,link")].some(el=>/^(?:https?:)?\/\//i.test(el.src||el.href)),"remote");
    expect($("error").hidden,"runtime error");
    document.body.textContent="PHASE128_LOCAL_OK";
  }catch(e){document.body.textContent="FAIL "+e.stack}
});
"""


class Viewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(exist_ok=True)
        cls.web = viewer.WEB
        cls.data = script_data(cls.web / "data.js", "window.ruaData=", ";")

    def test_relative_sources_and_images(self):
        data = self.data
        self.assertEqual(
            set(data["index"]), {f"{r['group']}_{r['seed']}" for r in data["rows"]}
        )
        self.assertEqual(len(data["rows"]), len(data["index"]))
        for name in data["files"]:
            self.assertTrue((OUT / name).is_file())
        for row in data["rows"]:
            key = f"{row['group']}_{row['seed']}"
            info = data["index"][key]
            self.assertFalse(Path(info["dir"]).is_absolute())
            folder = (self.web / info["dir"]).resolve()
            self.assertEqual(info["complete"], sha(folder / "complete.json"))
            for name in info["files"]:
                self.assertTrue((folder / name).is_file())
            trace = script_data(self.web / info["script"], "window.ruaTrace(", ");")
            self.assertEqual(trace["key"], key)
            self.assertEqual(len(trace["turns"]), row["rounds"])
            self.assertTrue(
                trace["replay"]["verified"] and trace["replay"]["same_guard"]
            )
            self.assertEqual(
                sum(t["output"]["generated_tokens"] for t in trace["turns"]),
                row["output_tokens"],
            )
            atoms = [a for t in trace["turns"] for a in t["atoms"]]
            self.assertEqual(sum(a["charged"] for a in atoms), row["requests"])
            self.assertEqual(sum(a["executed"] for a in atoms), row["executed"])
            for frame in trace["frames"]:
                image = folder / frame["image"]
                self.assertTrue(
                    image.resolve().is_relative_to(folder / "rgb") and image.is_file()
                )

    def test_first_complete_panel_original_decisions(self):
        keys = [f"{group}_12630000" for group in "ABCDE"]
        if not set(keys).issubset(self.data["index"]):
            self.skipTest("first five-arm panel is not yet complete")
        for key in keys:
            info = self.data["index"][key]
            folder = (self.web / info["dir"]).resolve()
            trace = script_data(self.web / info["script"], "window.ruaTrace(", ");")
            raw = folder / "decisions.jsonl"
            interactions = folder / "interactions.jsonl"
            if not raw.exists():
                raw = interactions
            originals = iter(lines(interactions))
            for display, model in zip(trace["turns"], lines(raw), strict=True):
                self.assertEqual(display["round"], model["round"])
                self.assertEqual(
                    display["output"]["raw_text"], model["output"]["raw_text"]
                )
                self.assertEqual(display["context"], model["context_audit"])
                self.assertEqual(display["composite"], model.get("composite"))
                for child in display["atoms"]:
                    original = next(originals)
                    self.assertEqual(original["round"], model["round"])
                    for field in viewer.ATOM_FIELDS:
                        if field in original:
                            self.assertEqual(child[field], original[field])
                combo = display["composite"]
                if (
                    combo
                    and combo["feedback"]["ok"]
                    and display["command"]["name"] == "observe_and_detect"
                ):
                    obs, det = display["atoms"]
                    self.assertTrue(obs["image"])
                    self.assertEqual(
                        obs["frame_after"], det["command"]["arguments"]["frame_id"]
                    )
                    self.assertEqual(obs["frame_after"], det["feedback"]["frame_id"])
            self.assertIsNone(next(originals, None))

    def test_incremental_and_text_safety(self):
        data = load(OUT / "baseline.json")["rows"][:1]
        self.assertTrue(data)
        with (
            tempfile.TemporaryDirectory(dir=WORK) as d,
            patch.object(viewer, "WEB", Path(d)),
        ):
            summary = summarize(data)
            self.assertEqual(viewer.build(data, summary, {})["rebuilt"], 1)
            self.assertEqual(viewer.build(data, summary, {})["rebuilt"], 0)
            case = next((Path(d) / "cases").glob("*.js"))
            case.write_text("truncated")
            self.assertEqual(viewer.build(data, summary, {})["rebuilt"], 1)
        text = "</script><script>alert(1)</script>"
        self.assertNotIn("<", viewer.encode(text))
        self.assertEqual(json.loads(viewer.encode(text)), text)

    def test_local_browser(self):
        edge = shutil.which("microsoft-edge")
        self.assertIsNotNone(edge, "local browser required")
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            work = Path(d)
            check = work / "check.js"
            check.write_text(CHECK, encoding="utf-8")
            # Keep all references rooted at the actual report. The test
            # script lives entirely in the disposable profile's directory.
            src = (self.web / "index.html").read_text(encoding="utf-8")
            src = src.replace("<title>", f'<base href="{self.web.as_uri()}/"><title>')
            src = src.replace(
                "</head>", f'<script defer src="{check.as_uri()}"></script></head>'
            )
            page = work / "test.html"
            page.write_text(src, encoding="utf-8")
            for size in ("1440,960", "390,850"):
                with self.subTest(size=size):
                    result = subprocess.run(
                        [
                            edge,
                            "--headless",
                            "--no-first-run",
                            "--disable-background-networking",
                            "--disable-component-update",
                            "--disable-sync",
                            "--disable-extensions",
                            "--disable-gpu",
                            "--host-resolver-rules=MAP * ~NOTFOUND",
                            "--window-size=" + size,
                            "--user-data-dir=" + str(work / ("profile_" + size)),
                            "--virtual-time-budget=30000",
                            "--dump-dom",
                            page.as_uri(),
                        ],
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES="",
                            HOME=d,
                            XDG_CACHE_HOME=d + "/cache",
                            XDG_CONFIG_HOME=d + "/config",
                        ),
                        cwd=work,
                        capture_output=True,
                        timeout=60,
                        check=True,
                    )
                    self.assertIn(
                        b"<body>PHASE128_LOCAL_OK", result.stdout, result.stdout[-600:]
                    )
