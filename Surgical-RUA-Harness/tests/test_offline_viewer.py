"""Local DOM integration test against the rendered artifact. Uses an isolated profile."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs/offline/v0_02"
EDGE = shutil.which("microsoft-edge")
CHECKS = """<script>
function ensureUI(flag,where){if(!flag)throw new Error(where)}
try{
 ensureUI(document.querySelectorAll('#overview tr').length===5,'overview')
 ensureUI(document.querySelectorAll('#matrix tr').length===16,'matrix')
 const sel=document.getElementById('confmode')
 sel.value='end';sel.onchange()
 ensureUI(document.querySelectorAll('#matrix tr').length===4,'terminal')
 sel.value='named';sel.onchange()
 const press=id=>document.getElementById(id).click()
 const choose=(id,v)=>{const el=document.getElementById(id);el.value=v;el.onchange()}
 const txt=id=>document.getElementById(id).textContent
 document.querySelector('#matrix .pick').click()
 ensureUI(!document.getElementById('case').hidden,'cell')
 press('first');ensureUI(txt('caseid').includes('c700b3d9'),'first')
 press('second');ensureUI(txt('caseid').includes('c5753f74'),'second')
 press('tail');ensureUI(txt('cols').includes('2079.822')&&txt('cols').includes('超出'),'tail')
 press('donor');ensureUI(document.querySelectorAll('#controls article').length===12,'controls')
 ensureUI(document.querySelectorAll('#pics2 img').length>0,'donor image')
 press('perturb');ensureUI(txt('count')==='1 / 200','vision')
 press('reset');choose('model','epoch_1');choose('distance','20')
 ensureUI(txt('count')==='1 / 21','distance')
 press('next');ensureUI(txt('count')==='2 / 21','next')
 press('reset');choose('kind','spatial');choose('tool','move_relative')
 ensureUI(txt('count')==='1 / 70','kind and tool')
 choose('model','epoch_2');choose('filter','pass')
 ensureUI(txt('count')==='1 / 70','correctness')
 press('reset');ensureUI(txt('count')==='1 / 2242','reset')
 const buttons=document.querySelectorAll('#chart button')
 const charts=new Set()
 for (const el of buttons){el.click();charts.add(document.getElementById('plot').src)}
 ensureUI(charts.size===7,'charts')
 document.body.textContent='OFFLINE_UI_VERIFIED'
}catch(e){document.body.textContent='UI_ERROR '+e.message}
</script>"""


class Viewer(unittest.TestCase):
    @unittest.skipUnless(EDGE, "local Edge is not installed")
    def test_interactive_report(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            d = Path(folder)
            html = (ROOT / "report.html").read_text()
            file = d / "check.html"
            file.write_text(html.replace("</html>", CHECKS + "</html>"))
            proc = subprocess.run(
                [
                    EDGE,
                    "--headless",
                    "--no-first-run",
                    "--disable-background-networking",
                    "--disable-sync",
                    "--disable-gpu",
                    "--user-data-dir=" + str(d / "profile"),
                    "--dump-dom",
                    file.as_uri(),
                ],
                cwd=d,
                text=True,
                capture_output=True,
                timeout=45,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
            self.assertIn("<body>OFFLINE_UI_VERIFIED", proc.stdout[-1400:], proc.stdout[-240:])


if __name__ == "__main__":
    unittest.main()
