"""Self-contained, local-only inspector for five actual training windows."""

import base64
import json
from html import escape

from trajectory_collection.trajectory_schema import load

from .safety import DATA, OUT

TYPES = {
    "normal": "正常操作",
    "spatial": "三维空间推理",
    "recovery": "失败恢复",
    "review": "视觉复查",
    "termination": "终止判断",
}
NAMES = dict(
    single="单区域",
    double="双区域",
    triple="三区域",
    contrast="大小差异明显",
    edge="边缘积血",
    residual="少量残余",
)


def code(value):
    return "<pre>" + escape(json.dumps(value, ensure_ascii=False, indent=2)) + "</pre>"


def show():
    examples = load(OUT / "examples.json")
    validation = load(OUT / "validation.json")
    parts = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>五类训练样本 · Surgical RUA</title><style>
*{box-sizing:border-box}body{margin:0;font:15px/1.62 system-ui,sans-serif;color:#142b3a;background:#f1f5f6}
header{background:#102c3e;color:#fff;padding:35px 6vw 26px}header p{color:#b7cdd7}h1{margin:6px 0;font-size:clamp(24px,4vw,36px)}p{margin:.45em 0}
small{font-size:12px;font-weight:700;letter-spacing:.12em;color:#55d5bd}nav{display:flex;gap:8px;flex-wrap:wrap;position:sticky;top:0;background:#f1f5f6;z-index:2;padding:16px 6vw}
button{padding:10px 16px;border:1px solid #cfdddf;background:white;border-radius:8px;cursor:pointer;color:#244457;font-size:15px}button[aria-pressed=true]{background:#106759;color:white;border-color:#106759}
main{margin:0 6vw 80px;max-width:1400px}.grid{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:22px}
article,aside,details{min-width:0}h2{margin:0}h3{font-size:15px;margin:0 0 10px}.meta{color:#516b7b;margin-bottom:20px;font-variant-numeric:tabular-nums}
.card{padding:16px 20px;border-radius:12px;background:white;border:1px solid #d9e3e6;margin-bottom:12px}
.call{border-left:4px solid #477087}.target{border-color:#0a7765;background:#e2f7ef;border-left:5px solid #0a7765}.target h3{color:#086956}.bad{border-left-color:#c4693d}
pre{font-size:13px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.48;background:#f1f6f8;border-radius:6px;padding:12px;margin:8px 0}
.photos{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,185px),1fr));gap:12px}
figure img{cursor:zoom-in}dialog{padding:12px;border:0;border-radius:12px;color:#31556a;max-width:94vw;width:800px;text-align:center;cursor:zoom-out}dialog::backdrop{background:#061521c9}
dialog img{object-fit:contain;max-height:80vh}summary{cursor:pointer;color:#31556a}figure{margin:0 0 16px}img{width:100%;display:block;border-radius:10px}figcaption{font-size:14px;color:#466273;margin-top:5px}
aside>div{position:sticky;top:86px}aside pre{background:#ffffffc9}strong{font-family:monospace;font-size:15px}section[hidden]{display:none}
@media(max-width:850px){.grid{display:flex;flex-direction:column-reverse}aside>div,nav{position:static}.card{padding:12px}}
</style><body><header><small>SURGICAL RUA　 /　 PHASE 12-R</small><h1>从相机观测到下一次决策</h1>
<p>仅供检查 MuJoCo 训练数据。左侧是模型可见的历史，绿色区域是唯一计算损失的回答。来源标识仅供审查。</p>"""
    ]
    parts.append(
        f"<p>100 条完整轨迹　·　{validation['decisions']:,} 个去重窗口　·　{validation['unique_rgb']} 张独立 RGB</p></header><nav>"
    )
    for i, k in enumerate(TYPES):
        parts.append(
            f'<button aria-pressed="{str(i == 0).lower()}" data-key="{k}">{i + 1}　{TYPES[k]}</button>'
        )
    parts.append("</nav><main>")
    for k, name in TYPES.items():
        e = examples[k]
        msgs = e["messages"]
        span = e["layout"]
        target = msgs[-1]
        answer = (
            target["tool_calls"][0]["function"]
            if target.get("tool_calls")
            else json.loads(target["content"])
        )
        parts.append(
            f'<section data-panel="{k}" {"" if k == "normal" else "hidden"}><h2>{name}</h2><div class="meta">训练集　·　{e["episode"]}　·　步骤 {e["step"]}　·　{e["origin"]}　·　{span["tokens"]:,} tokens　·　监督 {span["label_end"] - span["label_start"]} tokens</div><div class="grid"><article>'
        )
        parts.append(
            '<details class="card"><summary>系统提示词与 14 个工具定义</summary>'
            + escape(msgs[0]["content"])
            + code(load(DATA / "tools.json"))
            + "</details>"
        )
        figs = []
        step = 0
        for i, m in enumerate(msgs[:-1]):
            if m["role"] == "user":
                parts.append('<div class="card">' + escape(m["content"]) + "</div>")
            elif m["role"] == "assistant":
                step += 1
                call = m["tool_calls"][0]["function"]
                reply = msgs[i + 1]["content"]
                feedback = json.loads(reply[0]["text"] if isinstance(reply, list) else reply)
                if isinstance(reply, list):
                    data = base64.b64encode((DATA / reply[1]["image"]).read_bytes()).decode("ascii")
                    figs.append(
                        f'<figure><img src="data:image/png;base64,{data}" alt="第 {feedback["frame_id"]} 帧"><figcaption>观测帧 {feedback["frame_id"]}　·　仿真 {feedback["timestamp"]:.3f} s</figcaption></figure>'
                    )
                state = feedback.get("error") or feedback.get("warning") or "成功"
                parts.append(
                    f'<div class="card call {"bad" if state != "成功" else ""}"><strong>{step:02d}　{call["name"]}</strong>'
                    + code(call["arguments"])
                    + f"<details {'open' if state != '成功' else ''}><summary>工具反馈 · {escape(state)}</summary>"
                    + code(feedback)
                    + "</details></div>"
                )
        parts.append(
            '</article><aside><div><div class="card target"><h3>当前监督目标</h3>'
            + code(answer)
            + '</div><div class="photos">'
            + "".join(figs)
            + "</div></div></aside></div></section>"
        )
    parts.append("""</main><dialog><img alt="放大观测"><p>点击图像或按 Esc 关闭</p></dialog><script>
const tabs=[...document.querySelectorAll("nav button")];
function select(k){if(!tabs.some(b=>b.dataset.key===k))k="normal";for(const b of tabs)b.setAttribute("aria-pressed",b.dataset.key===k);for(const s of document.querySelectorAll("section"))s.hidden=s.dataset.panel!==k}
for(const b of tabs)b.onclick=()=>{select(b.dataset.key);history.replaceState(null,"","#"+b.dataset.key);window.scrollTo(0,0)};
select(location.hash.slice(1));
window.addEventListener("hashchange",()=>select(location.hash.slice(1)));
const dialog=document.querySelector("dialog");
for(const photo of document.querySelectorAll("figure img")){
  function zoom(){const im=dialog.querySelector("img");im.src=photo.src;im.alt=photo.alt;dialog.showModal()}
  photo.tabIndex=0;photo.onclick=zoom;photo.onkeydown=e=>{if(e.key==="Enter")zoom()};
}
dialog.onclick=()=>dialog.close();
</script></body></html>""")
    (OUT / "examples.html").write_text("".join(parts), encoding="utf8")
