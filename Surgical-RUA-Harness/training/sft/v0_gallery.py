"""Offline comparison viewer with embedded local camera inputs."""

import base64
import json
import math
from html import escape

from .v0_data import DATA, digest


def judgment(x):
    msg = x["assessment"]
    if not x["valid"]:
        return msg
    gold = x["gold"]
    output = x["parsed"]
    if not x["tool_correct"]:
        return f"期望 {gold.get('name', 'finish')}，生成 {output.get('name', 'finish')}"
    if "finish" in gold:
        return msg + "，按结束状态比较，未给解释文本打分"
    a, b = gold["arguments"], output["arguments"]
    notes = []
    for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b:
            notes.append(("多出 " if key in b else "缺少 ") + key)
        elif a[key] != b[key]:
            if key in ("position_m", "delta_m"):
                notes.append(f"{key} 偏差 {1000 * math.dist(a[key], b[key]):.3f} mm")
            elif key == "quaternion_wxyz":
                notes.append("姿态四元数有差异")
            else:
                notes.append(f"{key} 期望 {a[key]}，实际 {b[key]}")
    return "。".join([msg, *notes])


def quoted(value):
    return escape(json.dumps(value, indent=2, ensure_ascii=False))


def screenshot(ref):
    path = DATA / ref
    if path.parent != DATA / "images" or digest(path) != path.stem:
        raise ValueError("image integrity")
    raw = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img loading="lazy" src="data:image/png;base64,{raw}" alt="仿真相机帧">'


def card(name, x):
    verdict = "match" if x["arguments_close"] else "miss"

    def yn(flag):
        return "是" if flag else "否"

    return f"""<section class="{verdict}"><h3>{name}</h3>
    <pre>{escape(x["text"])}</pre>
    <small>格式合法 {yn(x["valid"])}　工具选择 {yn(x["tool_correct"])}　参数符合 {yn(x["arguments_close"])}</small>
    <p>{escape(judgment(x))}</p></section>"""


def gallery(dest, comparison, titles):
    cases = comparison["cases"]
    links = "".join(f'<a href="#{k}">{title}</a>' for k, title in titles.items())
    body = [
        """<!DOCTYPE html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
    <title>Surgical RUA · V0 生成对照</title><style>
    *{box-sizing:border-box}body{font:16px/1.65 system-ui,sans-serif;color:#16313c;background:#f2f6f7;margin:0}
    main,nav{width:min(1170px,95%);margin:auto}nav{display:flex;gap:20px;padding:12px;overflow:auto}
    header{position:sticky;top:0;background:#133642;color:white}a{color:inherit;white-space:nowrap}
    h1,h2,h3{line-height:1.35}h2{margin-top:2em;scroll-margin-top:82px}
    article{background:white;border:1px solid #dfe5e9;border-radius:13px;margin:18px 0;padding:20px}
    small,summary{color:#41616e}summary{cursor:pointer}img{width:min(440px,48%);margin-right:1%;border-radius:8px}
    section{border-top:4px solid #56758d;background:#f1f5f8;padding:0 14px;min-width:0}
    section.match{border-color:#0a846b}section.miss{border-color:#ce7537}
    .grid{display:grid;gap:14px;grid-template-columns:repeat(3,minmax(0,1fr));margin-top:16px}
    pre{font:14px/1.5 monospace;white-space:pre-wrap;overflow-wrap:anywhere}details pre{max-height:410px;overflow:auto}
    @media(max-width:800px){.grid{grid-template-columns:1fr}img{width:100%}}
    </style>""",
        f"<header><nav>V0 · 25 例 {links}</nav></header><main>",
        "<h1>固定验证样本的工具决策对照</h1>",
        "<p>原始 Qwen3-VL-8B-Instruct 与 Best 共用同一 NF4 基座、模板、14 个工具定义和贪心解码。输入只含本次决策之前的信息。每组图按输入顺序展示，完整历史可展开查看。</p>",
        "<p>绿色表示与专家动作一致或在容差内，橙色表示有差异。位置容差 1 mm，四元数考虑相反符号后的欧氏距离容差 0.01，时长容差 0.02 秒，速度和强度容差 0.001，其他参数严格匹配。结束判断只比较状态。此处没有执行生成动作，不能据此判定操作安全性或任务成功率。</p>",
    ]
    for k, title in titles.items():
        body.append(f'<h2 id="{k}">{title}</h2>')
        for n, item in enumerate((x for x in cases if x["kind"] == k), 1):
            msgs = item["messages"]
            body.append(f"""<article><small>{title}　{n:02d}　/　{escape(item["id"][:12])}　·　{item["best"]["input_tokens"]} tokens</small>
            <p>{escape(str(msgs[1]["content"]))}</p>
            {"".join(screenshot(p) for p in item["images"])}
            <details><summary>查看完整任务、历史工具调用及反馈</summary><pre>{quoted(msgs)}</pre></details>
            <div class="grid"><section><h3>专家动作</h3><pre>{quoted(item["best"]["gold"])}</pre></section>
            {card("原始模型", item["original"])}{card("SFT-V0 · Best", item["best"])}</div></article>""")
    body.append("</main></html>")
    (dest / "examples/comparison.html").write_text("\n".join(body))
