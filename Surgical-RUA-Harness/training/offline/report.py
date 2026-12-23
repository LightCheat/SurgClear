"""Static plots, tidy tables and a fully local four-model case browser."""

import base64
import json
from pathlib import Path

from training.sft.encoding import images

from .protocol import DATA, MODELS, OUT, ensure, load, rows

NAMES = ["原始模型", "Epoch 1", "Epoch 2", "Epoch 3"]
LABELS = {
    "normal": "常规操作",
    "spatial": "坐标换算",
    "recovery": "失败恢复",
    "review": "视觉复查",
    "termination": "终止相关",
}
COLORS = ["#697D93", "#0A7F79", "#D17229", "#5B52B5"]


def figs(data, cases):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    mpl.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.labelcolor": "#3A515F",
            "text.color": "#162E43",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#C5D2D9",
            "legend.frameon": False,
            "xtick.color": "#394F63",
            "ytick.color": "#394F63",
            "axes.axisbelow": True,
            "grid.color": "#E4EBEF",
            "grid.alpha": 0.9,
            "figure.dpi": 130,
        }
    )
    summaries = [data["models"][m] for m in MODELS]
    folder = OUT / "charts"
    folder.mkdir(exist_ok=True)

    def grid(title):
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
        fig.suptitle(title, x=0.02, ha="left", fontsize=15, fontweight="bold")
        for ax in axs:
            ax.grid(axis="y")
        return fig, axs

    def save(fig, name):
        for ax in fig.axes:
            if isinstance(ax.yaxis.get_major_formatter(), PercentFormatter):
                ax.set_yticks(np.linspace(0, 1, 6))
        fig.savefig(folder / (name + ".png"), dpi=155)
        plt.close(fig)

    def bars(ax, xlabels, scores):
        x = np.arange(len(xlabels))
        for i, (row, name, color) in enumerate(zip(scores, NAMES, COLORS, strict=True)):
            ax.bar(x + (i - 1.5) * 0.19, row, width=0.175, label=name, color=color)
        ax.set_xticks(x, xlabels)
        ax.set_ylim(0, 1.17)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(ncol=4, fontsize=9, loc="upper center", columnspacing=0.8, handlelength=1.0)

    fig, (a, b) = grid("01    工具选择与参数匹配    /    20 个验证场景 · 2,242 条决策")
    a.set_title("模型能选对工具，也能给对参数吗？")
    bars(
        a,
        ["格式合法", "工具一致", "参数精确", "参数容差内"],
        [[s[k] / s["n"] for k in ("valid", "tool", "exact", "close")] for s in summaries],
    )
    b.set_title("各类决策中工具和参数都符合的比例")
    bars(
        b,
        list(LABELS.values()),
        [[s["kind"][k]["close"] / s["kind"][k]["n"] for k in LABELS] for s in summaries],
    )
    save(fig, "decisions")
    fig, (a, b) = grid("02    运动终点误差    /    所有参考运动均计入分母")
    for ax, kind, label in [
        (a, "normal", "常规运动 · 280 条"),
        (b, "spatial", "明确要求坐标换算 · 210 条"),
    ]:
        ax.set_title(label)
        for model, name, color in zip(MODELS, NAMES, COLORS, strict=True):
            r = [
                x["predictions"][model]
                for x in cases
                if x["kind"] == kind and x["predictions"][model]["distance_mm"] is not None
            ]
            err = np.array([x["error_mm"] if x["error_mm"] is not None else np.inf for x in r])
            t = np.geomspace(0.01, 3000, 601)
            ax.step(t, [(err <= v).mean() for v in t], where="post", color=color, lw=2, label=name)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.055)
        ax.set_xlim(0.01, 3000)
        ax.set_xticks(
            [0.01, 0.1, 1, 10, 100, 1000, 3000], ["0.01", "0.1", "1", "10", "100", "1000", "3000"]
        )
        ax.axvline(1, ls="--", color="#385467", alpha=0.65, lw=1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("世界坐标终点误差上限（mm，对数轴）")
        ax.set_ylabel("达到误差要求的比例")
        ax.legend(loc="lower right", ncol=2, fontsize=9, facecolor="white", frameon=True)
    save(fig, "motion")
    fig, (a, b) = grid("03    过拟合检查    /    同一冻结模型在两组样本上的表现")
    for ax, k, title in [
        (a, "all", "全部样本的监督损失 · 每组 2,242 条"),
        (b, "normal", "常规运动的决策符合率 · 每组 280 条"),
    ]:
        ax.set_title(title)
        for train, color, label in [(True, "#17648C", "匹配训练集"), (False, "#BE552D", "验证集")]:
            if k == "all":
                y = [
                    s["matched_train_loss" if train else "validation_loss"][k]["loss"]
                    for s in summaries
                ]
            else:
                y = [
                    s["train_motion" if train else "motion"][k]["close"] / s["motion"][k]["n"]
                    for s in summaries
                ]
            ax.plot(NAMES, y, lw=2.3, color=color, marker="o", label=label)
            for i, v in enumerate(y):
                ax.annotate(
                    f"{v:.3f}" if k == "all" else f"{v:.1%}",
                    (i, v),
                    xytext=(0, 9 if train else -16),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color=color,
                )
        ax.margins(y=0.24, x=0.11)
        ax.legend(loc="best")
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save(fig, "overfit")
    fig, (a, b) = grid("04    损失分解    /    各部分按全部监督 token 数归一化，柱高为总 Loss")
    for ax, part, label in [
        (a, "matched_train_loss", "匹配训练集"),
        (b, "validation_loss", "验证集"),
    ]:
        ax.set_title(label)
        base = np.zeros(4)
        for key, tag, color in [
            ("xyz", "位置 / 位移", "#006D69"),
            ("rotation", "四元数", "#D78332"),
            ("rest", "其余内容", "#A9BED4"),
        ]:
            h = np.array([s[part]["all"]["fields"][key]["contribution"] for s in summaries])
            ax.bar(NAMES, h, bottom=base, label=tag, color=color, width=0.58)
            base += h
        ax.legend(ncol=3, fontsize=9, loc="upper center")
    ymax = max(a.get_ylim()[1], b.get_ylim()[1])
    for ax in [a, b]:
        ax.set_ylim(0, ymax * 1.15)
    save(fig, "fields")
    fig, axes = grid("05    组织表面方向的误差分布    /    仅统计终点与法向均可计算的动作")
    for ax, key, label in zip(
        axes, ["normal_mm", "tangent_mm"], ["绝对法向偏差", "切向距离"], strict=True
    ):
        for model, name, color in zip(MODELS, NAMES, COLORS, strict=True):
            values = [x["predictions"][model].get(key) for x in cases]
            values = np.sort([abs(x) for x in values if x is not None])
            if len(values):
                ax.step(
                    np.maximum(0.001, values),
                    np.arange(1, len(values) + 1) / len(values),
                    where="post",
                    color=color,
                    lw=2,
                    label=f"{name} · {len(values)}",
                )
        ax.set_title(label + "累计分布")
        ax.set_xscale("log")
        ax.set_xlim(0.001, 3000)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(
            [0.001, 0.01, 0.1, 1, 10, 100, 1000],
            ["≤0.001", "0.01", "0.1", "1", "10", "100", "1000"],
        )
        ax.set_xlabel("误差上限（mm，对数轴）")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="lower right", fontsize=9, frameon=True)
    save(fig, "surface")
    fig, (a, b) = grid("06    训练轮次与决策能力    /    同一验证集，模型权重冻结")
    a.set_title("五类任务的工具与参数联合符合率")
    for k, tag in LABELS.items():
        ys = [s["kind"][k]["close"] / s["kind"][k]["n"] for s in summaries]
        a.plot(NAMES, ys, marker="o", label=tag)
    a.set_ylim(-0.04, 1.24)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(ncol=3, fontsize=9, loc="upper center")
    b.set_title("验证损失与运动决策符合率")
    for s, name, color in zip(summaries, NAMES, COLORS, strict=True):
        x = s["validation_loss"]["all"]["loss"]
        y = s["motion"]["all"]["close"] / s["motion"]["all"]["n"]
        b.scatter(x, y, s=65, label=name, color=color)
        dx, dy = {"Epoch 2": (-16, 12), "Epoch 3": (18, -20)}.get(name, (0, 10))
        b.annotate(
            name, (x, y), xytext=(dx, dy), textcoords="offset points", ha="center", color=color
        )
    b.margins(x=0.18, y=0.20)
    b.set_xlabel("验证 Loss")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "epochs")
    fig, axes = grid("07    视觉与历史干预    /    每组相同的 200 条图文样本")
    for ax, k, name in zip(axes, MODELS[:2], NAMES[:2], strict=True):
        x = np.arange(6)
        values = [data["vision"][k][c]["all"] for c in "ABCDEF"]
        for j, (item, tag) in enumerate(
            [("tool", "工具一致"), ("close", "决策符合"), ("action_change", "相对 A 的决策变化")]
        ):
            ax.bar(
                x + (j - 1) * 0.25,
                [v[item] / v["n"] for v in values],
                0.22,
                color=COLORS[j + 1],
                label=tag,
            )
        ax.set_title(name)
        ax.set_xticks(
            x, ["A 原始", "B 无图", "C 错图", "D 短历史", "E 隐感知", "F 换顺序"], fontsize=9
        )
        ax.set_ylim(0, 1.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(loc="upper center", ncol=3, fontsize=9)
    save(fig, "vision")


def gallery(data, cases):
    from .ablation import prepare
    from .geometry import CASES

    context = list(rows(DATA / "validation.jsonl"))
    variants, spec = prepare(context)
    special = {r["id"]: r for r in spec["selected"]}
    controls = {
        m: {
            c: {r["id"]: r["output"]["text"] for r in rows(OUT / m / f"vision_{c}.jsonl")}
            for c in "ABCDEF"
        }
        for m in MODELS[:2]
    }
    rgb = {}
    for x, r in zip(cases, context, strict=True):
        ensure(x["id"] == r["id"], "display case mismatch")
        x["history"] = r["messages"][:-1]
        x["images"] = images(x["history"])
        if x["id"] in variants:
            k = x["id"]
            x["controls"] = {m: {c: controls[m][c][k] for c in "ABCDEF"} for m in MODELS[:2]}
            x["donor"] = special[k]["donor_seed"]
            x["replacements"] = images(variants[k]["C"])
            x["removed_pairs"] = special[k]["removed_pairs"]
            x["changed_inputs"] = special[k]["changed"]
        for p in x["images"]:
            if p not in rgb:
                rgb[p] = base64.b64encode((DATA / p).read_bytes()).decode("ascii")
    charts = {
        key: base64.b64encode((OUT / f"charts/{key}.png").read_bytes()).decode("ascii")
        for key in ("decisions", "motion", "overfit", "fields", "surface", "epochs", "vision")
    }
    payload = dict(
        summary=data["models"],
        cases=cases,
        rgb=rgb,
        names=NAMES,
        keys=MODELS,
        labels=LABELS,
        charts=charts,
        focus=CASES,
        vision=data["vision"],
        probes=data["probes"],
    )
    template = Path(__file__).with_name("viewer.html").read_text()
    template = template.replace(
        "{{EXTRA_HTML}}", Path(__file__).with_name("viewer_extra.html").read_text()
    )
    template = template.replace(
        "{{EXTRA_JS}}", Path(__file__).with_name("viewer_extra.js").read_text()
    )
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    (OUT / "report.html").write_text(template.replace("{{DATA}}", encoded))


if __name__ == "__main__":
    summary = load(OUT / "all_results.json")
    cases = load(OUT / "inspected_cases.json")
    figs(summary, cases)
    gallery(summary, cases)
