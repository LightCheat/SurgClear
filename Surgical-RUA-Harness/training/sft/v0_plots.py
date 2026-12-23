"""Offline figures from the active JSONL logs. Intermediate and full curves stay separate."""

import matplotlib

from .v0_audit import records, weighted
from .v0_data import KINDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

COLORS = ["#006B69", "#1E57A3", "#C25325", "#7651A8", "#987112"]


def series(ax, xs, ys, label, color=0, dots=False, **options):
    ax.plot(
        xs,
        ys,
        label=label,
        color=COLORS[color],
        lw=1.7,
        marker="o" if dots else None,
        markersize=5,
        **options,
    )


def plots(dest):
    steps = records(dest, "steps")
    events = records(dest, "validation")
    out = dest / "reports/curves"
    out.mkdir(exist_ok=True, parents=True)
    xs = [r["step"] for r in steps]
    subset = [e for e in events if e["kind"] == "subset"]
    full = [e for e in events if e["kind"] == "full"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": "#18283A",
            "axes.labelcolor": "#34485D",
            "xtick.color": "#42566A",
            "ytick.color": "#42566A",
            "axes.edgecolor": "#BCCAD3",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlesize": 12,
            "font.size": 10,
            "legend.frameon": False,
            "axes.grid": True,
            "grid.color": "#E2EAF0",
            "grid.alpha": 0.8,
        }
    )

    def chart(name, panels):
        fig, axes = plt.subplots(
            len(panels),
            1,
            squeeze=False,
            figsize=(10, 1.1 + 3.3 * len(panels)),
            layout="constrained",
        )
        for ax, (title, draw) in zip(axes.ravel(), panels, strict=True):
            draw(ax)
            ax.set_title(title, pad=10)
            ax.set_xlabel("Optimizer update")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
            if ax.lines:
                ax.legend(ncol=3, loc="best", fontsize=9)
        fig.suptitle(
            f"Surgical RUA    /    {dest.name}     •     {dest.parent.name}    /    step {xs[-1]:,}",
            fontsize=10,
            color="#62768B",
            horizontalalignment="right",
            x=0.98,
        )
        stage = out / (name + ".tmp")
        fig.savefig(stage, format="png", dpi=165)
        plt.close(fig)
        stage.replace(out / (name + ".png"))

    def metric(key, title, lines):
        def draw(ax):
            for j, (name, label) in enumerate(lines):
                series(ax, xs, [r[name] for r in steps], label, j)

        chart(key, [(title, draw)])

    def training(ax):
        series(ax, xs, [r["loss"] for r in steps], "Per update", 1, alpha=0.27)
        series(
            ax,
            xs,
            [weighted(steps[max(0, i - 24) : i + 1]) for i in range(len(steps))],
            "Trailing 25 updates, label weighted",
        )

    chart("train_loss", [("Training loss   /   nats per supervised token", training)])
    metric("learning_rate", "Learning rate used for each update", [("lr", "Learning rate")])
    metric("gradient_norm", "Gradient norm before clipping", [("grad_norm", "Global L2 norm")])
    metric(
        "gpu_memory",
        "GPU memory   /   GiB",
        [
            ("allocated_gib", "Allocated"),
            ("reserved_gib", "Reserved"),
            ("peak_allocated_gib", "Epoch peak allocated"),
            ("peak_reserved_gib", "Epoch peak reserved"),
        ],
    )
    metric(
        "gpu_activity",
        "GPU observations at update boundaries",
        [("gpu_percent", "Utilization (%)"), ("temp_c", "Temperature (C)")],
    )
    metric("speed", "Training throughput   /   input tokens per second", [("tokens_s", "Tokens/s")])
    metric(
        "step_time",
        "Wall time   /   seconds",
        [("seconds", "Update"), ("micro_s", "Mean micro batch")],
    )

    def duration(ax):
        for j, (key, label) in enumerate(
            [("elapsed_s", "Elapsed"), ("eta_s", "Estimated remaining")]
        ):
            series(ax, xs, [r[key] / 3600 for r in steps], label, j)

    chart("duration", [("Cumulative time and forecast   /   hours", duration)])

    def validation(events, keys):
        def draw(ax):
            for i, key in enumerate(keys):
                series(
                    ax,
                    [e["step"] for e in events],
                    [e["scores"][key]["loss"] for e in events],
                    key,
                    i,
                    True,
                )

        return draw

    groups = [
        (name, ev)
        for name, ev in [("Epoch validation", full), ("Fixed interim panel", subset)]
        if ev
    ]
    if groups:
        for fn, keys in [("validation", ["all"]), ("categories", KINDS)]:
            chart(
                fn,
                [
                    (
                        f"{name}   /   {ev[0]['scores']['all']['n']:,} samples   /   loss per supervised token",
                        validation(ev, keys),
                    )
                    for name, ev in groups
                ],
            )
        if full:

            def compare(ax):
                series(
                    ax,
                    [e["step"] for e in full],
                    [weighted([s for s in steps if s["epoch"] == e["epoch"]]) for e in full],
                    "Training, epoch mean",
                    0,
                    True,
                )
                series(
                    ax,
                    [e["step"] for e in full],
                    [e["scores"]["all"]["loss"] for e in full],
                    "Validation, full split",
                    2,
                    True,
                )

            chart("comparison", [("Epoch losses   /   label weighted", compare)])
    print(out, flush=True)
