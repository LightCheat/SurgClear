"""Build a local, offline dashboard. Each selected pair loads only two read-only traces."""

import json
import os

from training.sft.encoding import images

from .analysis import experiment
from .audit import divergence
from .common import (
    DIR,
    OUT,
    ROOT,
    ensure,
    load,
    raw,
    rows,
    scenarios,
    sha,
    write,
)
from .evidence import evidence
from .metrics import timeline
from .runner import path_for


def compact(x):
    return json.dumps(
        x, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")


def trace(path, key):
    data = []
    actions = raw(path)
    before = load(path / "initial.json")["state"]["tcp"]
    actual = iter(rows(path / "post.jsonl"))
    before_time = 0.0
    before_ml = 0.0
    last_frame = None
    for x in actions:
        after = before
        gain = 0.0
        if x["executed"]:
            state = next(actual)
            after = dict(
                position_m=state["tcp"], quaternion_wxyz=state["quaternion_wxyz"]
            )
            gain = state["sucked"] - before_ml
            before_ml = state["sucked"]
        ims = images(x["messages"])
        for img in ims:
            ensure((path / img).is_file(), "image reference")
        last_frame = x["image"] or last_frame
        data.append(
            dict(
                round=x["round"],
                before=before,
                after=after,
                input=x["messages"],
                cmd=x["command"],
                output=x["output"]["raw_text"],
                feedback=x["feedback"],
                tokens=x["output"]["input_tokens"],
                audit=x.get("context_audit"),
                executed=x["executed"],
                gain=gain,
                total=before_ml,
                seconds=x["end_s"],
                dt=x["end_s"] - before_time,
                frame=x["frame_after"],
                latest=last_frame,
                images=ims,
                stop=x["stop"],
                prefix=x.get("replayed_prefix", False),
            )
        )
        before = after
        before_time = x["end_s"]
    write(
        OUT / "traces" / (key + ".js"),
        "window.registerTrace(" + compact(key) + "," + compact(data) + ");\n",
    )
    return dict(key=key, base=os.path.relpath(path, OUT), trace_rounds=len(data))


def render():
    ensure(
        sha(DIR / "analysis.py") == load(OUT / "analysis_config.json")["sha256"],
        "analysis drift",
    )
    results, stats = experiment()
    audit = load(OUT / "audit/audit.json")
    exp = evidence()
    fork = load(OUT / "branch_summary.json")
    records = []
    for m in stats:
        g, a, s = m["model"], m["arm"], m["seed"]
        p = path_for("main", g, a, s)
        values = trace(p, f"{g}_{a}_{s}")
        movie = OUT / "video" / f"{g}_{a}_{s}.mp4"
        records.append(
            dict(
                **m,
                **values,
                video=str(movie.relative_to(OUT)) if movie.is_file() else None,
            )
        )
    branches = []
    for b in fork["records"]:
        p = ROOT / b["path"]
        values = trace(p, f"branch_{b['arm']}_{b['seed']}")
        diff = divergence(
            timeline(path_for("branch", "epoch_2", "A", b["seed"])), timeline(p)
        )
        branches.append(
            dict(
                **b,
                **values,
                first_key=diff["key"] or diff["exact"],
                first_exact=diff["exact"],
            )
        )
    body = dict(
        results=results,
        stats=records,
        forks=branches,
        diagnosis=exp,
        audit=audit["training"],
        kinds={s: x["scene"]["category"] for s, x in scenarios().items()},
    )
    text = (DIR / "viewer.html").read_text().replace("__DATA__", compact(body))
    write(OUT / "viewer.js", (DIR / "viewer.js").read_text())
    write(OUT / "report.html", text)
    print(
        "verified and exported",
        len(records),
        "main and",
        len(branches),
        "branches",
        OUT / "report.html",
    )


if __name__ == "__main__":
    render()
