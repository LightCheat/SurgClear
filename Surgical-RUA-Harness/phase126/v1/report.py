"""Build a local, audit-first dashboard. The student never imports this reader."""

import json
import os
from collections import Counter

from phase125.common import write
from phase125.metrics import timeline

from .common import (
    CONFIG,
    HERE,
    OUT,
    ROOT,
    TRAIN,
    csvout,
    ensure,
    load,
    raw,
    readplan,
    rows,
    sealed,
    sha,
    signature,
)
from .data import DATABASE, picture, teacher_path
from .evaluate import NAMES, dev_path, fork_path
from .metrics import count, diagnose, distribution, summarize

RESULT = OUT / "results"
WEB = OUT / "viewer"


def line(v):
    return json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def public_file(path, text):
    # Only generated presentation in our own versioned output directory is refreshed.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def stats(v):
    def c(k):
        return count(sum(x[k] for x in v), len(v))

    return dict(
        n=len(v),
        valid=c("valid"),
        tool=c("tool_correct"),
        exact=c("arguments_exact"),
        near=c("arguments_close"),
        loss=sum(x["nll"] for x in v) / sum(x["labels"] for x in v),
        tokens=sum(x["labels"] for x in v),
        seconds=sum(x["inference_s"] for x in v),
    )


def offline():
    details = []
    summary = {}
    for name in ("legacy", "special"):
        pool = []
        for group in NAMES:
            path = OUT / "offline" / group / name / "generated.jsonl"
            marker = load(OUT / "completed/offline" / (group + ".json"))
            ensure(sha(path) == marker["items"][name]["sha256"], "offline identity")
            v = list(rows(path))
            pool.append(v)
            for k in ["stage", "kind", "detail", "all"]:
                for cat in sorted({x.get(k, "all") for x in v}):
                    sub = [x for x in v if x.get(k, "all") == cat]
                    top = stats(sub)
                    if k == "all":
                        summary[group + "_" + name] = top
                    details.append(
                        dict(group=group, source=name, dimension=k, category=cat, **top)
                    )
        ensure(
            len({signature([x["id"] for x in p]) for p in pool}) == 1,
            "unpaired offline",
        )
        # Matched inputs per case. Co-locate all three actual responses for review.
        for j, x in enumerate(rows(DATABASE / (name + "_validation/data.jsonl"))):
            assert all(y[j]["id"] == x["id"] for y in pool)
            if j % 40 == 0:
                chunk = []
            chunk.append(
                dict(
                    id=x["id"],
                    messages=x["messages"],
                    stage=x["stage"],
                    episode=x["episode"],
                    step=x["step"],
                    predictions={g: y[j] for g, y in zip(NAMES, pool)},
                )
            )
            if len(chunk) == 40 or j + 1 == len(pool[0]):
                write(
                    WEB / "offline" / f"{name}_{j // 40}.js",
                    "window.showBatch(" + line(chunk) + ");",
                )
    csvout(
        RESULT / "offline.csv",
        [
            {**r, **{k: r[k]["rate"] for k in ("tool", "valid", "exact", "near")}}
            for r in details
        ],
    )
    sealed(RESULT / "offline.json", details)
    return summary, details


def checks(split, group, id, p):
    manifest = load(
        OUT
        / "completed"
        / ("forks" if split == "branches" else "dev")
        / (group + ".json")
    )["items"]
    expected = manifest[id] if split == "branches" else manifest[split][str(id)]
    ensure(sha(p / "complete.json") == expected, "result mismatch")
    ensure(
        all(sha(p / k) == h for k, h in load(p / "complete.json")["files"].items()),
        "record hash",
    )


def pair_panel(split):
    table = []
    folders = []
    rejections = []
    if split == "branches":
        items = load(OUT / "chosen/validation.json")["idents"]
    else:
        items = (
            CONFIG["old20"]
            if split == "old"
            else [r["seed"] for r in readplan()["splits"]["new"]]
        )
    for id in items:
        reference = teacher_path("validation", id) if split == "branches" else None
        states = set()
        for g in NAMES:
            p = dev_path(g, split, id) if not reference else fork_path(g, id)
            checks(split, g, id, p)
            m, t = diagnose(p, g, split, reference)
            table.append(m)
            folders.append((p, m))
            states.add(sha(p / "initial.json"))
            for x in t:
                if x.get("reject"):
                    rejections.append(
                        dict(
                            split=split,
                            seed=m["seed"],
                            group=g,
                            round=x["round"],
                            tool=x["tool"],
                            error=x["feedback"]["error"],
                            tcp=x["tcp"],
                            goal=x["goal"],
                            repeat=x["repeat"],
                            ratio=x["ratio"],
                            prefix=bool(reference and x["round"] <= m["pivot"]),
                        )
                    )
        ensure(len(states) == 1, "initial state mismatch")
    stats, paired = summarize(table)
    for k, v in [("scenes", table), ("pairs", paired), ("rejections", rejections)]:
        if v:
            csvout(RESULT / split / (k + ".csv"), v)
        sealed(RESULT / split / (k + ".json"), v)
    sealed(RESULT / split / "summary.json", stats)
    return stats, table, folders


def corrections(split):
    chosen = load(
        OUT / ("coverage" if split == "train" else "chosen") / (split + ".json")
    )
    selected = chosen["idents"]
    cases = []
    allcases = []
    folders = []
    for a in sorted((OUT / "teacher" / split).glob("*/audit.json")):
        p = a.parent
        v = load(a)
        if p.name in selected:
            cases.append(v)
        allcases.append(dict(v, selected=p.name in selected))
        folders.append(
            (
                p,
                dict(
                    seed=v["seed"],
                    model="teacher",
                    split="teacher_" + split,
                    selected=p.name in selected,
                    branch=p.name,
                    strict=v["outcome"] == "completed",
                    failure=v["outcome"] if v["accepted"] else "filtered",
                    clearance=v["ratio"],
                    error=v["error"],
                    kind=v["kind"],
                    pivot=v["fork"],
                    basis=v["basis"],
                ),
            )
        )
    ensure(len(cases) == len(selected), "teacher selection")
    csvout(RESULT / ("corrections_" + split + ".csv"), allcases)

    def profile(pool):
        rel = [
            c for c in pool if c["tool"] == "move_relative" and c.get("dz_mm", 0) < 0
        ]
        with_patch = [q["target"] for q in rel if q["target"]]
        return dict(
            total=len(pool),
            seeds=len({x["seed"] for x in pool}),
            outcome=Counter(x["outcome"] for x in pool),
            tools=Counter(x["tool"] for x in pool),
            error=Counter(x["error"] for x in pool),
            basis=Counter(x["basis"] for x in pool),
            relative_down=len(rel),
            relative_first=sum(not v["after_intake"] for v in rel),
            relative_later=sum(v["after_intake"] for v in rel),
            rel_below90=sum(v["ratio_before"] < 0.9 for v in rel),
            rel_no_evidence=len(rel) - len(with_patch),
            dz_mm=distribution([v["dz_mm"] for v in rel]),
            nz=distribution([v["normal"][2] for v in with_patch if v.get("normal")]),
            labels=sum(x["decisions"] for x in pool),
            verified=sum(
                load(teacher_path(split, x["id"]) / "replay.json")["verified"]
                for x in pool
            ),
        )

    m = load(DATABASE / ("special_" + split) / "manifest.json")
    info = dict(
        selected=profile(cases),
        natural=profile([v for v in cases if v["natural"]]),
        boundary=profile([v for v in cases if not v["natural"]]),
        candidates=chosen,
        all_attempts=len(allcases),
        labels=m["groups"],
        tokens=m["supervision"],
        batches=m["batches"],
    )
    ensure(m["decisions"] == info["selected"]["labels"], "coverage")
    return info, folders


def assets(folders):
    index = []
    for p, m in folders:
        name = m["split"] + "_" + m["model"] + "_" + p.name
        src = WEB / "cases" / (name + ".js")
        url = os.path.relpath(p, WEB)
        seq = raw(p)
        if not src.exists():
            results = []
            for step, x in zip(timeline(p), seq, strict=True):
                # Preserve full prompt, raw text and tokens. Ground truth belongs to a separate object.
                results.append(
                    dict(
                        raw=x,
                        evaluation={
                            k: step.get(k)
                            for k in (
                                "tcp",
                                "actual",
                                "goal",
                                "sim_s",
                                "ratio",
                                "gain_ml",
                                "repeat",
                                "latest_rgb",
                                "reject",
                                "protected",
                                "target_proxy",
                            )
                        },
                    )
                )
            write(
                src,
                "window.showCase("
                + line(
                    dict(
                        name=name,
                        steps=results,
                        score=load(p / "score.json"),
                        watchdog=load(p / "cleanup.json"),
                        audit=load(p / "audit.json")
                        if (p / "audit.json").exists()
                        else None,
                    )
                )
                + ");",
            )
        index.append(dict(name=name, url=url, length=len(seq), m=m))
    return index


def video_list():
    video = OUT / "video"
    return [
        dict(**load(p), url=os.path.relpath(p.with_suffix(".mp4"), WEB))
        for p in sorted(video.glob("*.json"))
        if p.with_suffix(".mp4").exists()
    ]


def summarize_training():
    info = {}
    for g in ("trial", "C1", "R1"):
        s = load(TRAIN / g / "complete.json")
        a = list(rows(TRAIN / g / "metrics/steps.jsonl"))
        n = s["strata"]["all"]
        v = s["strata"].get("special", {})
        info[g] = dict(
            **{k: x for k, x in s.items() if k != "initial"},
            start=s["initial"]["parameters"],
            share={k: v.get(k, 0) / n[k] for k in ("visits", "labels", "input_tokens")},
            line=[
                dict(step=x["step"], value=x["loss"], grad=x["grad_norm"]) for x in a
            ],
            training_wall=sum(x["seconds"] for x in a),
        )
    return info


def deliver():
    for g in NAMES:
        ensure((OUT / "completed/dev" / (g + ".json")).exists(), "wait for all groups")
    RESULT.mkdir(parents=True, exist_ok=True)
    train = summarize_training()
    labels = {}
    summaries = {}
    tables = {}
    folders = []
    for split in ("train", "validation"):
        labels[split], refs = corrections(split)
        folders += refs
        for f in sorted((OUT / "sources" / split).glob("*/complete.json")):
            m = load(f.parent / "metrics.json")
            folders.append(
                (
                    f.parent,
                    dict(
                        seed=m["seed"],
                        model="source",
                        split="source_" + split,
                        failure=m["reason"],
                        clearance=m["clearance_ratio"],
                    ),
                )
            )
    for split in ("branches", "old", "new"):
        summaries[split], tables[split], cases = pair_panel(split)
        folders += cases
    all_rgb = {
        picture(p.relative_to(ROOT))
        for a, b in folders
        if b["split"] == "new"
        for p in (a / "rgb").glob("*.png")
    }
    overlaps = {
        k: sorted(set(load(q)["images"]) & all_rgb)
        for k in [
            "special_train",
            "special_validation",
            "legacy_train",
            "legacy_validation",
        ]
        for q in [DATABASE / k / "manifest.json"]
    }
    sealed(
        RESULT / "new_pixel_audit.json", dict(images=len(all_rgb), collisions=overlaps)
    )
    off, details = offline()
    stats = dict(
        training=train,
        datasets=labels,
        offline=off,
        panels=summaries,
        checkpoints=load(TRAIN / "fixed.json"),
    )
    sealed(RESULT / "summary.json", stats)
    summary_csv = []
    for split, v in summaries.items():
        for g, r in v["models"].items():
            summary_csv.append(
                dict(
                    split=split,
                    group=g,
                    n=r["n"],
                    **{k: x["n"] for k, x in r["rates"].items()},
                    mean=r["clearance"]["mean"],
                    median=r["clearance"]["median"],
                    motion_requests=r["refused"]["N"],
                    rejected=r["refused"]["n"],
                    repeats=r["repeated"]["n"],
                    **{
                        k + "_n": r["recovery"][k]["n"]
                        for k in ("all", "below90", "already90")
                    },
                    recovered=r["recovery"]["all"]["recovered"]["n"],
                    gain_below90=r["recovery"]["below90"]["gain_after"]["n"],
                    **{
                        k: x["mean"]
                        for k, x in r["efficiency"]["all"].items()
                        if k != "n"
                    },
                )
            )
    csvout(RESULT / "summary.csv", summary_csv)
    from .diagnostics import main as check_outcomes
    from rua_agent.tool_schema import schemas

    check_outcomes()
    index = assets(folders)
    public_file(
        WEB / "index.js",
        "const D="
        + line(
            dict(
                **stats,
                index=index,
                details=details,
                videos=video_list(),
                tools=schemas(),
                diagnostic=load(RESULT / "diagnostics.json"),
            )
        )
        + ";",
    )
    for fn in ("index.html", "app.js", "style.css"):
        public_file(WEB / fn, (HERE / fn).read_text())
    print("Verified", len(index), "trajectories", WEB / "index.html")
