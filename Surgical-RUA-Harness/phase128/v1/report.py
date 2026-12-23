"""Incremental CPU analysis for committed records. No GPU imports."""

import csv
import json
import time
from statistics import mean
from . import metrics, viewer
from .common import OUT, HERE, ROOT, START, folder, load, lines, save, require, sha
from .diagnostics import diagnostics
from .progress import read_rows


def table(filename, rows, default=()):
    tmp = OUT / (filename + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or list(default),
            lineterminator="\n",
        )
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: json.dumps(
                        v, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                    )
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in row.items()
                }
            )
    tmp.replace(OUT / filename)


def timing(rows):
    ev = list(lines(OUT / "events.jsonl"))
    done = next((x["utc_s"] for x in ev if x["event"] == "complete"), None)
    end = done or time.time()
    t = lambda key: [x["utc_s"] for x in ev if x["event"] == key]
    started = [x["utc_s"] for x in ev if x["event"] == "locked" and x["stage"] == "run"]
    probes = [x for x in ev if x["event"] == "locked" and x["stage"] == "probe"]
    probes_end = [x for x in ev if x["event"] == "releasing" and x["stage"] == "probe"]
    batches = [
        x
        for x in ev
        if x["event"] == "R1_ready" and started and x["utc_s"] >= started[0]
    ]
    used = load(OUT / "baseline.json")["eligible"]
    measured = [x for x in rows if x["group"] != "A" or x["seed"] not in used]
    probes_a = [x for x in load(OUT / "probes.json")["records"] if x["group"] == "A"]
    marks = {
        "started": START,
        "submitted": t("schedule")[0],
        "frozen": t("frozen")[0],
        "locked": started[0] if started else None,
    }
    marks.update(
        {"seeds_" + str(x["scenes"]): x["utc_s"] for x in ev if x["event"] == "gate"}
    )
    life = [x for x in ev if x["event"] == "resources"]
    return dict(
        elapsed_s=end - START,
        completed_utc_s=done,
        gpu_queue_s=end - started[0] if started else None,
        committed=len(rows),
        new=len(measured),
        reused=len(used),
        gpu_loads=len(batches),
        model_loading_s=sum(x["seconds"] for x in batches),
        new_trajectory_s=sum(x["total_wall_s"] for x in measured),
        new_replay_s=sum(x["replay_s"] for x in measured),
        inference_s=sum(x["inference_s"] for x in measured),
        equivalent_history_s=sum(x["total_wall_s"] for x in rows if x not in measured),
        probe_s=probes_end[0]["utc_s"] - probes[0]["utc_s"]
        if probes and probes_end
        else None,
        probes_A_before_s=mean(x["old_latency_s"] for x in probes_a),
        probes_A_today_s=mean(x["latency_s"] for x in probes_a),
        marks=marks,
        batch_recycle=len(t("recycle")),
        faults=len(t("fault")),
        replay_only=len(t("replay_only")),
        min_host_free_gib=min((x["MemAvailable"] / 2**20 for x in life), default=None),
        peak_rss_gib=max((x["VmHWM"] / 2**20 for x in life), default=None),
        min_free_disk_gib=min((x["free_gib"] for x in life), default=None),
    )


def outcomes(info):
    g = info["groups"].get("E")
    if not g or g["n"] != 30:
        return {}
    return dict(
        strict=g["counts"]["strict"] >= 21,
        clearance=g["stats"]["clearance"]["mean"] >= 0.92,
        rounds=g["stats"]["rounds"]["mean"] <= 80,
        total_wall_s=g["stats"]["total_wall_s"]["mean"] <= 200,
        request_limit=g["counts"]["request_limit"] <= 3,
        collision=g["counts"]["collision"] == 0,
    )


def build(final=False):
    from .protocol import verify
    from .storage import validate
    from .audit import check
    from .protocol import key

    manifest = verify(all_files=final)
    base = load(OUT / "baseline.json")
    mapping = read_rows()
    rows = [mapping[k] for k in sorted(mapping)]
    if final:
        require(
            len(rows) == 150 and (OUT / "acceptance/30.json").exists(),
            "final needs 150 verified results",
        )
    index = []
    for x in rows:
        n, g = x["seed"], x["group"]
        p = folder(n, g, base)
        hist = not p.is_relative_to(OUT)
        if final:
            if not hist:
                validate(p, key(manifest, n, g))
            checkresult = check(p, g, n)
            require(
                checkresult["strict"] == x["strict"]
                and metrics.scene(p, g, n)
                == {k: v for k, v in x.items() if k != "commit_order"},
                "metric drift",
            )
        replay = load(p / "replay.json")
        require(replay["verified"] and replay["same_guard"], "missing verified replay")
        index.append(
            dict(
                group=g,
                seed=n,
                source="archive" if hist else "new",
                folder=str(p.relative_to(ROOT)),
                marker=sha(p / "complete.json"),
                key=sha(p / "cache_key.json"),
                verified=replay["verified"],
                same_guard=replay["same_guard"],
                replayed_atoms=replay["calls"],
                frames=replay["frames"],
                substeps=replay["substeps"],
                decision_log="interactions.jsonl" if hist else "decisions.jsonl",
                score=sha(p / "score.json"),
                replay=sha(p / "replay.json"),
            )
        )
    pairs = metrics.pairs(rows)
    require(
        len(pairs) == len(rows) - len(base["rows"])
        if len(base["rows"]) == 30
        else len(pairs) <= 120,
        "wrong paired denominator",
    )
    info = metrics.summarize(rows)
    info.update(
        runtime=timing(rows),
        receipt=manifest["fingerprint"],
        targets_met=outcomes(info),
    )
    diag, combos = diagnostics(rows, pairs)
    for g, block in info["groups"].items():
        require(
            block["stats"]["queries"]["total"]
            == diag["groups"][g]["counters"].get("all_high_frequency", 0),
            "query reconciliation",
        )

    def aggregate():
        for g, block in info["groups"].items():
            for sample in ("stats", "strict", "common", "suffix", "suffix_reached"):
                for k, d in block[sample].items():
                    yield dict(group=g, scope=sample, metric=k, **d)

    table("distributions.csv", list(aggregate()))
    table("scenes.csv", rows)
    table("pairs.csv", pairs, ("seed", "before", "after", "result"))
    table(
        "composites.csv", combos, ("seed", "group", "decision", "name", "legal", "full")
    )
    table("index.csv", index)
    save(OUT / "scenes.json", rows)
    save(OUT / "summary.json", info)
    save(OUT / "diagnostics.json", diag)
    save(OUT / "paired.json", pairs)
    if final:
        from .document import render

        render(rows, info, diag)
    page = viewer.build(rows, info, diag)
    require(page["cases"] == len(rows), "page missing cases")
    digest = dict(
        rows=len(rows),
        pairs=len(pairs),
        metrics=sha(OUT / "scenes.csv"),
        report=page,
        as_of=time.time(),
        final=final,
        jobs={g: x["n"] for g, x in info["groups"].items()},
        combos=len(combos),
        entry=sha(HERE / "report.py"),
        raw_replayed=sum(x["replayed_atoms"] for x in index),
        no_collision=not any(x["collision"] for x in rows),
    )
    save(OUT / "delivery.json", digest)
    print(json.dumps(digest, ensure_ascii=False))
