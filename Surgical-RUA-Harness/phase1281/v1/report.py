"""Generate a local, paired report from immutable committed cells."""

import csv
import json
from statistics import mean, median
from datetime import datetime, timezone
from .common import (
    OUT,
    P,
    ROOT,
    START,
    PILOT,
    RUN,
    save,
    sha,
    require,
    load,
    lines,
)
from .protocol import verify
from .queue import cached, tasks, path, prefix_match
from .screen import choose, recommend
from .metrics import paired
from .fork import compare


def table(name, rows):
    keys = dict.fromkeys(k for x in rows for k in x)
    tmp = OUT / (name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keys))
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                }
            )
    tmp.replace(OUT / name)


def pick(rows, g):
    return [r for r in rows if r["group"] == g]


def aggregate(rows):
    counts = "strict reached legacy success active_off retreat review claim wrong evidence_gap safe_unable early_unable zero request_limit repeated safety_stop forced emergency collision missing_report".split()
    averages = "clearance requests rounds executed suffix_rounds suffix_requests suffix_executed suffix_inference_s suffix_gain_ml suffix_input_tokens suffix_output_tokens suffix_rejections rejections repeat_rounds effective_moves suffix_effective_moves suffix_gains sim_s suffix_sim_s total_wall_s prefix_wall_s replay_s post90_rounds post_gain_rounds post_pump_rounds".split()
    out = dict(
        n=len(rows),
        triggers=sum(bool(r["trigger_k"]) for r in rows),
        counts={k: sum(r[k] for r in rows) for k in counts},
        peak_gib=max(r["peak_gib"] for r in rows),
        extra_token_max=max(r["extra_token_max"] for r in rows),
    )
    for k in averages:
        v = [r[k] for r in rows if r[k] is not None]
        out[k] = dict(
            n=len(v),
            mean=mean(v) if v else None,
            median=median(v) if v else None,
            total=sum(v) if v else None,
        )
    return out


def compare_rows(stage, a, b, rows, ls):
    first, second = pick(rows, a), pick(rows, b)
    stats = paired(first, second)
    for x in first:
        y = next(y for y in second if x["seed"] == y["seed"])
        dkeys = "strict clearance suffix_rounds suffix_rejections suffix_inference_s suffix_gain_ml suffix_executed"
        if stage == "fresh":
            dkeys += " total_wall_s"
        ls.append(
            dict(
                stage=stage,
                seed=x["seed"],
                before=a,
                after=b,
                category=x["category"],
                k=x["k"],
                at90=x["at90"],
                before_strict=x["strict"],
                after_strict=y["strict"],
                before_clearance=x["clearance"],
                after_clearance=y["clearance"],
                before_reason=x["reason"],
                after_reason=y["reason"],
                **{"delta_" + k: y[k] - x[k] for k in dkeys.split()},
            )
        )
    for s in (stats, stats["shared"]):
        subset = (
            stats["both_seeds"] if s is stats["shared"] else [r["seed"] for r in first]
        )
        keys = ["suffix_rounds", "suffix_inference_s"] + (
            ["total_wall_s"] if stage == "fresh" else []
        )
        s["time_by_group"] = {
            g: {
                k: mean([r[k] for r in pick(rows, g) if r["seed"] in subset])
                if subset
                else None
                for k in keys
            }
            for g in (a, b)
        }
    return stats


def timeline():
    events = list(lines(OUT / "events.jsonl"))

    def entries(kind):
        return [e for e in events if e["event"] == kind]

    end = entries("complete")[0]["utc_s"]
    marks = {k: entries(k)[0]["utc_s"] for k in ("frozen", "selected", "complete")}
    marks.update({"gate_" + str(x["count"]): x["utc_s"] for x in entries("gate")})
    marks["start"] = START
    marks["first_branch"] = entries("begin")[0]["utc_s"]
    marks["first_fresh"] = next(
        e["utc_s"] for e in entries("begin") if e["task"][0] == "fresh"
    )
    marks["probe_end"] = entries("probe_done")[-1]["utc_s"]
    t = dict(
        elapsed_s=end - START,
        marks_utc={
            k: datetime.fromtimestamp(v, timezone.utc).isoformat()
            for k, v in sorted(marks.items(), key=lambda item: item[1])
        },
        pilot_s=marks["gate_6"] - marks["first_branch"],
        branch_s=marks["selected"] - marks["first_branch"],
        fresh_s=end - marks["first_fresh"],
        loads=len(entries("R1_ready")),
        load_s=sum(e["seconds"] for e in entries("R1_ready")),
        faults=entries("fault"),
        pause_requests=entries("pause_requested"),
        recovered=entries("recover_scored"),
        batches_recycled=len(entries("recycle")),
    )
    save(OUT / "timeline.json", t)
    return t


def build():
    from . import cases, viewer, document

    cfg = verify()
    selection = load(OUT / "selection.json")
    seq = tasks(cfg, selection)
    committed = cached(cfg, seq)
    require(len(committed) == len(seq), "only complete panels can be scored")
    old = load(OUT / "historical.json")
    branch = old + [r for t, r in committed.items() if t[0] == "branch"]
    fresh = [r for t, r in committed.items() if t[0] == "fresh"]
    require(
        all(selection[k] == v for k, v in choose(branch).items()), "selection mismatch"
    )
    rec, gates = recommend(fresh)
    winner = selection["winner"]
    pairs = []
    arms = {
        "branch": ["D", "D1", "D2"],
        "fresh": ["A", "D"] + ([winner] if winner else []),
    }
    result = dict(
        run=RUN,
        branch=branch,
        fresh=fresh,
        arms=arms,
        selection=selection,
        recommendation=rec,
        comparisons={},
        gates=gates,
        summary={},
        runtime=timeline(),
        history=load(OUT / "agent3/history.json")["summary"],
    )
    index = []
    review = []
    triggers = []
    for stage, groups in arms.items():
        rows = result[stage]
        result["summary"][stage] = {g: aggregate(pick(rows, g)) for g in groups}
        order = (
            [("D", "D1"), ("D", "D2"), ("D1", "D2")]
            if stage == "branch"
            else [("A", "D")] + ([("D", winner), ("A", winner)] if winner else [])
        )
        result["comparisons"][stage] = {
            b + "-" + a: compare_rows(stage, a, b, rows, pairs) for a, b in order
        }
        for r in rows:
            n, g = r["seed"], r["group"]
            hist = stage == "branch" and g == "D"
            p = P / "runs/D" / str(n) if hist else path((stage, g, n))
            audit = load(p / "audit.json")
            rp = load(p / "replay.json")
            require(
                audit["ok"]
                and rp["verified"]
                and rp["same_guard"]
                and not r["collision"],
                "invalid cell",
            )
            index.append(
                dict(
                    stage=stage,
                    group=g,
                    seed=n,
                    origin="archive" if hist else "new",
                    folder=str(p.relative_to(ROOT)),
                    complete=sha(p / "complete.json"),
                    commands=sha(p / "decisions.jsonl"),
                    audit=sha(p / "audit.json"),
                    replay=sha(p / "replay.json"),
                    state=r["state"],
                    k=r["k"],
                )
            )
            review.append(
                dict(
                    stage=stage,
                    group=g,
                    seed=n,
                    calls=rp["calls"],
                    frames=rp["frames"],
                    verified=rp["verified"],
                    same_guard=rp["same_guard"],
                    ok=audit["ok"],
                    strict=r["strict"],
                    audit_s=r.get("audit_s"),
                    replay_s=r["replay_s"],
                    max_input=audit.get("max_input"),
                    prefix_wall_s=r["prefix_wall_s"],
                )
            )
            if stage == "fresh":
                triggers.append(
                    dict(
                        stage=stage,
                        group=g,
                        seed=n,
                        k=r["trigger_k"],
                        kind=r["trigger_kind"],
                        strict=r["strict"],
                    )
                )
        table(stage + ".csv", rows)
    for r in load(OUT / "agent3/history.json")["rows"]:
        if r["group"] == "D":
            triggers.append(
                dict(
                    stage="historical",
                    seed=r["seed"],
                    group="D",
                    k=r["trigger_k"],
                    kind=r["trigger_kind"],
                    strict=r["strict"],
                )
            )
    for n in {r["seed"] for r in old}:
        compare(*(load(path(("branch", g, n)) / "snapshot.json") for g in ("D1", "D2")))
    if winner:
        for n in {r["seed"] for r in fresh}:
            prefix_match(path(("fresh", "D", n)), path(("fresh", winner, n)))
    table("index.csv", index)
    table("pairs.csv", pairs)
    table("triggers.csv", triggers)
    table("replays.csv", review)
    save(OUT / "probes.json", [load(OUT / f"probes/{n}/complete.json") for n in PILOT])
    save(OUT / "summary.json", result)
    details = cases.build(result)
    save(OUT / "cases.json", details)
    table("strata.csv", details["strata"])
    document.render(result, details)
    view = viewer.build(result)
    print("report", view, rec)
    return result


if __name__ == "__main__":
    build()
