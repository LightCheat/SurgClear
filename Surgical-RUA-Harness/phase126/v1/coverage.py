"""One pre-training coverage check on unvisited proposals from the frozen 86 sources.
No validation, student or development outcomes enter this step.
"""

from collections import Counter

from phase125.common import table

from .candidates import branch, candidates, folder, teacher_version
from .common import (
    OUT,
    csvout,
    ensure,
    journal,
    load,
    pin,
    readplan,
    record,
    sealed,
    sha,
)

DIR = OUT / "coverage"
RULE = dict(
    max_checks=48,
    target=120,
    want_completed=90,
    lower=100,
    per_seed=3,
    goal=0.75,
    priority="First real descent per previously unrepresented seed, then earliest remaining descent per underrepresented seed; one extra per seed. Never change an outcome.",
    exit_order="cover distinct public bases and seeds; prioritize cases requiring further treatment and new motion. Chronological ties. Retain full pool for audit.",
)


def select(accepted):
    target = RULE["target"]
    completed = [a for a in accepted if a["outcome"] == "completed"]
    unable = [a for a in accepted if a["outcome"] == "unable"]
    n = min(target, max(RULE["lower"], round(len(completed) / RULE["goal"])))
    chosen = completed[: RULE["want_completed"]]
    used = Counter(a["seed"] for a in chosen)
    methods = Counter()
    while len(chosen) < n and unable:
        z = min(
            unable,
            key=lambda x: (
                methods[x["basis"]] > 0,
                used[x["seed"]] > 0,
                x["ratio_before"] >= 0.9,
                not x["natural"],
                used[x["seed"]],
                x["seed"],
                x["fork"],
            ),
        )
        used[z["seed"]] += 1
        methods[z["basis"]] += 1
        chosen.append(z)
        unable.remove(z)
    return chosen


def finalize(original):
    identity = teacher_version()
    cfg = pin(
        "coverage", ["coverage.py"], [RULE, identity, sha(OUT / "chosen/train.json")]
    )
    initial = OUT / "selection" / f"train_{readplan()['config']['start']['train']}"
    items = readplan()["splits"]["train"][:86]
    seeds = {q["seed"]: q for q in items}
    ledger = table(initial / "candidates.csv")
    left = {
        q["id"]
        for q in ledger
        if q["selection"] == "quota_or_source_cap" and q["kind"] == "relative"
    }
    previous = [
        load(OUT / "teacher/train" / q["id"] / "audit.json")
        for q in table(initial / "attempts.csv")
    ]
    pool = [v for v in previous if v["id"] in original["idents"]]
    ensure(len(pool) == original["total"], "missing original")
    used = Counter(x["seed"] for x in pool)
    queue = []
    for item in sorted(items, key=lambda s: (used[s["seed"]], s["seed"])):
        if used[item["seed"]] >= RULE["per_seed"]:
            continue
        q = sorted(
            [
                a
                for a in candidates("train", item)
                if a["id"] in left and a["screen"] is None
            ],
            key=lambda a: a["fork"],
        )
        if q:
            queue.append(q[0])
    queue = queue[: RULE["max_checks"]]
    sealed(
        DIR / "before.json",
        dict(
            identity=cfg,
            rule=RULE,
            pool=original,
            queue=queue,
            initial=sha(initial / "candidates.csv"),
        ),
    )
    extra = []
    seen = {x["state"] for x in pool}
    for c in queue:
        if sum(v["outcome"] == "completed" for v in pool) >= RULE["want_completed"]:
            break
        if (OUT / "STOP").exists():
            raise SystemExit("pause")
        v = branch(identity, c, record("train", seeds[c["seed"]]), folder(c))
        extra.append(v)
        if v["accepted"] and v["state"] not in seen:
            pool.append(v)
            seen.add(v["state"])
        journal(
            "coverage_review", id=v["id"], accepted=v["accepted"], outcome=v["outcome"]
        )
    chosen = select(pool)
    ids = [x["id"] for x in chosen]
    sources = Counter(x["seed"] for x in chosen)
    ensure(
        100 <= len(chosen) <= 150
        and len(sources) >= 50
        and len(ids) == len({x["state"] for x in chosen})
        and max(sources.values()) <= 3,
        "coverage or duplicate",
    )
    info = dict(
        idents=ids,
        source_count=len(sources),
        teacher=identity,
        selection=cfg,
        attempts=len(previous + extra),
        filtered=Counter(k for v in previous + extra for k in v["reasons"]),
        total=len(ids),
        kinds=Counter(q["kind"] for q in chosen),
        outcomes=Counter(q["outcome"] for q in chosen),
    )
    sealed(DIR / "train.json", info)
    csvout(
        DIR / "ledger.csv",
        [
            dict(
                x,
                final="selected"
                if x["id"] in ids
                else "physical_or_evidence"
                if not x["accepted"]
                else "verified_reserve",
            )
            for x in previous + extra
        ],
    )
    journal("coverage", **{k: v for k, v in info.items() if k != "idents"})
    return info
