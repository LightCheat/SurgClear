"""Constants, provenance, shared read-only IO."""

import csv
import io
import json
from pathlib import Path

from closed_loop.__main__ import check_cache, reconcile
from closed_loop.protocol import (
    LIMITS,
    ROOT,
    ensure,
    load,
    recipe,
    verify,
)
from closed_loop.protocol import OUT as OLD
from closed_loop.protocol import sealed as sealed
from closed_loop.protocol import sha as sha
from closed_loop.protocol import signature as signature
from trajectory_collection.trajectory_schema import rows

DIR = Path(__file__).parent
OUT = ROOT / "outputs/phase12_5/v1"
MODELS = ("epoch_2", "epoch_3")
ARMS = ("A", "F", "T", "FT")
TASK = (DIR / "task.txt").read_text().strip()
RULES = dict(
    position_mm=0.5,
    angle_deg=0.5,
    progress_m=LIMITS["motion_gt_m"],
    gain_ml=LIMITS["effective_gt_ml"],
    samples=20000,
    seed=12500,
    early_rounds=6,
    geometry="World TCP, endpoint norm <=0.5 mm and sign-invariant wxyz angular distance <=0.5 degrees; speed irrelevant.",
    exact="Same tool and numerically equal argument dictionary.",
    repeat="Repeated preflight rejection matching any prior rejection since actual motion/time/level/pump/new view or new localization evidence. Reads and duplicates preserve memory.",
    longest="Longest chain of identical-within-tolerance consecutive rejected requests without progress, including first, ignoring reads.",
    approach="successful ordinary downward displacement >1 mm after first reaching 90%; downward request counted separately",
    protection="controller codes per v0_02 excluding check_motion_status echoes; motion repeats exclude wait/retreat and failed execution",
    strict="v0_02 physical success plus last-pump recheck, voluntary off, accepted retreat and accepted completed. unable never credited for autonomous success.",
    paired="by seed within epoch; risk difference, paired bootstrap 95% and exact discordant two-sided test. Common-success subset uses strict completion.",
    rate="repeat count per episode including zeros; protection and exposed recovery reported separately",
    feedback="public failed motion only. Keep until elapsed time, new frame, new target evidence, pump or level change. At most one displayed record.",
    branch="chronological through first clearance rejection including its reply; full original loop, symmetric residual budget; suffix generated only",
    debug_seed=12444000,
)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        ensure(path.read_text() == text, f"would overwrite {path}")
    else:
        with path.open("x", encoding="utf8", newline="") as f:
            f.write(text)


def csvout(path, records):
    data = list(records)
    stream = io.StringIO()
    table = csv.DictWriter(
        stream,
        fieldnames=list(dict.fromkeys(k for row in data for k in row)),
        lineterminator="\n",
    )
    table.writeheader()
    for row in data:
        table.writerow(
            {
                k: json.dumps(
                    v, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
                if isinstance(v, (dict, list))
                else v
                for k, v in row.items()
            }
        )
    write(path, "\ufeff" + stream.getvalue())


def old_path(model, seed, stage="main"):
    return OLD / stage / model / str(seed)


def check_original():
    r = recipe()
    m, d = verify("main", r), verify("debug", r)
    ensure(
        [s["seed"] for s in m["scenarios"]] == list(range(12444200, 12444220)),
        "wrong development set",
    )
    for run, models in ((m, MODELS), (d, MODELS[:1])):
        for model in models:
            for row in run["scenarios"]:
                folder = old_path(model, row["seed"], run["stage"])
                ensure(check_cache(run, model, row, folder), "baseline cache")
                reconcile(folder, model, row, run)
    return m, d


def raw(path):
    return list(rows(path / "interactions.jsonl"))


def trim_id(m):
    return {k: m[k] for k in ("seed", "group")}


def scenarios(stage="main"):
    return {s["seed"]: s for s in load(OLD / (stage + ".json"))["scenarios"]}


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
