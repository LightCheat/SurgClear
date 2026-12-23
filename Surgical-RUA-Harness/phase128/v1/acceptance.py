"""Read-only acceptance of the delivered comparison; keep the first receipt."""

import csv
from datetime import datetime, timezone
import fcntl
import re
import time
from .common import HERE, OUT, ROOT, RUN, SEEDS, START, SWITCH, load, require, save, sha


def inspect():
    progress = load(OUT / "progress.json")
    gate = load(OUT / "acceptance/30.json")
    old = load(OUT / "review/endpoints.json")
    summary = load(OUT / "summary.json")
    delivery = load(OUT / "delivery.json")
    require(
        gate["verified"] and gate["same_guard"] and gate["seeds"] == list(SEEDS), "gate"
    )
    require(progress["stage"] == "verified" and not (OUT / "STOP").exists(), "queue")
    require(
        not any(progress[k] for k in ("active", "inflight", "pending", "errors")),
        "unfinished",
    )
    require(
        progress["completed"] == 150
        and progress["new_committed"] == 120
        and progress["reused"] == 30,
        "coverage",
    )
    require(
        delivery["final"] and delivery["metrics"] == sha(OUT / "scenes.csv"),
        "report digest",
    )
    require(
        delivery["no_collision"]
        and old["verified"]
        and old["strict"] == gate["groups"],
        "score",
    )
    require(
        delivery["raw_replayed"] == old["calls"]
        and delivery["report"]["cases"] == old["total"] == 150,
        "page",
    )
    counts = {}
    for file in ("index", "scenes", "pairs", "composites"):
        with (OUT / (file + ".csv")).open(encoding="utf-8-sig") as f:
            items = list(csv.DictReader(f))
        counts[file] = len(items)
        if file in ("index", "scenes"):
            require(
                {(r["group"], int(r["seed"])) for r in items}
                == {(g, n) for g in SWITCH for n in SEEDS}
                and len(items) == 150,
                file,
            )
        if file == "index":
            for r in items:
                path = ROOT / r["folder"]
                require(
                    r["verified"] == r["same_guard"] == "True"
                    and sha(path / "complete.json") == r["marker"]
                    and sha(path / "replay.json") == r["replay"],
                    "replay " + r["folder"],
                )
        if file == "pairs":
            require(
                {(r["before"], r["after"], int(r["seed"])) for r in items}
                == {("A", g, n) for g in "BCDE" for n in SEEDS}
                and len(items) == 120,
                file,
            )
    require(counts["composites"] == delivery["combos"], "combos")
    for g in "BCDE":
        stats = summary["paired"][g + "_A"]
        require(
            stats["n"]
            == 30
            == sum(stats[k] for k in ("both", "neither", "lost", "gained")),
            "paired cells",
        )
    test = OUT / "final_tests.log"
    text = test.read_text()
    require(
        text.rstrip().endswith("OK")
        and "Ran 57 tests" in text
        and text.count(" ... ok") == 57,
        "regression",
    )
    require(load(OUT / "paused.json")["new_committed"] == 106, "pause")
    for target in ("queue.lock", ROOT / "outputs/training/gpu.lock"):
        with (OUT / target).open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
    links = 0
    for doc in (OUT / "PHASE12_8.md", HERE / "PHASE12_8.md"):
        for url in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            path = (doc.parent / url.split("#")[0]).resolve()
            require(
                path == OUT / "review/final.json" or path.exists(), f"missing {url}"
            )
            links += 1
    page = OUT / "viewer"
    data = (page / "data.js").read_text()
    for filename in ("app.js", "index.html", "style.css"):
        require(sha(HERE / filename) == sha(page / filename), filename)
    require(
        "window.ruaData=" in data and "findings" in (page / "index.html").read_text(),
        "page source",
    )
    sources = (
        list(HERE.glob("*.py"))
        + list((HERE / "tests").glob("*.py"))
        + [
            HERE / f
            for f in ("style.css", "index.html", "app.js", "run.sh", "PHASE12_8.md")
        ]
    )
    checksums = {str(p.relative_to(HERE)): sha(p) for p in sorted(sources)}
    now = time.time()
    return dict(
        run=RUN,
        verified=True,
        completed_utc=datetime.fromtimestamp(now, timezone.utc).isoformat(),
        start_utc=datetime.fromtimestamp(START, timezone.utc).isoformat(),
        elapsed_to_trajectories_s=summary["runtime"]["elapsed_s"],
        elapsed_to_acceptance_s=now - START,
        review_s=now - summary["runtime"]["completed_utc_s"],
        coverage=counts,
        strict=old["strict"],
        prior_scores_agree=True,
        model_decisions=old["rounds"],
        replayed_calls=old["calls"],
        rgb=old["frames"],
        same_guard=True,
        accepted_collisions=0,
        pending=0,
        inflight=0,
        errors=0,
        queue_and_gpu_locks_released=True,
        paused_and_resumed=True,
        tests=dict(passed=57, failed=0, skipped=0, log=sha(test)),
        links_checked=links,
        files={
            f: sha(OUT / f)
            for f in (
                "summary.json",
                "scenes.csv",
                "pairs.csv",
                "index.csv",
                "review/endpoints.json",
                "agent_timeline.json",
                "viewer/index.html",
                "PHASE12_8.md",
            )
        },
        source_sha256=checksums,
    )


if __name__ == "__main__":
    result = inspect()
    dest = OUT / "review/final.json"
    if dest.exists():
        dest = dest.with_name("verification_" + str(time.time_ns()) + ".json")
    save(dest, result)
    print(dest)
    print({k: v for k, v in result.items() if k not in ("files", "source_sha256")})
