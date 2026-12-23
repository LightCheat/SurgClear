"""Reconcile all new episodes, raw evidence, historical identity and offline report."""

import csv
import re
import time
import fcntl
from datetime import datetime, timezone
from .common import OUT, ROOT, HERE, START, load, lines, sha, require, save
from .protocol import verify
from .identity import verify_history
from .queue import tasks, cached, path
from .audit import audit_case
from . import receipt, viewer
from .report import table


def run():
    cfg = verify()
    verify_history()
    result = load(OUT / "summary.json")
    seq = tasks(cfg, load(OUT / "selection.json"))
    rows = cached(cfg, seq)
    require(
        len(rows) == len(seq) == len(result["branch"]) + len(result["fresh"]) - 16,
        "coverage",
    )
    commits = [e for e in lines(OUT / "events.jsonl") if e["event"] == "committed"]
    require([tuple(e["task"]) for e in commits] == seq, "duplicate or missing task")
    scan = receipt.scan()
    require(
        not scan["waiting_for_D"] and scan["checked"] + scan["cached"] == len(seq),
        "processor",
    )
    audit_rows = []
    for t in seq:
        stage, g, n = t
        r = rows[t]
        p = path(t)
        audit = audit_case(p, g, r["k"])
        require(
            audit == load(p / "audit.json") and audit["strict"] == r["strict"],
            "review drift",
        )
        doc = OUT / f"agent2/receipts/{stage}_{g}_{n}.json"
        a = load(doc)
        require(
            a["verified"]
            and a["rounds"] == r["rounds"]
            and a["generated"] == r["suffix_rounds"],
            "input billing",
        )
        require(a["max_tokens"] <= 3876 and a["frames"] == audit["frames"], "frames")
        require(sha(p / "complete.json") == a["key"]["complete"], "changed episode")
        audit_rows.append(
            dict(
                stage=stage,
                group=g,
                seed=n,
                receipt=str(doc.relative_to(OUT)),
                sha=sha(doc),
                executed=audit["executed"],
                **{
                    k: a[k]
                    for k in (
                        "rounds",
                        "generated",
                        "frames",
                        "comparison_prefix",
                        "cropped",
                        "max_tokens",
                        "verified",
                        "seconds",
                    )
                },
            )
        )
    table("input_audit.csv", audit_rows)
    progress = load(OUT / "progress.json")
    require(
        progress["stage"] == "verified" and progress["committed"] == len(seq),
        "unfinished",
    )
    for target in (OUT / "queue.lock", ROOT / "outputs/training/gpu.lock"):
        with target.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
    with (OUT / "pairs.csv").open(encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))
    require(
        len(pairs)
        == len({(r["stage"], r["seed"], r["before"], r["after"]) for r in pairs})
        == 48 + 12 * len(result["comparisons"]["fresh"]),
        "pair count",
    )
    tests = (OUT / "tests.log").read_text()
    require(tests.rstrip().endswith("OK"), "failed or skipped tests")
    count = int(re.search(r"Ran (\d+) tests", tests)[1])
    require(count == tests.count(" ... ok"), "unrun tests")
    extras = {
        str(p.relative_to(HERE)): sha(p)
        for p in [
            *HERE.glob("*.py"),
            *HERE.glob("*.js"),
            *HERE.glob("*.css"),
            *HERE.glob("*.html"),
            *HERE.glob("*.sh"),
            *(HERE / "tests").glob("test*.py"),
        ]
    }
    save(
        OUT / "manifest.json",
        dict(
            protocol=cfg["digest"],
            code=extras,
            dispatch=load(OUT / "dispatch.json"),
            hashes={
                f: sha(OUT / f)
                for f in (
                    "summary.json",
                    "selection.json",
                    "triggers.csv",
                    "index.csv",
                    "input_audit.csv",
                    "cases.json",
                    "tests.log",
                    "pairs.csv",
                    "PHASE12_8_1.md",
                )
            },
        ),
    )
    links = re.findall(r"\]\(([^)]+)\)", (OUT / "PHASE12_8_1.md").read_text())
    require(
        all((OUT / l).exists() or l == "acceptance.json" for l in links), "report links"
    )
    data = dict(
        verified=True,
        prior=True,
        old_reused=16,
        untriggered_not_scored=14,
        new_branches=32,
        new_fresh=len(seq) - 32,
        paired_rows=len(pairs),
        physical_replays=len(seq),
        same_guard=True,
        accepted_collisions=sum(r["collision"] for r in rows.values()),
        tests_passed=count,
        failed=0,
        skipped=0,
        complete=len(seq),
        pending=0,
        locks_available=True,
        counts={
            k: sum(r[k] for r in audit_rows)
            for k in ("rounds", "generated", "executed", "frames", "cropped")
        },
        max_input=max(r["max_tokens"] for r in audit_rows),
        manifest=sha(OUT / "manifest.json"),
        links=len(links),
    )
    dest = OUT / "acceptance.json"
    if not dest.exists():
        save(dest, data)
    else:
        dest = OUT / f"review_{time.time_ns()}.json"
    data["viewer"] = viewer.build(result)
    data["accepted_utc"] = datetime.now(timezone.utc).isoformat()
    data["total_wall_s"] = time.time() - START
    save(dest, data)
    print(dest, data)


if __name__ == "__main__":
    run()
