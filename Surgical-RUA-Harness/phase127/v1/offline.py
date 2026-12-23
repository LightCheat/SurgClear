"""Frozen input contract, publication and independent historical cross-check."""
import csv
import hashlib
import io
import json
import math
import secrets
import shutil
from datetime import datetime, timezone
from itertools import product

from .contracts import (H, NAMES, SCHEMA_VERSION, directories, dumps, parse_events,
                        read_bytes, run_path, safe_path, write_new)

SOURCE = "outputs/phase12_5/v1"
MODELS = ("epoch_2", "epoch_3")
ARMS = ("F", "T", "FT")


def utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def plan():
    # PHASE12_5.md §主批 and phase125/runner.py:144–149, not inferred from completions.
    return [dict(stage="main", group=m+"/"+a, split="main", task_id=str(n))
            for m, a, n in product(MODELS, ARMS, range(12444200, 12444220))]


def describe(name, data):
    return dict(path=f"{SOURCE}/{name}", bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest())


def resources():
    with open("/proc/meminfo", encoding="ascii") as f:
        mem = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))
    disk = shutil.disk_usage(H).free
    if mem < 4*1024**2 or disk < 10*1024**3:
        raise ValueError("低于内存或磁盘预算，停止新增运行")
    return dict(mem_available_kib=mem, disk_free_bytes=disk)


def snapshot():
    start = utc()
    info = resources()
    rid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + secrets.token_hex(4)
    run = run_path(rid, create=True)
    (run/"tmp").mkdir(mode=0o700)
    (run/"inputs").mkdir(mode=0o700)
    files, errors = [], []
    for name in NAMES:
        try:
            data = read_bytes(H/SOURCE/name)
            write_new(run/"inputs", name, data)
            files.append(describe(name, data))
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    manifest = dict(schema_version=SCHEMA_VERSION, version="v1", run_id=rid,
                    start_utc=start, preflight=info, files=files, errors=errors)
    write_new(run, "manifest.json", dumps(manifest))
    return manifest


def read_json(path):
    data = json.loads(read_bytes(path))
    dumps(data)  # Reject non-finite JSON numbers even when parsed as floats.
    return data


def copies(run):
    meta = read_json(run/"manifest.json")
    if meta["run_id"] != run.name or meta["schema_version"] != SCHEMA_VERSION or meta["errors"]:
        raise ValueError("输入清单异常")
    raw = {name: read_bytes(run/"inputs"/name) for name in NAMES}
    if [describe(k, v) for k, v in raw.items()] != meta["files"]:
        raise ValueError("输入副本与清单不符")
    return raw


def load_events(raw):
    return parse_events(raw["events.jsonl"].decode("utf-8-sig"))


def history(run):
    from .perf import analyze
    raw = copies(run)
    events, bad_lines = load_events(raw)
    def records(name):
        return list(csv.DictReader(io.StringIO(raw[name].decode("utf-8-sig"), newline="")))
    rows = records("scenes.csv")
    context = records("context_cost.csv")
    marker = json.loads(raw["main_done.json"])
    result = analyze(rows, events, context)
    main = [e for e in events if e.get("stage") == "main"]
    done = [e for e in main if e["event"] == "done"]
    new = [row for row in rows if row["arm"] in ARMS]
    expected = {(p["group"], p["task_id"]) for p in plan()}
    def key(r):
        return r["model"]+"/"+r["arm"], str(r["seed"])
    def matches(items, keys=expected):
        return len(items) == len(keys) and {key(r) for r in items} == keys
    baseline = {(m+"/A", seed) for m in MODELS for _, seed in expected}
    checks = dict(
        marker=marker.get("verified") == len(expected) == result["new"]["count"],
        freeze=[e.get("fingerprint") for e in events
                if e["event"] == "frozen" and e.get("stage") == "freeze"] == [marker.get("freeze")]
               and bool(marker.get("freeze")),
        starts=matches([e for e in main if e["event"] == "start_case"]),
        completions=matches(done), new=matches(new),
        all_scenes=matches(rows, expected | baseline), context=matches(context),
        totals=all([e.get("total") for e in main if e["event"] == k] == [len(expected)]
                   for k in ("start", "complete")),
        parsed=not bad_lines, no_anomalies=not result["issues"])
    # Second calculation directly from the verified copy. No prior aggregates used.
    try:
        sums = {k: math.fsum(float(r[k]) for r in new) for k in ("wall_s", "inference_s")}
        sums["replay_s"] = math.fsum(float(e["replay_s"]) for e in done)
        sums["inference_ratio"] = sums["inference_s"] / sums["wall_s"]
        checks["independent_sums"] = all(math.isclose(result["new"][k], v)
                                         for k, v in sums.items())
    except (ValueError, KeyError, TypeError, ArithmeticError):
        checks["independent_sums"] = False
    result.update(checks=checks, verified=all(checks.values()), parse_issues=bad_lines,
                  origin="12.5 历史副本", model_ready_s=sum(
                      e["seconds"] for e in main if e["event"] == "model_ready"))
    return result


def synthetic():
    """No connection to any running service. Times and identifiers are illustrative."""
    tasks = [dict(stage="dev", group=g, split=s, task_id=str(n))
             for g, s, n in (("B0", "old", 1), ("B0", "new", 1), ("B0", "new", 2),
                             ("B1", "old", 1), ("B1", "new", 2))]
    def case(t, kind, i, attempt=1):
        p = tasks[i]
        return dict(utc_s=t, event=kind, group=p["group"], split=p["split"],
                    n=int(p["task_id"]), attempt=attempt, index=i+1)
    events = [case(0, "cache_hit", 0), case(1, "dev_start", 1),
              dict(event="independent_load", utc_s=2, group="B0", phase="dev"),
              case(4, "dev_done", 1), case(4, "dev_done", 1), case(5, "dev_start", 2),
              dict(event="release_after_commit", utc_s=7, task="dev", args=["B0"]),
              case(8, "commit", 2), dict(event="panel_complete", utc_s=9, task="dev", group="B0"),
              case(10, "dev_start", 3), case(11, "failed", 3), case(12, "dev_start", 3, 2),
              dict(event="release_after_commit", utc_s=13, task="dev", args=["B1"])]
    return events, tasks


def folder(root, name):
    path = safe_path(root, name)
    path.mkdir(mode=0o700)
    return path


def output(run, action, category):
    """Claim a fresh directory. Publish the first invocation at top level as well."""
    base = safe_path(run, category)
    base.mkdir(mode=0o700, exist_ok=True)
    directories(base)
    try:
        return folder(base, action), True
    except FileExistsError:
        return folder(base, action+"-"+secrets.token_hex(4)), False


def publish(run, dest, artifacts, first):
    for name, data in artifacts.items():
        write_new(dest, name, data)
        if first:
            write_new(run, name, data)


def table(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def performance_csv(data):
    rows = []
    def add(scope, label, record):
        rows.append(dict(scope=scope, label=label, **{k: record[k] for k in (
            "count", "wall_s", "inference_s", "inference_ratio", "residual_s", "replay_s",
            "sim_s", "rounds", "calls", "tokens", "generated", "median_wall_s", "p95_wall_s")}))
    for k in ("all", "reuse", "new"):
        add("total", k, data[k])
    for k in ("by_model", "by_arm", "new_by_model", "by_model_arm"):
        for label, record in data[k].items():
            add(k, label, record)
    return table(rows)
