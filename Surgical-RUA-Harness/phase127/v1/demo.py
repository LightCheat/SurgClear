"""Small repeatable exercises for the CPU-only queue."""
import hashlib
from copy import deepcopy
from pathlib import Path

from .contracts import SCHEMA_VERSION, dumps, read_bytes, safe_path, write_new
from .offline import folder


def exercise(root):
    from .queue_sim import lock_probe, run_demo
    jobs = [dict(id=name, deps=deps, kind="calc", scene="sample", input="fixed",
                 code="v1", model="mock", config={"scale": 2}, seed=i)
            for i, (name, deps) in enumerate([("a", []), ("b", []), ("c", ["a", "b"])])]
    checks = {}
    outcomes = {}

    def run(directory, tag, tasks=jobs, fault=None):
        outcome = run_demo(directory, tasks, fault)
        outcomes[tag] = outcome
        return outcome

    # The fixture is a fake sentinel inside this fresh demo, never a production lock.
    sentinel = write_new(root, "sentinel.txt", "offline only\n")
    fingerprint = identity(sentinel)
    lock = lock_probe(folder(root, "probe"))
    checks["lock"] = lock["blocked"] and lock["reacquired"] and lock["child_exit"] == 0
    ordered = folder(root, "ordered")
    first = run(ordered, "first")
    ref = first["results"]
    checks["success"] = len(ref) == len(jobs) and set(first["status"].values()) == {"success"}
    again = run(ordered, "repeat")
    checks["idempotent"] = (again["attempts"] == first["attempts"] and
                            again["results"] == ref and set(again["hits"]) == set(ref))
    alternate = run(folder(root, "alternate"), "alternate", [jobs[1], jobs[0], jobs[2]])
    checks["same_results"] = alternate["results"] == ref and first["order"] != alternate["order"]
    for when in ("before", "during", "after", "fail"):
        path = folder(root, when)
        interrupted = run(path, when, fault={"id": "b", "when": when})
        if when == "fail":
            checks["blocked"] = (interrupted["status"]["b"] == "failed"
                                 and interrupted["status"]["c"] == "blocked"
                                 and interrupted["attempts"]["b"] == 2)
            continue
        resumed = run(path, when+"_resume")
        checks[when] = (interrupted["status"]["b"] == "interrupted"
                        and resumed["results"] == ref and "a" in resumed["hits"]
                        and ("b" in resumed["hits"]) == (when == "after")
                        and resumed["attempts"]["b"] == (1 if when == "after" else 2))
    for key, changed in [("config", {"scale": 3}), ("input", "different")]:
        path = folder(root, key)
        original = run(path, key+"_base")
        mutated = deepcopy(jobs)
        mutated[0][key] = changed
        update = run(path, key+"_change", mutated)
        checks[key+"_and_dependency"] = (
            set(update["hits"]) == {"b"}
            and all(original["keys"][i] != update["keys"][i] for i in ("a", "c")))
    # Corrupt only the freshly generated mock file after verifying its directory.
    damaged = folder(root, "damage")
    intact = run(damaged, "intact")
    p = Path(intact["paths"]["a"])
    if not p.is_relative_to(damaged) or ".." in p.parts:
        raise ValueError("mock result outside demo")
    p = safe_path(p.parent, p.name)
    read_bytes(p)
    import os
    with open(os.open(p, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW), "wb") as f:
        f.write(b"INTENTIONAL DAMAGE\n")
    observed = run(damaged, "damaged")
    checks["damaged"] = (observed["status"]["a"] == "failed" and bool(observed["issues"])
                         and "a" not in observed["hits"] and read_bytes(p) == b"INTENTIONAL DAMAGE\n")
    checks["sentinel"] = fingerprint == identity(sentinel)
    write_new(root, "outcomes.json", dumps(outcomes))
    return dict(schema_version=SCHEMA_VERSION, origin="模拟任务与虚拟时钟，真实 CPU 文件锁竞争",
                evidence=str(root), checks=checks, verified=all(checks.values()), lock=lock,
                sentinel=fingerprint, order=first["order"], alternate=alternate["order"],
                damage_diagnostics=observed["issues"])


def identity(path):
    digest = hashlib.sha256(read_bytes(path)).hexdigest()
    info = path.lstat()
    return dict(sha256=digest, size=info.st_size, inode=info.st_ino, mtime_ns=info.st_mtime_ns,
                mode=info.st_mode, ctime_ns=info.st_ctime_ns)
