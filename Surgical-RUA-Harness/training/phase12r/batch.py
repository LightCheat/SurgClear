"""Quota-driven, deterministic, resumable promotion. One folder per seed."""

import shutil
import time
from collections import Counter, deque
from itertools import permutations

import numpy as np

from trajectory_collection.trajectory_schema import dump, load

from . import collect
from .collect import BASE, PILOT, QUOTAS
from .quality import CONFIG, assess
from .safety import EX, HERE, OUT


def process(job):
    seed, kind, was_pilot = job
    name = f"episode_{seed}"
    f = EX / "staging" / name
    if not was_pilot:
        collect.acquire((seed, kind, False))
    quality = assess(f, require_replay=was_pilot)
    if quality["passed"] and not was_pilot:
        if not (f / "replay.json").exists():
            collect.session.verify(f)
        quality = assess(f)
    return quality


def fingerprint(folder):
    return np.array([p["position"] for p in load(folder / "scenario.yaml")["pools"]])


def similar(x, y):
    if len(x) != len(y):
        return float("inf")
    return min(float(np.sqrt(np.mean(np.sum((x - yp) ** 2, axis=1)))) for yp in permutations(y))


def run():
    if not CONFIG.exists():
        shutil.copy(HERE / "limits.json", CONFIG)
    if load(CONFIG) != load(HERE / "limits.json"):
        raise ValueError("frozen quality thresholds changed")
    if not (EX / "manifests/pilot.json").exists():
        collect.pilot()
    pilot = load(EX / "manifests/pilot.json")
    if not all(r["passed"] for r in load(OUT / "fixtures.json")) or len(pilot["entries"]) != len(
        PILOT
    ):
        raise ValueError("check pilot and detector fixtures")
    manifest = EX / "manifests/jobs.json"
    runlog = (
        load(manifest)
        if manifest.exists()
        else dict(start=time.time(), jobs=[[BASE + i, k, True] for i, k in enumerate(PILOT)])
    )
    jobs = runlog["jobs"]
    done = {}
    counts = Counter()
    grids = []
    hashes = set()
    for kind in ["accepted", "rejected"]:
        for file in sorted((EX / kind).glob("episode_??????/quality.json")):
            q = load(file)
            done[q["seed"]] = q
            if kind == "accepted":
                if not q["passed"] or not q["replayed"]:
                    raise ValueError(file)
                grids.append(fingerprint(file.parent))
                hashes.add(q["trace_hash"])
                counts[q["category"]] += 1

    def promote(q):
        seed = q["seed"]
        f = EX / "staging" / f"episode_{seed}"
        if q["passed"]:
            x = fingerprint(f)
            if q["trace_hash"] in hashes or any(
                similar(x, y) < load(CONFIG)["near_scene_rms_m"] for y in grids
            ):
                q.update(passed=False, exclusions=["near_duplicate"])
                dump(f / "quality.json", q)
            else:
                hashes.add(q["trace_hash"])
                grids.append(x)
                counts[q["category"]] += 1
        f.rename(EX / ("accepted" if q["passed"] else "rejected") / f.name)
        done[seed] = q
        dump(
            EX / "manifests/progress.json",
            dict(
                counts=counts,
                attempts=len(done),
                accepted=sum(counts.values()),
                updated=time.time(),
            ),
        )
        print(
            len(done),
            sum(counts.values()),
            seed,
            q["category"],
            round(q["ratio"], 5),
            q["exclusions"],
            flush=True,
        )

    for job in jobs[: len(PILOT)]:
        if job[0] not in done:
            promote(process(job))
    if not (EX / "reports/pilot.json").exists():
        for j in pilot["entries"]:
            f = (
                EX
                / ("accepted" if done[j["seed"]]["passed"] else "rejected")
                / f"episode_{j['seed']}"
            )
            j.update(
                passed=done[j["seed"]]["passed"],
                exclusions=done[j["seed"]]["exclusions"],
                bytes=sum(p.stat().st_size for p in f.rglob("*") if p.is_file()),
                verification=load(f / "replay.json"),
            )
        dump(EX / "reports/pilot.json", pilot)
    remaining = deque(j for j in jobs if j[0] not in done)
    active = deque()
    with collect.pool(5) as executor:
        while sum(counts.values()) < sum(QUOTAS.values()):
            while len(active) < 10:
                if remaining:
                    job = remaining.popleft()
                else:
                    busy = Counter(j[1] for j, _ in active)
                    needed = {k: n - counts[k] - busy[k] for k, n in QUOTAS.items()}
                    if max(needed.values()) <= 0:
                        break
                    key = max(needed, key=lambda k: needed[k] / QUOTAS[k])
                    job = [311000 + len(jobs) - len(PILOT), key, False]
                    runlog.pop("end", None)
                    jobs.append(job)
                    dump(manifest, runlog)
                active.append((job, executor.submit(process, job)))
            job, future = active.popleft()
            promote(future.result())
    if counts != QUOTAS:
        raise ValueError(counts)
    if (
        len(runlog["jobs"]) != runlog.get("completed_jobs", len(runlog["jobs"]))
        or "end" not in runlog
    ):
        runlog.update(end=time.time(), completed_jobs=len(runlog["jobs"]))
    dump(manifest, runlog)


if __name__ == "__main__":
    run()
