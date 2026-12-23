"""Freeze a public geometry-only screen without opening reserved partitions."""

from collections import Counter
import numpy as np
from .common import ROOT, OUT, V6, load, once, require, sha, sig


def freeze():
    from closed_loop.protocol import EX, DATA, robot, reset, CHECKPOINT, TISSUE
    from training.phase12r.collect import scene
    from training.phase12r.batch import similar

    prior = {}
    counts = Counter()
    used = set()

    def add(cfg, src):
        n = cfg["seed"]
        used.add(n)
        prior[n] = np.array([p["position"] for p in cfg["pools"]])
        counts[src] += 1

    for x in load(ROOT / "expert_dataset/dataset_index.json")["episodes"]:
        add(
            load(ROOT / "expert_dataset" / x["episode_id"] / "scenario.yaml"),
            "expert_v0",
        )
    jobs = load(EX / "manifests/jobs.json")["jobs"]
    missing = []
    for n, kind, _ in jobs:
        used.add(n)
        for stage in ("accepted", "rejected", "staging"):
            p = EX / stage / f"episode_{n}/scenario.yaml"
            if p.exists():
                add(load(p), "12r_" + stage)
                break
        else:
            missing.append(n)
    for x in load(DATA / "split_manifest.json")["episodes"]:
        require(x["seed"] in prior, "missing 12R")
    for part in ("main", "debug"):
        for s in load(ROOT / f"outputs/closed_loop/v0_02/{part}.json")["scenarios"]:
            add(s["scene"], "12.4.4/12.5_" + part)
    prev = load(V6 / "protocol.json")
    for part in ("train", "validation", "new"):
        for s in prev["splits"][part]:
            add(load(V6 / f"scenes/{part}/{s['seed']}.json"), "12.6_" + part)
    used.update(x["seed"] for x in prev["excluded"])
    kinds = ("single", "double", "triple", "contrast", "edge", "residual")
    all_prior = {str(n): p.tolist() for n, p in prior.items()}
    once(OUT / "excluded_geometry.json", all_prior)
    c = robot()
    records = {}
    exclusions = []
    selected = []
    seed = 12810000
    while len(records) < 12:
        n = seed
        seed += 1
        kind = kinds[len(records) % 6]
        if n in used:
            exclusions.append(dict(seed=n, category=kind, reason="seed"))
            continue
        cfg = scene(c, n, kind)
        xyz = np.array([p["position"] for p in cfg["pools"]])
        gap, match = min(
            (similar(xyz, a), s) for s, a in prior.items() if len(a) == len(xyz)
        )
        meta = dict(seed=n, category=kind, nearest_m=gap, near_seed=match)
        if gap < 0.002:
            exclusions.append(dict(**meta, reason="RMS <2mm"))
            continue
        item = dict(seed=n, scene=cfg, initial=reset(robot(), cfg))
        selected.append(dict(**meta, sha256=sig(item)))
        records[str(n)] = item
        prior[n] = xyz
    obj = dict(
        records=records,
        selected=selected,
        excluded=exclusions,
        history_counts=counts,
        excluded_seeds=sorted(used),
        missing_job_geometry=missing,
        prior_geometry_sha=sha(OUT / "excluded_geometry.json"),
        note="12.8 与 12.6 new 相同。未打开封存集。范围外或没有几何记录的场景无法做几何排重。",
        camera_source=sha(ROOT / "closed_loop/rollout.py"),
        vision=sha(CHECKPOINT),
        tissue=str(TISSUE),
    )
    once(OUT / "scenes.json", obj)
    print(counts, len(missing), selected, len(exclusions))


if __name__ == "__main__":
    freeze()
