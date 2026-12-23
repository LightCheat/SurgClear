"""Stratified split before generating any counterfactual or SFT examples."""

import hashlib
import random
from collections import Counter
from itertools import combinations

from PIL import Image

from trajectory_collection.trajectory_schema import dump, load, rows

from .batch import fingerprint, similar
from .collect import QUOTAS
from .quality import CONFIG
from .safety import EX, ROOT


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pixels(p):
    with Image.open(p) as rgb:
        return hashlib.sha256(rgb.convert("RGB").tobytes()).hexdigest()


def assign(records, seed):
    rng = random.Random(seed)
    for kind, n in QUOTAS.items():
        cohort = sorted(
            [e for e in records if e["category"] == kind],
            key=lambda e: (e["operations"], e["calls"], e["seed"]),
        )
        if len(cohort) != n:
            raise ValueError(kind)
        # One validation episode in each ordered stratum of five.
        for i in range(0, n, 5):
            val = rng.randrange(i, i + 5)
            for j in range(i, i + 5):
                cohort[j]["split"] = "validation" if j == val else "train"


def prepare():
    cfg = load(CONFIG)
    sources = load(EX / "reports/independent.json")["episodes"]
    by_seed = {x["seed"]: x["name"] for x in sources if x["ok"]}
    if len(by_seed) != 100:
        raise ValueError("second replay not complete")
    legacy = ROOT / "expert_dataset"
    old = [
        legacy / e["episode_id"]
        for e in load(legacy / "dataset_index.json")["episodes"]
        if e["eligible"]
    ]
    old_rgb = {pixels(p) for d in old for p in (d / "rgb").glob("*.png")}
    old_rgb.update(pixels(p) for p in (ROOT / "sft_dataset/images").glob("*.png"))
    old_cmd = {
        hashlib.sha256(
            str([r["tool_call"] for r in rows(d / "trajectory.jsonl")]).encode()
        ).hexdigest()
        for d in old
    }
    records = []
    used = set()
    for seed, name in sorted(by_seed.items()):
        if not 310000 <= seed < 400000 or name != f"episode_{seed}":
            raise ValueError(name)
        folder = EX / "accepted" / name
        q = load(folder / "quality.json")
        if q["seed"] != seed or not q["passed"] or not q["replayed"]:
            raise ValueError(name)
        images = [
            dict(filename=p.name, sha256=sha(p), pixels=pixels(p))
            for p in sorted((folder / "rgb").glob("*.png"))
        ]
        if used & {p["pixels"] for p in images}:
            raise ValueError("identical frames across episodes")
        used.update(p["pixels"] for p in images)
        records.append(
            dict(
                seed=seed,
                episode=name,
                category=q["category"],
                calls=q["calls"],
                operations=len(q["intakes"]),
                trajectory=sha(folder / "trajectory.jsonl"),
                commands=q["trace_hash"],
                scenario=sha(folder / "scenario.yaml"),
                images=images,
            )
        )
    commands = {e["commands"] for e in records}
    if len(commands) != 100 or commands & old_cmd or used & old_rgb:
        raise ValueError("duplicate commands or old images")
    positions = {k: fingerprint(EX / "accepted" / v) for k, v in by_seed.items()}
    nearest = min(
        (similar(positions[a], positions[b]), a, b) for a, b in combinations(positions, 2)
    )
    if nearest[0] < cfg["near_scene_rms_m"]:
        raise ValueError("scene too similar")
    assign(records, cfg["split_seed"])
    result = dict(
        seed=cfg["split_seed"],
        episodes=records,
        counts=Counter(e["split"] for e in records),
        closest_pair_m=nearest,
        old_images_checked=len(old_rgb),
        overlapping_images=0,
        old_commands=0,
        duplicate_trajectories=0,
    )
    dump(EX / "manifests/split.json", result)
    print(result["counts"], nearest)
    return result


if __name__ == "__main__":
    prepare()
