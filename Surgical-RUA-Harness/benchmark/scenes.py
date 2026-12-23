"""Materialized scenes are host inputs only. No expert actions enter policy context."""

import hashlib
import json
from pathlib import Path

from simulation.environment import ROOT
from simulation.static_task import materialize
from trajectory_collection.trajectory_schema import dump, load

VISUAL = ROOT / "expert_dataset"
ORACLE = ROOT / "rua_dataset/oracle"


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def paired(n):
    from collections import Counter

    if not 1 <= n <= 100:
        raise ValueError("首批配对实验支持 1 至 100 个场景")
    tasks = []
    for i in range(1, n + 1):
        key = f"episode_{i:06d}"
        original = load(VISUAL / key / "scenario.yaml")
        if (ORACLE / key / "scenario.yaml").exists() and load(
            ORACLE / key / "scenario.yaml"
        ) != original:
            raise ValueError(f"两组专家场景不匹配 {key}")
        tasks.append((key, original))
    if len(Counter(c["seed"] for _, c in tasks)) != n:
        raise ValueError("重复的种子")
    return tasks


def reserve(path, start=810000, count=100):
    from simulation.control import PiperController

    used = {c["seed"] for _, c in paired(100)}
    new = set(range(start, start + count))
    if used & new or count <= 0:
        raise ValueError("保留集必须独立")
    path = Path(path)
    c = PiperController(seed=0, kind="clean", seconds=75.0)
    manifest = []
    for seed in sorted(new):
        config = materialize(c, seed)
        output = path / f"seed_{seed}.yaml"
        path.mkdir(exist_ok=True, parents=True)
        if output.is_file() and load(output) != config:
            raise FileExistsError(output)
        dump(output, config)
        manifest.append(dict(seed=seed, file=output.name, sha256=signature(config)))
    dump(path / "manifest.json", dict(purpose="held_out_no_rollouts", scenarios=manifest))
    return len(manifest)
