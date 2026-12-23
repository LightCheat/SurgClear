"""Immutable scene ledger and configuration. No access to the sealed split."""

import hashlib
import platform
import shutil
import subprocess
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from benchmark.scenes import signature
from rua_agent.tool_schema import schemas
from simulation.environment import ROOT, SIM
from simulation.static_task import initialize
from training.offline.protocol import MODELS, V0, ensure
from training.offline.protocol import OUT as OFFLINE
from training.phase12r.collect import POLICY, Robot, scene
from training.phase12r.safety import CHECKPOINT, EX, LIB, TISSUE
from training.sft.trajectory_converter import START
from training.sft.v0_data import BASE, DATA, MANIFEST, check, config
from trajectory_collection.trajectory_schema import dump, load

OUT = ROOT / "outputs/closed_loop/v0_02"
GROUPS = (*MODELS, "visual")
PILOT = ("single", "double", "edge", "triple", "residual")
KINDS = (
    "single",
    "double",
    "triple",
    "contrast",
    "edge",
    "residual",
    "triple",
    "double",
    "contrast",
    "triple",
    "single",
    "double",
    "triple",
    "contrast",
    "edge",
    "residual",
    "triple",
    "double",
    "single",
    "triple",
)
LIMITS = dict(
    sim_s=75.0,
    rounds=256,
    requests=240,
    invalid=3,
    identical=4,
    max_period=8,
    threshold=0.90,
    balance_lt_ml=1e-8,
    home_tol_m=0.00015,
    effective_gt_ml=1e-10,
    motion_gt_m=1e-6,
    stale_window=6,
    bootstrap=20000,
    pair_rng=12444,
)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sealed(path, obj):
    """Write once under the run lock. Never silently change a previous artifact."""
    if path.exists():
        ensure(
            signature(load(path)) == signature(obj),
            f"existing artifact differs: {path}",
        )
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        dump(path, obj)


def robot():
    return Robot(TISSUE, seed=0, kind="clean", seconds=LIMITS["sim_s"])


def reset(c, cfg):
    import random

    import cv2
    import torch

    n = cfg["seed"]
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(n)
    initialize(c, cfg)
    f = c.scene.film
    ensure(
        not (
            c.d.time
            or c.scene.bleeding
            or f.bleeding
            or c.scene.pump
            or f.sucked_ml
            or f.time
            or c.path_m
            or cfg["transport"]
        )
        and f.pinned
        and c.level == 1.0,
        "invalid initial state",
    )
    return dict(
        config=signature(cfg),
        state=c.get_robot_state(),
        home_z=c.home_z,
        initial_ml=float(f.volume_ml),
        depth_hash=hashlib.sha256(f.depth.tobytes()).hexdigest(),
        qpos=c.d.qpos.tolist(),
        qvel=c.d.qvel.tolist(),
        ctrl=c.d.ctrl.tolist(),
        dt=c.dt,
        pinned=f.pinned,
        bleeding=bool(f.bleeding),
        smoke=False,
    )


def code():
    modules = (
        "closed_loop",
        "rua_agent",
        "surgical_rua_harness",
        "experts",
        "simulation",
        "blood_perception",
        "training/sft",
        "training/offline",
        "training/phase12r",
        "trajectory_collection",
        "benchmark",
    )
    files = [
        p
        for m in modules
        for p in (ROOT / m).rglob("*.py")
        if p.name != "report.py" or m != "closed_loop"
    ]
    files += list(SIM.rglob("*.py")) + [
        LIB,
        ROOT / "training/phase12r/surface.cpp",
        ROOT / "training/sft/configs/sft_v0.yaml",
        ROOT / "rua_agent/prompts/system_prompt.txt",
        EX / "manifests/limits.json",
    ]
    files.extend(p for p in TISSUE.parent.rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT.parent)): sha(p) for p in sorted(files)}


def weights():
    meta = load(OFFLINE / "manifest.json")
    for name, info in MANIFEST["files"].items():
        check(BASE / name, info)
    ensure(meta["base_revision"] == MANIFEST["revision"], "base revision")
    adapters = {}
    for i, key in enumerate((*MODELS[1:], "best"), 1):
        p = V0 / key
        value = sha(p / "adapter_model.safetensors")
        expected = "epoch_1" if key == "best" else key
        ensure(
            meta["adapters"][expected] == value
            and load(p / "source.json")["step"] == 1100 * (1 if i == 4 else i),
            "adapter " + key,
        )
        ensure(
            sha(p / "adapter_config.json")
            == load(p / "sha256.json")["adapter_config.json"],
            "adapter config",
        )
        adapters[key] = dict(
            sha256=value,
            config=sha(p / "adapter_config.json"),
            source=load(p / "source.json"),
        )
    return dict(
        base=str(BASE),
        manifest=MANIFEST,
        adapters=adapters,
        adapter_root=str(V0),
        unet=sha(CHECKPOINT),
    )


def recipe():
    import torch

    ensure(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "BF16 CUDA required",
    )
    return dict(
        phase="12.4.4",
        weights=weights(),
        limits=LIMITS,
        models=GROUPS,
        tools=schemas(),
        start=START,
        config=config("sft_v0"),
        generation=load(OFFLINE / "manifest.json")["decode"],
        expert=dict(**asdict(POLICY), motion="visual_v2_standoff_1.5mm"),
        sources=code(),
        version=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        system=dict(
            python=platform.python_version(),
            host=platform.platform(),
            gpu=torch.cuda.get_device_name(),
            total_bytes=torch.cuda.get_device_properties(0).total_memory,
            cuda=torch.version.cuda,
            driver=subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).strip(),
            libraries={
                k: version(k)
                for k in (
                    "torch",
                    "transformers",
                    "peft",
                    "bitsandbytes",
                    "mujoco",
                    "numpy",
                    "scipy",
                    "Pillow",
                )
            },
        ),
        rules=dict(
            score="EpisodeRecorder before watchdog + SafetyMonitor.safe_end; no finish required; also report explicit completion",
            stop="first execution rejection/unsafe; time_limit; 3 consecutive invalid/4 identical cycles (1..8 calls) at same sim time; 240 requests or 256 rounds",
            replay="re-execute every submitted call including full feedback, depth, mask, liquid and substeps",
            failures="persist every policy failure; abort on infrastructure exception, archive incomplete then restart same seed",
            stale="distinguish no valid frame / wrong ID; trace through next successful valid detection or episode end",
            pairing="20 equal scene weights. paired percentile bootstrap clearance; Wilson success and exact two-sided discordant test",
            review="new observed frame detected after last pumping interval, before forced cleanup",
            protection="controller codes excluding status echoes; any later nontrivial accepted absolute/relative motion or positive intake",
        ),
    )


def ledger(stage):
    from training.phase12r.batch import similar

    pilot = stage == "debug"
    start = 12444000 if pilot else 12444200
    history = [
        ROOT / "expert_dataset" / x["episode_id"]
        for x in load(ROOT / "expert_dataset/dataset_index.json")["episodes"]
    ]
    split = load(DATA / "split_manifest.json")
    history.extend(EX / "accepted" / x["episode"] for x in split["episodes"])
    prior = [load(p / "scenario.yaml") for p in history]
    if not pilot:
        prior.extend(x["scene"] for x in load(OUT / "debug.json")["scenarios"])

    def centers(cfg):
        return np.array([p["position"] for p in cfg["pools"]])

    used = {x["seed"] for x in prior}
    used.update(x[0] for x in load(EX / "manifests/jobs.json")["jobs"])
    scenes = []
    c = robot()
    for i, kind in enumerate(PILOT if pilot else KINDS):
        n = start + i
        # Reserve the entire lower ten million. benchmark.scenes.reserve defaults to 810000..810099.
        ensure(n >= 10_000_000 and n not in used, "seed overlap")
        cfg = scene(c, n, kind)
        other = prior + [x["scene"] for x in scenes]
        gap = min(
            similar(centers(x), centers(cfg))
            for x in other
            if len(x["pools"]) == len(cfg["pools"])
        )
        ensure(gap >= 0.002, f"geometric overlap {n} {gap}")
        scenes.append(dict(seed=n, scene=cfg, nearest_unsealed_rms_m=gap))
    # Fresh controller even for each initial summary. No cross-episode serials.
    for item in scenes:
        item["initial"] = reset(robot(), item["scene"])
    return scenes


def freeze(stage):
    if stage == "main":
        ensure((OUT / "debug_pass.json").is_file(), "debug acceptance first")
    ensure(shutil.disk_usage(ROOT).free > 15 * 2**30, "disk space")
    path = OUT / (stage + ".json")
    r = recipe()
    if path.exists():
        return verify(stage, r)
    if stage == "main":
        verify("debug", r)
    d = dict(
        stage=stage,
        recipe=r,
        scenarios=ledger(stage),
        created=time.time(),
        free_bytes=shutil.disk_usage(ROOT).free,
        excluded="all seeds below 10000000, v2 jobs and unsealed v1/v2 geometry; plus debug for main",
    )
    d["fingerprint"] = signature(d)
    sealed(path, d)
    return d


def verify(stage, r=None):
    d = load(OUT / (stage + ".json"))
    ensure(
        d["fingerprint"]
        == signature({k: v for k, v in d.items() if k != "fingerprint"}),
        "manifest corrupted",
    )
    ensure(signature(d["recipe"]) == signature(r or recipe()), "protocol drift")
    return d
