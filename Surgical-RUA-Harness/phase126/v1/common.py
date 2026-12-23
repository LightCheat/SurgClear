"""Immutable run identity. No references to any final test asset."""

import hashlib
import json
import random
import time
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from closed_loop.protocol import (
    ROOT,
    DATA,
    EX,
    V0,
    OFFLINE,
    LIMITS,
    CHECKPOINT,
    robot,
    reset,
    ensure,
    load,
    sealed,
    sha,
    signature,
)
from closed_loop.__main__ import check_cache, commit
from closed_loop.rollout import verify_replay
from phase125.common import (
    OUT as OLD,
    OLD as V00,
    TASK,
    raw,
    rows,
    csvout,
    check_original,
)
from phase125.runner import execute, verify_run, path_for, spec
from training.phase12r.collect import scene
from trajectory_collection.trajectory_schema import dump, write_line

HERE = Path(__file__).parent
OUT = ROOT / "outputs/phase12_6/v1"
TRAIN = OUT / "training"
KIND = (
    "single",
    "double",
    "triple",
    "contrast",
    "edge",
    "residual",
    "triple",
    "double",
    "contrast",
    "single",
    "triple",
    "edge",
    "double",
    "single",
    "triple",
    "contrast",
    "residual",
    "triple",
    "double",
    "triple",
)
CONFIG = dict(
    hypotheses=[
        "H1: relative descent rejected first is missing in clearance branches",
        "H2: recovery continuation targets are incomplete",
    ],
    intervention="one H1+H2 demonstration package. F off, identical T, Variant, v0_02 loop",
    sources=dict(train=[12610000, 160], validation=[12620000, 52], new=[12630000, 30]),
    start=dict(train=86, validation=26),
    pilot_sources=14,
    first_pass=20,
    minimum_train_sources=50,
    targets=dict(train=120, validation=24),
    bounds=dict(train=[100, 150], validation=[20, 30]),
    mixing="prefer natural distinct states and source diversity; fill shortfall with genuine guard boundary requests from separate poses. Target 75% complete 25% unable, no relabeling.",
    teacher=dict(attempts=5, reserve_seconds=9, reviews=2, clear_pixels=18, stall=2),
    new_screen="stable ascending seeds; only geometry de-duplication before collection, min permutation RMS 2mm. No outcome screening.",
    old20=list(range(12444200, 12444220)),
    seed=42,
    lr=2e-5,
    accumulate=8,
    trial=50,
    steps=600,
    checkpoints=[200, 400, 600],
    primary="fixed step 600 for both, never select on development performance",
    sampler="matched 3360 legacy visits, C1 +1440 legacy, R1 +1440 recovery, source -> branch -> decision",
    bootstrap=20000,
    bootstrap_seed=12600,
    exclusion_floor=12600000,
)


def journal(event, **kw):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "events.jsonl").open("a") as f:
        write_line(f, dict(event=event, utc_s=time.time(), **kw))
    print(time.strftime("%F %T"), event, kw, flush=True)


def hashbytes(v):
    return hashlib.sha256(v).hexdigest()


def prior():
    orig, debug = check_original()
    prev = load(OLD / "freeze.json")
    ensure(
        prev["fingerprint"]
        == signature({k: v for k, v in prev.items() if k != "fingerprint"}),
        "previous manifest",
    )
    ensure(
        signature(prev["protocol"]) == signature(spec(orig, debug)),
        "previous run changed",
    )
    return prev, orig, debug


def census(prev):
    from phase125.runner import cache
    from phase125.analysis import measure_arm
    from phase125.metrics import observe, totals

    e2 = totals([observe(V00 / "main/epoch_2" / str(n))[0] for n in CONFIG["old20"]])
    t = []
    for s in prev["scenarios"]:
        g = "epoch_3"
        k = cache(prev, "main", g, "T", s, 0)
        ensure(
            check_cache(k, g, s, path_for("main", g, "T", s["seed"])), "old T mismatch"
        )
        t.append(measure_arm(g, "T", s["seed"])[0])
    ex = load(OLD / "evidence.json")
    audit = load(OLD / "audit/audit.json")
    old = load(OFFLINE / "manifest.json")
    stats = {}
    for split in ("train", "validation"):
        f = DATA / (split + ".jsonl")
        ensure(sha(f) == old["data"][f.name], "v0 split")
        d = list(rows(f))
        labels = Counter()
        clear = set()
        rel = 0
        for x in d:
            cmd = x["messages"][-1].get("tool_calls", [{}])[0].get("function", {})
            if x["kind"] == "recovery":
                labels[cmd.get("name", "finish")] += 1
            if x["branch"] == "clearance" and x["seed"] not in clear:
                clear.add(x["seed"])
                z = load(EX / "branches" / x["episode"] / "clearance/verified.json")
                rel += int(z["transcript"][0]["cmd"]["name"] == "move_relative")
        stats[split] = dict(
            total=len(d),
            labels=labels,
            clearance_sources=len(clear),
            relative_initial=rel,
            all_finish=sum("tool_calls" not in x["messages"][-1] for x in d),
            recovery=audit["training"][split],
        )
    return dict(
        epoch2=e2,
        old_T=dict(
            strict=sum(x["strict"] for x in t),
            mean=sum(x["clearance"] for x in t) / len(t),
        ),
        exposure=ex["geometry"]["epoch_2"],
        missing=sum(i["absent_from_prompt"] for i in ex["first_rejections"]),
        unsealed=stats,
        legacy_files=old["data"],
    )


def freeze():
    from training.phase12r.batch import similar
    import numpy as np

    prev, orig, debug = prior()
    path = OUT / "protocol.json"
    if path.exists():
        return readplan()
    settings = dict(
        config=CONFIG,
        previous=prev["fingerprint"],
        env=orig["recipe"],
        T=TASK,
        exclusions="Only v0/v2, 12.4.4 debug+main, 12.5 inputs. Exclude all seeds <12600000 without accessing reserved files.",
        generator=sha(ROOT / "training/phase12r/collect.py"),
        created=time.time(),
        free_bytes=shutil.disk_usage(ROOT).free,
        gpu=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total,driver_version",
                "--format=csv",
            ],
            text=True,
        ),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    sealed(OUT / "prior_audit.json", census(prev))
    ensure(settings["free_bytes"] > 35 * 2**30, "insufficient disk")
    old = [
        load(ROOT / "expert_dataset" / e["episode_id"] / "scenario.yaml")
        for e in load(ROOT / "expert_dataset/dataset_index.json")["episodes"]
    ]
    old += [
        load(EX / "accepted" / e["episode"] / "scenario.yaml")
        for e in load(DATA / "split_manifest.json")["episodes"]
    ]
    old.extend(s["scene"] for m in (orig, debug) for s in m["scenarios"])
    used = {x["seed"] for x in old}
    used.update(x[0] for x in load(EX / "manifests/jobs.json")["jobs"])

    def centers(cfg):
        return np.array([e["position"] for e in cfg["pools"]])

    all_xyz = [centers(x) for x in old]
    c = robot()
    splits = {}
    excluded = []
    for split, (seed, size) in CONFIG["sources"].items():
        splitlist = []
        while len(splitlist) < size:
            n = seed
            seed += 1
            ensure(n >= CONFIG["exclusion_floor"] and n not in used, "seed overlap")
            kind = KIND[len(splitlist) % len(KIND)]
            cfg = scene(c, n, kind)
            xyz = centers(cfg)
            gap = min(similar(xyz, a) for a in all_xyz if len(a) == len(xyz))
            if gap < 0.002:
                excluded.append(dict(seed=n, split=split, nearest_m=gap))
                continue
            all_xyz.append(xyz)
            used.add(n)
            splitlist.append(
                dict(seed=n, category=kind, scene_hash=signature(cfg), nearest_m=gap)
            )
            sealed(OUT / "scenes" / split / f"{n}.json", cfg)
        splits[split] = splitlist
    settings.update(splits=splits, excluded=excluded)
    sealed(path, dict(**settings, fingerprint=signature(settings)))
    journal(
        "protocol",
        fingerprint=signature(settings),
        counts={k: len(v) for k, v in splits.items()},
    )
    return readplan()


def readplan():
    d = load(OUT / "protocol.json")
    ensure(
        signature(d["config"]) == signature(CONFIG)
        and d["T"] == TASK
        and signature({k: v for k, v in d.items() if k != "fingerprint"})
        == d["fingerprint"],
        "protocol mismatch",
    )
    return d


def pin(name, files, extra=None):
    identity = dict(
        plan=readplan()["fingerprint"],
        files={str(f): sha(HERE / f) for f in files},
        extra=extra,
    )
    sealed(OUT / "versions" / (name + ".json"), identity)
    return signature(identity)


def record(split, item):
    n = item["seed"]
    if split == "new":
        ensure((TRAIN / "fixed.json").exists(), "freeze checkpoints first")
    path = OUT / "initial" / split / f"{n}.json"
    cfg = load(OUT / "scenes" / split / f"{n}.json")
    ensure(signature(cfg) == item["scene_hash"], "scene hash")
    if not path.exists():
        sealed(path, reset(robot(), cfg))
    return dict(seed=n, scene=cfg, initial=load(path))


def source(split, n):
    ensure(split in ("train", "validation"), "source split")
    return OUT / "sources" / split / str(n)


def cache(key, **kw):
    v = dict(identity=key, **kw)
    return dict(cache_key=v, fingerprint=signature(v))


def archive(p):
    if p.exists():
        dest = OUT / "interrupted" / p.relative_to(OUT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        p.rename(dest.with_name(dest.name + "_" + str(time.time_ns())))


def baseline():
    from training.offline.run import worker_model

    d = readplan()
    m = load(OLD / "freeze.json")
    ensure(m["fingerprint"] == d["previous"], "base identity")
    adapters = {k: v["sha256"] for k, v in d["env"]["weights"]["adapters"].items()}
    ensure(
        sha(V0 / "epoch_3/adapter_model.safetensors") == adapters["epoch_3"], "adapter"
    )
    return worker_model("epoch_3", d["env"]["config"], dict(adapters=adapters))


def full_case(model, label, p, s, key):
    if check_cache(key, label, s, p):
        return load(p / "metrics.json")
    if not (p / "metrics.json").exists():
        archive(p)
        p.mkdir(exist_ok=False, parents=True)
        execute(None, "dev", label, "T", s, 0, model, p, key)
    m = verify_run(None, "dev", label, "T", s, 0, p, key)
    replay = verify_replay(p, s)
    if not (p / "replay.json").exists():
        sealed(p / "replay.json", replay)
    commit(key, label, s, p)
    return m


def collect(split, count):
    plan = readplan()
    ensure(
        split in ("train", "validation") and 0 < count <= len(plan["splits"][split]),
        "collection split",
    )
    if split != "train" or count > CONFIG["pilot_sources"]:
        ensure((OUT / "pilot_ok.json").exists(), "pilot before expansion")
    ident = pin("source", ["common.py", "run.sh"])
    model = None
    for i, item in enumerate(plan["splits"][split][:count], 1):
        if (OUT / "STOP").exists():
            return
        s = record(split, item)
        p = source(split, s["seed"])
        key = cache(
            ident,
            phase="source",
            split=split,
            seed=s["seed"],
            model="epoch_3",
            prompt="T",
            state=signature(s),
        )
        if check_cache(key, "epoch_3", s, p):
            continue
        if model is None:
            model = baseline()
        journal("source_start", split=split, i=i, seed=s["seed"])
        m = full_case(model, "epoch_3", p, s, key)
        journal(
            "source_done",
            split=split,
            i=i,
            seed=s["seed"],
            calls=m["tool_calls"],
            reason=m["reason"],
            errors=m["failures"],
        )
    sealed(
        OUT / "progress" / f"{split}_sources_{count}.json",
        dict(count=count, version=ident),
    )
