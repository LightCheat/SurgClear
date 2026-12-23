"""One frozen V0 validation split and a type-matched training diagnostic."""

import hashlib
import json
import random
from collections import Counter, defaultdict

from training.sft.v0_data import DATA, HOME, ROOT, digest, hashes, images, load, rows

V0 = HOME / "baseline_01" / "sft_v0"
OUT = ROOT / "outputs/offline/v0_02"
MODELS = ("original", "epoch_1", "epoch_2", "epoch_3")
MOVES = ("move_to_pose", "move_relative")
SEED = 12403


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def expert(r):
    m = r["messages"][-1]
    return m["tool_calls"][0]["function"] if m.get("tool_calls") else json.loads(m["content"])


def target(r):
    return expert(r).get("name", "finish")


def stratum(r):
    return (
        r["kind"],
        target(r),
        tuple(sorted(expert(r).get("arguments", {}))),
        r["layout"]["images"],
    )


def prompt_id(r):
    return hashlib.sha256(
        json.dumps(r["messages"][:-1], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def inputs():
    fingerprint = hashes()
    ensure(fingerprint == load(V0.parent / "preflight.json")["sha256"], "preflight")
    roster = {e["episode"]: e for e in load(DATA / "split_manifest.json")["episodes"]}
    train = list(rows(DATA / "train.jsonl"))
    val = list(rows(DATA / "validation.jsonl"))
    ensure(len(train) == 8795 and len(val) == 2242, "counts")
    seen = set()
    scene_sets = []
    frame_sets = []
    for name, part, n in [("train", train, 80), ("validation", val, 20)]:
        scenes = set()
        frames = set()
        for item in part:
            info = roster[item["episode"]]
            ensure(
                item["seed"] == info["seed"]
                and 310000 <= item["seed"] < 400000
                and item["split"] == info["split"] == name
                and item["id"] not in seen,
                "split or duplicate",
            )
            seen.add(item["id"])
            scenes.add(item["seed"])
            refs = images(item["messages"][:-1])
            ensure(len(refs) == item["layout"]["images"], "image count")
            frames.update(refs)
        ensure(len(scenes) == n, "scene count")
        scene_sets.append(scenes)
        frame_sets.append(frames)
    ensure(
        scene_sets[0].isdisjoint(scene_sets[1]) and frame_sets[0].isdisjoint(frame_sets[1]),
        "scene/image leakage",
    )
    ensure(len({prompt_id(x) for x in train + val}) == len(seen), "duplicate prompt")
    frames = frame_sets[0] | frame_sets[1]
    ensure(len(frames) == 557, "frame count")
    for f in frames:
        p = DATA / f
        ensure(p.parent == DATA / "images" and digest(p) == p.stem, "image integrity")
    pool = defaultdict(list)
    for item in train:
        pool[stratum(item)].append(item)
    rng = random.Random(SEED)
    for group in pool.values():
        rng.shuffle(group)
    matched = [pool[stratum(x)].pop() for x in val]
    ensure(Counter(map(stratum, matched)) == Counter(map(stratum, val)), "train mix")
    moves = [x for x in matched if target(x) in MOVES]
    ensure(len(moves) == 510, "motion mix")
    return {"validation": val, "train_motion": moves, "matched_train": matched}, fingerprint
