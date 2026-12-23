"""Verify all committed ledgers, sealed protocol inputs, split, pixel and initial film separation."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .common import (
    DATA,
    EX,
    OUT,
    ROOT,
    ensure,
    hashbytes,
    load,
    prior,
    readplan,
    sealed,
    sha,
    signature,
)
from .data import DATABASE, picture
from .evaluate import dev_path
from .report import RESULT
from .train import fixed


def verify():
    frozen = readplan()
    prev = prior()[0]
    ensure(prev["fingerprint"] == frozen["previous"], "historical mismatch")
    fixed()
    index = defaultdict(lambda: defaultdict(set))
    inventory = Counter()

    def check(p, split):
        d = load(p / "complete.json")
        for k, h in d["files"].items():
            ensure(sha(p / k) == h, f"mutated {p / k}")
        verified = load(p / "replay.json")
        ensure(verified["verified"] and verified["same_guard"], "replay mismatch")
        init = load(p / "initial.json")
        ensure(d["key"]["state"] == signature(init), "state mismatch")
        q = index[split]
        q["seeds"].add(d["key"]["seed"])
        q["film"].add(init["depth_hash"])
        q["full_state"].add(
            signature([init[k] for k in ("depth_hash", "qpos", "qvel", "ctrl")])
        )
        if (p / "at_fork.json").exists():
            s = load(p / "at_fork.json")
            q["snapshot"].add(
                signature(
                    [
                        s[k]
                        for k in (
                            "qpos",
                            "qvel",
                            "blood",
                            "frame_cache",
                            "tracker",
                            "observation",
                        )
                    ]
                )
            )
        q["rgb"].update(picture(f.relative_to(ROOT)) for f in (p / "rgb").glob("*.png"))
        inventory[split] += 1

    for split in ("train", "validation"):
        m = load(DATABASE / f"legacy_{split}/manifest.json")
        q = index["legacy_" + split]
        q["seeds"].update(m["seeds"])
        q["rgb"].update(m["images"])
        for x in load(DATA / "split_manifest.json")["episodes"]:
            if x["seed"] not in q["seeds"]:
                continue
            a = np.load(
                EX / "accepted" / x["episode"] / "initial_depth_mm.npy",
                allow_pickle=False,
            )
            q["film"].add(hashbytes(a.tobytes()))
        ensure(len(q["film"]) == len(q["seeds"]), "missing legacy source")
        for role in ("teacher", "sources"):
            for file in sorted((OUT / role / split).glob("*/complete.json")):
                check(file.parent, split)
    for file in sorted((OUT / "branches").glob("*/*/complete.json")):
        check(file.parent, "validation")
    for split in ("old", "new"):
        for record in load(RESULT / split / "scenes.json"):
            check(dev_path(record["model"], split, record["seed"]), split)
    collisions = []
    for a, b in combinations(index, 2):
        for feature in sorted(set(index[a]) & set(index[b])):
            overlap = index[a][feature] & index[b][feature]
            collisions.append(
                dict(
                    a=a,
                    b=b,
                    feature=feature,
                    common=len(overlap),
                    values=sorted(overlap),
                )
            )
    status = dict(
        cases=inventory,
        total=sum(inventory.values()),
        features={k: {f: len(t) for f, t in v.items()} for k, v in index.items()},
        checks=collisions,
        protocol=frozen["fingerprint"],
        fixed=sha(OUT / "training/fixed.json"),
    )
    sealed(RESULT / "integrity.json", status)
    ensure(
        status["total"] == 597 and not any(x["common"] for x in collisions),
        "unexpected overlap or missing case",
    )
    print("Verified", status["cases"], "checks", len(collisions))


if __name__ == "__main__":
    verify()
