"""Enumerate real rejections first. Boundary cases change a request, never state."""

from collections import Counter

import numpy as np

from phase125.geometry import MOVES, rejected

from .common import (
    CONFIG,
    OUT,
    csvout,
    ensure,
    journal,
    load,
    pin,
    raw,
    readplan,
    record,
    rows,
    sealed,
    signature,
    source,
)
from .fork import branch
from .teacher import tool


def candidates(split, item):
    seed = item["seed"]
    parent = source(split, seed)
    logs = raw(parent)
    init = load(parent / "initial.json")
    post = iter(rows(parent / "post.jsonl"))
    tcp = init["state"]["tcp"]["position_m"]
    last_frame = None
    earlier = set()
    natural = []
    relative = []
    absolute = []
    vision = []
    prior = None
    for d in logs:
        cmd = d["command"] or {}
        n = cmd.get("name")
        res = d["feedback"]
        i = d["round"]
        pose = signature([seed, np.round(tcp, 5).tolist(), d["start_s"]])

        def add(dest, kind, inject=None):
            dest.append(
                dict(
                    id=f"{seed}_{i:03d}_{kind}",
                    split=split,
                    seed=seed,
                    fork=i,
                    kind=kind,
                    injected=inject,
                    original=cmd,
                    state_proxy=pose,
                    public_tcp=tcp,
                )
            )

        if rejected(cmd, res) or (
            n in ("localize_blood", "detect_blood")
            and res.get("error") in ("TARGET_LOST", "STALE_OBSERVATION")
        ):
            add(natural, "natural")
        if n in MOVES and res.get("ok") and not res.get("pump"):
            a = cmd["arguments"]
            if n == "move_relative" and a["delta_m"][2] < -0.002:
                delta = np.array(a["delta_m"])
                # deterministic, oblique follow-through across the visible surface
                delta = delta + delta / max(np.linalg.norm(delta), 1e-8) * (
                    0.008 + 0.001 * ((seed + i) % 6)
                )
                add(
                    relative,
                    "relative",
                    tool(n, speed_m_s=0.075, delta_m=delta.round(7).tolist()),
                )
            elif n == "move_to_pose" and a["position_m"][2] < tcp[2] - 0.008:
                xyz = list(a["position_m"])
                xyz[2] = round(xyz[2] - 0.023 - 0.001 * ((seed + i) % 4), 7)
                add(absolute, "absolute", tool(n, **dict(a, position_m=xyz)))
        if n == "detect_blood" and res.get("ok"):
            if last_frame and last_frame != res["frame_id"]:
                add(vision, "stale", tool("detect_blood", frame_id=last_frame))
            last_frame = res["frame_id"]
            targets = {q["id"] for q in res["regions"]}
            if earlier - targets and not d["stop"] and i < len(logs):
                prior = sorted(earlier - targets)[0], last_frame
            earlier.update(targets)
        elif prior:
            if d["frame_before"] == prior[1]:
                add(
                    vision,
                    "lost",
                    tool(
                        "localize_blood",
                        target_id=prior[0],
                        frame_id=prior[1],
                        sample_count=10,
                    ),
                )
            prior = None
        if d["executed"]:
            tcp = next(post)["tcp"]
    # Keep proposals at already-rejected poses out of the supplementary pool.
    seen = set()
    previous_positions = []
    result = []
    if seed % 3:
        vision.sort(key=lambda x: x["kind"] != "lost")
    if len(relative) > 1 and seed % 2:
        relative = relative[1:] + relative[:1]
    pools = [relative, absolute, vision]
    if seed % 5 == 1:
        pools = [absolute, relative, vision]
    if seed % 7 == 2:
        pools = [vision, relative, absolute]
    for j, q in enumerate([natural] + pools):
        for k, c in enumerate(q):
            # A few millisecond waits can shift the measured TCP by microns.
            # Do not count these as additional failure states. Cluster movement
            # origins conservatively even when the clock or request ID changed.
            movement = (c["injected"] or c["original"])["name"] in MOVES
            nearby = movement and any(
                np.linalg.norm(np.subtract(c["public_tcp"], v)) <= 0.0005
                for v in previous_positions
            )
            c["screen"] = (
                "duplicate_physical_prefix"
                if c["state_proxy"] in seen or nearby
                else "terminated_by_loop"
                if logs[c["fork"] - 1]["stop"] and not c["injected"]
                else None
            )
            if movement and not c["screen"]:
                previous_positions.append(c["public_tcp"])
            seen.add(c["state_proxy"])
            c["order"] = j + 3 * k if j else 0
            result.append(c)
    return result


def folder(c):
    return OUT / "teacher" / c["split"] / c["id"]


def teacher_version():
    return pin(
        "teacher", ["common.py", "teacher.py", "fork.py", "candidates.py", "run.sh"]
    )


def choose(audits, target, split):
    pool = [a for a in audits if a["accepted"]]
    used = set()
    states = set()
    taken = []
    count = Counter()
    # Limit same-source repetitions; select truthfully verified outcomes, never relabel.
    for _ in range(target):
        available = [
            a
            for a in pool
            if a["state"] not in states
            and a["id"] not in used
            and count[a["seed"]] < (1 if split == "validation" else 3)
        ]
        if not available:
            break
        want = (
            "unable"
            if sum(a["outcome"] == "unable" for a in taken)
            < int((len(taken) + 1) * 0.25)
            else "completed"
        )
        a = min(
            available,
            key=lambda a: (
                not a["natural"],
                count[a["seed"]],
                a["outcome"] != want,
                a["tool"] != "move_relative",
                a["seed"],
                a["fork"],
            ),
        )
        taken.append(a)
        used.add(a["id"])
        states.add(a["state"])
        count[a["seed"]] += 1
    return taken


def harvest(split, count, pilot=False):
    plan = readplan()
    ensure(split in ("train", "validation"), "split")
    if not pilot:
        ensure((OUT / "pilot_ok.json").exists(), "pilot required")
    ident = teacher_version()
    ensure(
        (OUT / "progress" / f"{split}_sources_{count}.json").exists(),
        "incomplete sources",
    )
    tag = "pilot" if pilot else split
    items = plan["splits"][split][:count]
    by_seed = {s["seed"]: s for s in items}
    offers = [c for item in items for c in candidates(split, item)]
    pending = sorted(
        [a for a in offers if a["screen"] is None], key=lambda c: c["order"]
    )
    target = CONFIG["first_pass"] if pilot else CONFIG["targets"][split]
    results = []
    attempted = set()
    min_src = (
        10 if pilot else (CONFIG["minimum_train_sources"] if split == "train" else 20)
    )

    def status():
        return choose(results, target, split)

    for i, c in enumerate(pending):
        if (OUT / "STOP").exists():
            return
        cached = (folder(c) / "complete.json").exists()
        done = status()
        same = [v for v in results if v["accepted"] and v["seed"] == c["seed"]]
        if not cached and not c["injected"] and len(same) >= 3:
            continue
        if not cached and c["injected"]:
            if len(same) >= (1 if split == "validation" else 3):
                continue
            if len(done) >= target and len({q["seed"] for q in done}) >= min_src:
                if (
                    pilot
                    or sum(q["outcome"] == "unable" for q in done) >= target * 0.20
                    or len(results) >= target * 1.48
                ):
                    continue
        s = record(split, by_seed[c["seed"]])
        v = branch(ident, c, s, folder(c))
        results.append(v)
        attempted.add(c["id"])
        if not cached:
            journal(
                "teacher",
                id=c["id"],
                accepted=v["accepted"],
                why=v["reasons"],
                outcome=v["outcome"],
                total=len(status()),
            )
    selected = status()
    ids = [a["id"] for a in selected]
    count_source = len(set(a["seed"] for a in selected))
    d = OUT / "selection" / f"{tag}_{count}"
    for a in offers:
        a["selection"] = (
            "selected"
            if a["id"] in ids
            else a["screen"]
            or ("audited" if a["id"] in attempted else "quota_or_source_cap")
        )
    csvout(d / "candidates.csv", offers)
    csvout(d / "attempts.csv", results)
    info = dict(
        idents=ids,
        source_count=count_source,
        teacher=ident,
        attempts=len(results),
        filtered=Counter(k for v in results for k in v["reasons"]),
        total=len(ids),
        kinds=Counter(q["kind"] for q in selected),
        outcomes=Counter(q["outcome"] for q in selected),
    )
    sealed(d / "selected.json", info)
    journal("harvest", split=tag, **{k: v for k, v in info.items() if k != "idents"})
    ensure(
        len(ids) >= (target if pilot else CONFIG["bounds"][split][0])
        and count_source >= min_src,
        "extend preallocated sources",
    )
    return info
