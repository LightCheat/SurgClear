"""Matched, inference-only prompt interventions on the Phase 12-R validation split."""

import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from training.sft.encoding import images

from .protocol import SEED, digest, ensure

CONDITIONS = ("A", "B", "C", "D", "E", "F")


def compact(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def reduced(prompt):
    # Preserve all RGB frames, task and status summary, latest measured pose, latest
    # perception, non-successful feedback and last two pairs. Never split an exchange.
    keep = set()
    calls = [i for i, m in enumerate(prompt) if m["role"] == "tool"]
    keep.update(calls[-2:])
    for i in calls:
        m = prompt[i]
        ensure(prompt[i - 1]["role"] == "assistant", "broken history")
        if m["name"] == "observe_scene" or (
            isinstance(m["content"], str) and not json.loads(m["content"]).get("ok", True)
        ):
            keep.add(i)
    for group in (
        ("detect_blood",),
        ("localize_blood",),
        (
            "get_tcp_pose",
            "get_robot_state",
            "check_motion_status",
            "move_to_pose",
            "move_relative",
            "retreat",
            "wait",
        ),
    ):
        subset = [i for i in calls if prompt[i]["name"] in group]
        if subset:
            keep.add(subset[-1])
    drop = {x for i in set(calls) - keep for x in (i - 1, i)}
    return [m for i, m in enumerate(prompt) if i not in drop]


def redact(prompt):
    masked = copy.deepcopy(prompt)
    for m in masked:
        if m["role"] == "tool" and m["name"] in ("detect_blood", "localize_blood"):
            obj = json.loads(m["content"])
            if obj.get("ok"):
                m["content"] = compact(
                    {
                        k: v
                        for k, v in obj.items()
                        if k in ("ok", "frame_id", "target_id", "status", "warning")
                    }
                )
        if m["role"] == "user" and '"patches":' in m["content"]:
            h, _, t = m["content"].partition("{")
            note = json.loads("{" + t)
            note.pop("patches", None)
            m["content"] = h + compact(note)
    return masked


def reorder(prompt):
    # Exactly one permutation of two read-only queries. No feedback is invented.
    pairs = [
        i
        for i in range(1, len(prompt) - 2)
        if prompt[i]["role"] == "tool"
        and prompt[i + 2]["role"] == "tool"
        and {prompt[i]["name"], prompt[i + 2]["name"]} == {"check_motion_status", "check_collision"}
    ]
    if not pairs:
        return prompt
    j = pairs[-1]
    return prompt[: j - 1] + prompt[j + 1 : j + 3] + prompt[j - 1 : j + 1] + prompt[j + 3 :]


def change_rgb(prompt, replacement=None):
    out = copy.deepcopy(prompt)
    source = iter(replacement or [])
    for m in out:
        if not isinstance(m["content"], list):
            continue
        if replacement:
            for x in m["content"]:
                if x["type"] == "image":
                    x["image"] = next(source)
        else:
            m["content"] = [x for x in m["content"] if x["type"] != "image"]
    return out


def prepare(val):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    donors = defaultdict(list)
    for r in val:
        h = r["messages"][:-1]
        frames = images(h)
        if frames:
            donors[len(frames)].append(r)
            if len(reduced(h)) < len(h):
                groups[(r["seed"], r["kind"])].append(r)
    ensure(
        len(groups) == 100 and all(len(g) >= 2 for g in groups.values()),
        "inadequate scene coverage",
    )
    selected = [r for k in sorted(groups) for r in rng.sample(groups[k], 2)]
    cases = {}
    info = []
    for r in selected:
        prompt = r["messages"][:-1]
        refs = images(prompt)
        other = rng.choice([x for x in donors[len(refs)] if x["seed"] != r["seed"]])
        alt = images(other["messages"][:-1])
        variants = dict(
            A=prompt,
            B=change_rgb(prompt),
            C=change_rgb(prompt, alt),
            D=reduced(prompt),
            E=redact(prompt),
            F=reorder(prompt),
        )
        ensure(
            images(variants["B"]) == []
            and images(variants["C"]) == alt
            and not set(refs) & set(alt),
            "donor",
        )
        ensure(all(images(variants[k]) == refs for k in "DEF"), "RGB mismatch")
        ensure(
            change_rgb(variants["C"]) == variants["B"] and len(variants["D"]) < len(prompt),
            "prompt corruption",
        )
        ensure(variants["A"] == r["messages"][:-1], "mutated base")
        cases[r["id"]] = variants
        info.append(
            dict(
                id=r["id"],
                seed=r["seed"],
                donor=other["id"],
                donor_seed=other["seed"],
                removed_pairs=(len(prompt) - len(variants["D"])) // 2,
                kind=r["kind"],
                hashes={
                    k: hashlib.sha256(compact(v).encode()).hexdigest() for k, v in variants.items()
                },
                changed=[k for k, v in variants.items() if v != prompt],
            )
        )
    return cases, dict(
        seed=SEED,
        code=digest(Path(__file__)),
        selected=info,
        counts=Counter(x["kind"] for x in info),
    )
