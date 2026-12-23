"""Causal last-decision SFT. Reuse native Qwen template, loss mask and T trim."""

import json
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from itertools import combinations

from phase125.metrics import calls
from phase125.policy import Variant, fit
from training.sft.encoding import END, images
from training.sft.v0_model import compare_action
from trajectory_collection.trajectory_schema import PRIVATE

from .candidates import teacher_version
from .common import (
    CONFIG,
    DATA,
    OUT,
    ROOT,
    TASK,
    TRAIN,
    archive,
    csvout,
    ensure,
    journal,
    load,
    pin,
    raw,
    readplan,
    rows,
    sealed,
    sha,
    signature,
    write_line,
)
from .fork import answer

DATABASE = OUT / "dataset"


def teacher_path(split, name):
    return OUT / "teacher" / split / name


def ident():
    return pin("dataset", ["data.py", "fork.py", "common.py"], teacher_version())


def command(row):
    m = row["messages"][-1]
    return (
        m["tool_calls"][0]["function"]
        if m.get("tool_calls")
        else json.loads(m["content"])
    )


def part(cmd):
    n = cmd.get("name", "finish")
    return {
        "get_robot_state": "query",
        "check_motion_status": "query",
        "get_tcp_pose": "query",
        "check_collision": "query",
        "get_suction_state": "query",
        "observe_scene": "locate",
        "localize_blood": "locate",
        "detect_blood": "locate",
        "set_suction": "suction",
        "set_suction_level": "suction",
        "wait": "suction",
        "retreat": "withdraw",
        "move_to_pose": "motion",
        "move_relative": "motion",
        "finish": "finish",
    }[n]


def relocate(messages, base):
    x = deepcopy(messages)
    for m in x:
        if isinstance(m["content"], list):
            for b in m["content"]:
                if b["type"] == "image":
                    b["image"] = str((base / b["image"]).relative_to(ROOT))
    return x


def old_rows(split, live):
    for a in rows(DATA / f"{split}.jsonl"):
        cmd = command(a)
        prefix = relocate(a["messages"][:-1], DATA)
        prompt, info = fit(live, prefix, True, None, None)
        stage = part(cmd)
        if a["kind"] == "review":
            stage = "review"
        if cmd.get("name") == "move_to_pose" and "home_tcp" in str(prompt[2:3]):
            stage = "withdraw"
        yield dict(
            a,
            messages=prompt + [a["messages"][-1]],
            stage=stage,
            source="legacy",
            trim=info["removed_turns"],
            expected=info["final_tokens"],
            source_hash=signature(a["messages"]),
        )


def new_rows(split, selected):
    for tag in selected["idents"]:
        p = teacher_path(split, tag)
        audit = load(p / "audit.json")
        key = load(p / "complete.json")
        ensure(
            audit["accepted"]
            and load(p / "replay.json")["verified"]
            and all(sha(p / k) == v for k, v in key["files"].items()),
            "teacher integrity",
        )
        data = raw(p)
        f = audit["fork"]
        ensure(
            len(data) - f == audit["decisions"]
            and data[-1]["command"]["status"] == audit["outcome"],
            "incomplete suffix",
        )
        for i, x in enumerate(data[f:], f + 1):
            ensure(
                x["origin"] == "teacher"
                and x["feedback"]["ok"]
                and (x["executed"] or i == len(data)),
                "nonpositive example",
            )
            y = answer(x["command"])
            ensure(
                compare_action(dict(messages=[y]), x["output"]["text"])[
                    "arguments_exact"
                ],
                "authored protocol",
            )
            msg = relocate(x["messages"] + [y], p)
            if i == f + 1:
                ensure(
                    any(
                        c == data[f - 1]["command"] and v.get("error") == audit["error"]
                        for c, v in calls(msg[:-1])
                    ),
                    "failure history not present",
                )
            yield dict(
                id=signature([tag, i, msg]),
                split=split,
                seed=audit["seed"],
                episode=tag,
                step=i,
                origin=audit["kind"],
                branch=tag,
                kind="recovery",
                source="special",
                stage=x["stage"],
                rationale=x["rationale"],
                error=audit["error"],
                initial_tool=audit["tool"],
                fork=f,
                state=audit["state"],
                outcome=audit["outcome"],
                messages=msg,
                expected=x["output"]["input_tokens"],
                source_hash=signature(x["messages"]),
                trim=x["context_audit"]["removed_turns"],
            )


def test_batch(enc, row):
    b = enc.batch(row)
    lo, hi = (row["layout"][k] for k in ("label_start", "label_end"))
    labels = b["labels"][0]
    ensure(
        0 < lo < hi
        and (labels[:lo] == -100).all().item()
        and (labels[hi:] == -100).all().item()
        and (labels[lo:hi] == b["input_ids"][0, lo:hi]).all().item()
        and (labels[b["input_ids"][0] == enc.image_id] == -100).all().item(),
        "label mask",
    )
    text = enc.tok.decode(labels[lo:hi].tolist())
    ensure(
        text.endswith(END)
        and compare_action(row, text.removesuffix(END))["arguments_exact"],
        "label decode",
    )
    return dict(
        id=row["id"],
        stage=row["stage"],
        tokens=hi - lo,
        ignored_before=lo,
        ignored_after=len(labels) - hi,
        images=images(row["messages"]),
        grid=b["image_grid_thw"].tolist() if "image_grid_thw" in b else [],
        answer=text,
    )


@lru_cache(maxsize=30000)
def picture(p):
    import hashlib

    from PIL import Image

    with Image.open(ROOT / p) as im:
        return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


def write_set(name, split, source, selected=None):
    target = DATABASE / name
    fingerprint = signature([ident(), name, split, source, selected])
    if (target / "manifest.json").exists():
        m = load(target / "manifest.json")
        ensure(
            m["fingerprint"] == fingerprint and m["file"] == sha(target / "data.jsonl"),
            "dataset cache",
        )
        return m
    archive(target)
    target.mkdir(parents=True)
    live = Variant(ROOT, "T")
    enc = live.enc
    groups = defaultdict(Counter)
    states = set()
    seeds = set()
    tested = set()
    identifiers = set()
    img = set()
    trace = []
    samples = []
    records = old_rows(split, live) if source == "legacy" else new_rows(split, selected)
    with (target / "data.jsonl").open("x") as f:
        for r in records:
            msg = r["messages"]
            ensure(
                TASK in msg[0]["content"]
                and "拒绝记录。" not in str(msg)
                and not any(k in str(msg) for k in PRIVATE),
                "public only",
            )
            loc = enc.layout(msg, verify=True)
            r["layout"] = loc
            n = loc["label_end"] - loc["label_start"]
            ensure(
                0 < n <= 220
                and loc["tokens"] <= 4096
                and loc["label_start"] == r["expected"] <= 3876,
                "budget",
            )
            cmd = command(r)
            r["tool"] = cmd.get("name", "finish")
            key = r["tool"]
            if key == "finish":
                key += ":" + cmd["status"]
            elif key == "set_suction":
                key += ":" + str(cmd["arguments"]["enabled"])
            r["detail"] = key
            slot = (
                r["stage"],
                key,
                r.get("outcome"),
                r.get("fork", -2) + 1 == r["step"],
            )
            if slot not in tested:
                samples.append(test_batch(enc, r))
                tested.add(slot)
            ensure(
                r["split"] == split and r["id"] not in identifiers,
                "split or duplicate decision",
            )
            identifiers.add(r["id"])
            seeds.add(r["seed"])
            if "state" in r:
                states.add(r["state"])
            rgb = [picture(p) for p in images(msg)]
            img.update(rgb)
            trace.append(
                {
                    **{k: v for k, v in r.items() if k not in ("messages", "layout")},
                    **loc,
                    "supervised": n,
                    "rgb": rgb,
                    "label_hash": signature(msg[-1]),
                }
            )
            for k in (
                "detail",
                "error",
                "initial_tool",
                "stage",
                "origin",
                "outcome",
                "kind",
            ):
                v = str(r.get(k, "-"))
                groups[k][v] += 1
                groups[k + "_tokens"][v] += n
            write_line(f, r)
            if len(trace) % 1000 == 0:
                journal("rows", name=name, n=len(trace))
    csvout(target / "trace.csv", trace)
    sealed(target / "batch_checks.json", samples)
    if source == "special":
        ensure(
            groups["stage"]["finish"] == selected["total"] == len(states),
            "missing unique end or state",
        )
        ensure(
            all(
                groups["detail"][s]
                for s in [
                    "wait",
                    "set_suction:False",
                    "set_suction:True",
                    "retreat",
                    "detect_blood",
                    "observe_scene",
                ]
            ),
            "missing targets",
        )
    info = dict(
        fingerprint=fingerprint,
        file=sha(target / "data.jsonl"),
        batches=len(samples),
        decisions=len(trace),
        supervision=sum(x["supervised"] for x in trace),
        groups=dict(groups),
        images=sorted(img),
        seeds=sorted(seeds),
        states=sorted(states),
    )
    sealed(target / "manifest.json", info)
    journal(
        "prepared",
        name=name,
        count=len(trace),
        batches=len(samples),
        tokens=info["supervision"],
    )
    return info


def pilot(data):
    m = write_set("pilot", "train", "special", data)
    ensure(
        m["groups"]["initial_tool"]["move_relative"]
        and m["groups"]["detail"]["finish:completed"],
        "relative and success pilot",
    )
    sealed(
        OUT / "pilot_ok.json",
        dict(
            version=ident(),
            sample=data,
            hash=m["file"],
            labels=m["decisions"],
            batches=m["batches"],
        ),
    )


def build(train, val):
    sets = {}
    for sp, sel in [("train", train), ("validation", val)]:
        for source in ("legacy", "special"):
            k = source + "_" + sp
            sets[k] = write_set(k, sp, source, sel if source == "special" else None)
    old_images = set()
    for group in ("epoch_3", "epoch_2"):
        for arm in ("A", "F", "T", "FT"):
            from phase125.runner import path_for

            for n in CONFIG["old20"]:
                for p in (path_for("main", group, arm, n) / "rgb").glob("*.png"):
                    old_images.add(picture(str(p.relative_to(ROOT))))
    groups = dict(sets)
    groups["old"] = dict(seeds=CONFIG["old20"], images=old_images, states=[])
    groups["new"] = dict(
        seeds=[s["seed"] for s in readplan()["splits"]["new"]], images=[], states=[]
    )
    audits = []
    for (a, x), (b, y) in combinations(groups.items(), 2):
        for field in ["seeds", "states", "images"]:
            common = set(x[field]) & set(y[field])
            check = bool(x[field] and y[field])
            audits.append(
                dict(
                    a=a,
                    b=b,
                    field=field,
                    checked=check,
                    common=len(common) if check else None,
                    overlap=sorted(common),
                )
            )
    sealed(DATABASE / "dedup.json", audits)
    ensure(
        not any(
            i["common"] and ("special" in i["a"] + i["b"] or i["field"] == "seeds")
            for i in audits
        ),
        "split contamination",
    )
    files = {k: m["file"] for k, m in sets.items()}
    sealed(
        TRAIN / "preflight.json",
        dict(
            sha256=signature(files), files=files, code=ident(), identities=[train, val]
        ),
    )
    journal("preflight", files=files)
