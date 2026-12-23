"""Reconstruct source windows, check every native label and decode real RGB batches."""

import hashlib
import json
import math
import re
from collections import Counter

from PIL import Image

from rua_agent.context_manager import compact
from rua_agent.tool_schema import schemas
from rua_agent.tool_schema import validate as validate_call
from trajectory_collection.trajectory_schema import PRIVATE, dump, load, rows

from .audit import DATA, DEV, OUT, VISUAL, split
from .dataset_builder import examples
from .encoding import LIMIT, Encoder, images
from .trajectory_converter import START

BLOCKED = PRIVATE | {
    "pools",
    "particles",
    "initial_ml",
    "clearance_ratio",
    "success",
    "oracle",
    "truth",
    "hidden_oracle_target",
    "evaluation",
    "exclusions",
    "mass_balance",
    "physical_threshold_met",
    "visible_reduction",
    "actual_removed",
    "false_completion",
    "simulator",
    "sim_time",
    "source_episode",
    "scenario_seed",
    "seed",
    "eligible",
    "decision",
    "metrics",
    "sample_index",
    "selection_score",
    "reason_code",
}
FORBIDDEN = re.compile('"(' + "|".join(map(re.escape, sorted(BLOCKED))) + ')"\\s*:', re.I)


def verify_messages(messages):
    if messages[:2] != START or messages[-1]["role"] != "assistant":
        raise ValueError("system, instruction or assistant boundary")
    pending = None
    for i, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        if FORBIDDEN.search(text) or "<|" in text or "<tool_" in text:
            raise ValueError("privileged or injected message")
        if pending and role != "tool":
            raise ValueError("missing feedback")
        if role == "tool":
            if not pending or msg["name"] != pending:
                raise ValueError("unpaired feedback")
            pending = None
            json.loads(text)
        elif role == "assistant":
            if msg.get("tool_calls"):
                (call,) = msg["tool_calls"]
                fn = call["function"]
                pending = fn["name"]
                if validate_call(pending, fn["arguments"]) or text:
                    raise ValueError("invalid tool label")
            elif i != len(messages) - 1 or json.loads(text)["status"] not in (
                "completed",
                "unable",
            ):
                raise ValueError("unexpected finish")
        elif role not in ("system", "user"):
            raise ValueError("unknown role")
    return pending or "finish"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def verify_motion_evidence(messages, trace, step):
    """Use source decision metadata only to audit the already rendered window."""
    src = trace[step - 1]
    selection = src["decision"]
    if selection["reason_code"] not in ("traverse_above_rim", "preapproach", "align_intake"):
        return False
    tid = selection["target_id"]
    frame = selection["source_frame_id"]
    target = next(
        t["tool_response"]["samples"][selection["sample_index"]]
        for t in trace[: step - 1]
        if t["frame_id"] == frame
        and t["tool_call"]["name"] == "localize_blood"
        and t["tool_call"]["arguments"]["target_id"] == tid
    )
    seen = False
    last_tcp = None
    for m in messages:
        if m["role"] != "tool" or not isinstance(m["content"], str):
            continue
        reply = json.loads(m["content"])
        if "tcp" in reply:
            last_tcp = reply["tcp"]
        if m["name"] == "get_tcp_pose":
            last_tcp = reply
        if (
            m["name"] == "localize_blood"
            and reply.get("target_id") == tid
            and reply["frame_id"] == frame
        ):
            seen = any(
                math.dist(s["position_world"], target["position_world"]) < 1e-6
                for s in reply.get("samples", [])
            )
    actual = src["observation"]["robot_state"]["tcp"]
    if (
        not seen
        or last_tcp is None
        or any(math.dist(actual[k], last_tcp[k]) > 1e-6 for k in ("position_m", "quaternion_wxyz"))
    ):
        raise ValueError(f"lost measured patch or TCP at step {step}")
    return True


def validate(root=DATA):
    report = load(root / "dataset_report.json")
    audit = load(OUT / "audit.json")
    verified = load(OUT / "branches.json")["verified"]
    rechecks = load(OUT / "rechecks.json")
    splits = split(audit["visual_seeds"])
    if splits != report["splits"] or load(root / "tools.json") != schemas():
        raise ValueError("split/tool registry mismatch")
    encoder = Encoder(root)
    ids = set()
    files = {s: iter(rows(root / f"{s}.jsonl")) for s in ("train", "val")}
    counts = {s: Counter() for s in files}
    origins = {s: Counter() for s in files}
    scenes = {s: set() for s in files}
    rgb = {s: set() for s in files}
    tools = Counter()
    recoveries = Counter()
    finishes = Counter()
    batches = {}
    labels = maximum = verified_motion = 0
    for item in audit["details"]:
        seed = item["seed"]
        if seed not in DEV or item["episode_id"] != f"episode_{seed - 11999:06d}":
            raise ValueError("outside development cohort")
        partition = splits[str(seed)]
        trace = list(rows(VISUAL / item["episode_id"] / "trajectory.jsonl"))
        for meta, (assemble, n) in examples(item, verified, None, rechecks):
            row = next(files[partition], None)
            if row is None or any(row[k] != v for k, v in meta.items()):
                raise ValueError(f"wrong source or split {meta}")
            messages = row["messages"]
            if all(messages != assemble(m) for m in (n, n // 2, 0)):
                raise ValueError(f"history or label not supported by source {meta}")
            key = hashlib.sha256(compact([meta, messages]).encode()).hexdigest()[:24]
            if row["id"] != key or key in ids:
                raise ValueError("altered/duplicate sample")
            ids.add(key)
            scenes[partition].add(seed)
            tool = verify_messages(messages)
            tools[tool] += 1
            if row["origin"] == "visual" and tool in ("move_to_pose", "move_relative"):
                verified_motion += verify_motion_evidence(messages, trace, row["source_step"])
            if tool == "finish":
                finishes[json.loads(messages[-1]["content"])["status"]] += 1
            kind = row["kind"]
            counts[partition][kind] += 1
            origins[partition][row["origin"]] += 1
            if kind == "recovery":
                feedback = [
                    json.loads(m["content"])
                    for m in messages
                    if m["role"] == "tool" and isinstance(m["content"], str)
                ]
                signals = [
                    r.get("error") or r["warning"]
                    for r in feedback
                    if r.get("error") or r.get("warning")
                ]
                if not signals:
                    raise ValueError("unexplained recovery")
                recoveries[signals[-1]] += 1
            for path in images(messages):
                if path not in rgb[partition]:
                    if (
                        not re.fullmatch("images/[0-9a-f]{64}.png", path)
                        or digest(root / path) != (root / path).stem
                    ):
                        raise ValueError(f"invalid RGB file {path}")
                    with Image.open(root / path) as image:
                        image.verify()
                    rgb[partition].add(path)
            span = encoder.layout(messages, verify=True)
            if (
                span != row["layout"]
                or not 0 < span["label_start"] < span["label_end"] < span["tokens"] <= LIMIT
            ):
                raise ValueError("context/assistant boundary")
            if kind == "review" and span["images"] != 2:
                raise ValueError("review missing before/after pair")
            labels += span["label_end"] - span["label_start"]
            maximum = max(maximum, span["tokens"])
            group = (partition, span["images"], kind)
            if group not in batches or span["tokens"] > batches[group]["layout"]["tokens"]:
                batches[group] = row
    if any(next(f, None) is not None for f in files.values()) or scenes["train"] & scenes["val"]:
        raise ValueError("extra rows or scene leakage")
    if (
        counts != report["counts"]
        or origins != report["origins"]
        or maximum != report["max_tokens"]
        or len(ids) != report["samples"]
        or len(rgb["train"] | rgb["val"]) != report["images"]
    ):
        raise ValueError("dataset totals disagree")
    for row in batches.values():
        b = encoder.batch(row)
        if ((b["input_ids"] == encoder.image_id) & (b["labels"] != -100)).any():
            raise ValueError("image supervised")
    result = dict(
        verified=len(ids),
        verified_motion_evidence=verified_motion,
        max_tokens=maximum,
        label_tokens=labels,
        tool_labels=tools,
        recovery_signals=recoveries,
        finish=finishes,
        decoded_batches=len(batches),
        used_scenes={s: len(v) for s, v in scenes.items()},
        overlapping_seeds=0,
        shared_rgb_hashes=len(rgb["train"] & rgb["val"]),
        sha256={
            name: digest(root / name)
            for name in ["train.jsonl", "val.jsonl", "tools.json", "dataset_report.json"]
        },
    )
    dump(OUT / "validation.json", result)
    print(result)
    return result


if __name__ == "__main__":
    validate()
