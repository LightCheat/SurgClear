"""Offline post-hoc viewer for verified trajectories, with relative links and lazy loading.

The viewer has no access to inference objects. Each local script contains one
logical episode. No network, server, duplicated RGB files or movie encoding.
"""

from collections import defaultdict
import json
import os
from pathlib import Path

from .common import OUT, HERE, P, RUN, load, lines, require, sha

WEB = OUT / "viewer"
ARMS = {"branch": ("D", "D1", "D2"), "fresh": ("A", "D", "D1", "D2")}
LOGS = (
    "decisions.jsonl",
    "interactions.jsonl",
    "trajectory.jsonl",
    "post.jsonl",
    "initial.json",
    "snapshot.json",
    "safety.json",
    "evaluation.jsonl",
    "score.json",
    "cleanup.json",
    "metrics.json",
    "replay.json",
    "audit.json",
    "complete.json",
)
SOURCE_NAMES = (
    "PHASE12_8_1.md",
    "protocol.json",
    "manifest.json",
    "scenes.json",
    "selection.json",
    "summary.json",
    "progress.json",
    "events.jsonl",
    "agent_timeline.json",
    "timeline.json",
    "agent1/signals.json",
    "cases.json",
    "preflight.log",
    "agent3/history.json",
    "agent4/test.log",
    "tests.log",
    "test.log",
    "probes.json",
    "revision/receipt.json",
    "revision/reset.json",
    "findings.md",
    "agent2/equivalence.json",
    "paused.json",
    "acceptance.json",
)
FIELDS = (
    "round",
    "command",
    "feedback",
    "executed",
    "step",
    "requests_before",
    "requests_after",
    "image",
    "frame_before",
    "frame_after",
    "start_s",
    "end_s",
    "execution_s",
    "stop",
    "latency_s",
    "context_audit",
    "repeated_period",
    "source_latency_s",
)


def encode(v):
    raw = json.dumps(v, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def put(file, data):
    temp = file.with_suffix(f".{os.getpid()}.part")
    temp.write_text(data, encoding="utf8")
    temp.replace(file)


def folder(stage, group, seed):
    parent = P / "runs" if stage == "branch" and group == "D" else OUT / stage
    return parent / group / str(seed)


def _episode(path, key, row):
    """Preserve ordered model messages, sharing only byte-identical message bodies."""
    tokens = {}
    messages = []
    turns = []
    health = load(path / "replay.json")
    require(health["verified"] and health["same_guard"], f"unverified replay {key}")
    hashes = load(path / "complete.json")["files"]
    initial = load(path / "initial.json")["initial_ml"]
    values = list(lines(path / "post.jsonl"))
    for name in ("decisions.jsonl", "post.jsonl", "initial.json", "replay.json"):
        require(sha(path / name) == hashes[name], f"source mismatch {path / name}")
    frames = {}
    removed = 0.0
    step = 0
    for i, d in enumerate(lines(path / "decisions.jsonl"), 1):
        require(i == d["round"], "decision sequence")
        m = {k: d[k] for k in FIELDS if k in d}
        m["output"] = {
            k: d["output"][k] for k in ("raw_text", "input_tokens", "generated_tokens")
        }
        m["msg"] = []
        m["inputs"] = []
        for msg in d["messages"]:
            sk = encode(msg)
            if sk not in tokens:
                tokens[sk] = len(messages)
                messages.append(msg)
            m["msg"].append(tokens[sk])
            if isinstance(msg["content"], list):
                m["inputs"].extend(
                    b["image"] for b in msg["content"] if b["type"] == "image"
                )
        require(
            all(p in frames for p in m["inputs"]), f"unknown image in input {key}/{i}"
        )
        if d["image"]:
            pic = (path / d["image"]).resolve()
            require(
                pic.is_relative_to(path.resolve()) and sha(pic) == hashes[d["image"]],
                f"image {key}",
            )
            frames[d["image"]] = d["frame_after"]
        prev = removed
        if d["executed"]:
            step += 1
            require(d["step"] == step, "step")
            removed = values[step - 1]["sucked"]
        m.update(clearance=removed / initial, gain=removed - prev)
        turns.append(m)
    require(
        step == len(values) == row["executed"] and len(turns) == row["rounds"],
        f"row mismatch {key}",
    )
    require(abs(removed / initial - row["clearance"]) < 1e-9, f"end volume {key}")
    return dict(key=key, turns=turns, messages=messages, frames=frames)


def build(summary):
    """Only call after audit. No changes to source runs, trajectory or model files."""
    (WEB / "cases").mkdir(exist_ok=True, parents=True)
    catalog = WEB / "sources.json"
    prev = load(catalog) if catalog.is_file() else {}
    version = sha(Path(__file__))
    rebuilt = 0
    index, rows = {}, []
    by_scene = defaultdict(list)
    for stage, valid in ARMS.items():
        for row in summary.get(stage, []):
            n, g = row["seed"], row["group"]
            require(type(n) is int and g in valid, "unexpected row")
            key = f"{stage}_{n}_{g}"
            require(key not in index, "duplicate row")
            path = folder(stage, g, n)
            stamp = sha(path / "complete.json")
            old = prev.get(key, {})
            script = WEB / "cases" / (key + ".js")
            if (
                old.get("version") == version
                and old.get("stamp") == stamp
                and script.is_file()
                and old["hash"] == sha(script)
            ):
                index[key] = old
            else:
                data = _episode(path, key, row)
                put(script, "window.showCase(" + encode(data) + ");\n")
                index[key] = dict(
                    version=version,
                    stamp=stamp,
                    script=str(script.relative_to(WEB)),
                    path=os.path.relpath(path, WEB),
                    files=[f for f in LOGS if (path / f).is_file()],
                    frames=len(data["frames"]),
                    hash=sha(script),
                )
                rebuilt += 1
            rows.append(dict(row, key=key, stage=stage))
            by_scene[(stage, n)].append(row["state"])
    require(
        all(len(set(c)) == 1 for c in by_scene.values()), "different initial states"
    )
    names = dict.fromkeys([*SOURCE_NAMES, *sorted(f.name for f in OUT.glob("*.csv"))])
    links = {
        name: os.path.relpath(OUT / name, WEB)
        for name in names
        if (OUT / name).is_file()
    }
    diagnoses = load(OUT / "cases.json") if (OUT / "cases.json").is_file() else {}
    cases = {
        f"{stage}_{case['seed']}": dict(
            text=case["text"],
            focus=case.get("focus"),
            pairs={
                f"{pair['after']}-{pair['before']}": {
                    key: pair[key]
                    for key in (
                        "first_round",
                        "first_history_round",
                        "first_prompt_round",
                        "text",
                    )
                }
                for pair in case["pairs"]
            },
        )
        for stage in ARMS
        for case in diagnoses.get(stage, [])
        if (stage, case["seed"]) in by_scene
    }
    data = dict(
        run=RUN,
        rows=rows,
        index=index,
        sources=links,
        diagnoses=cases,
        runtime=summary.get("runtime"),
        gates={k: v["gates"] for k, v in summary.get("gates", {}).items()},
        comparisons=summary.get("comparisons", {}),
        selection=summary.get("selection"),
        recommendation=summary.get("recommendation"),
    )
    put(catalog, encode(index))
    put(WEB / "data.js", "window.RESULTS=" + encode(data) + ";\n")
    for name in ("style.css", "app.js", "index.html"):
        put(WEB / name, (HERE / name).read_text(encoding="utf8"))
    return dict(
        page="viewer/index.html",
        cases=len(rows),
        rebuilt=rebuilt,
        frames=sum(x["frames"] for x in index.values()),
    )
