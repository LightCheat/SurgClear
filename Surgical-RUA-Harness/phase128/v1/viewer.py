"""Build a local report from committed trajectories. One lazy script per scene.

The browser needs no server or network. Image links and raw logs refer to
their original files. Model text is treated as data, never as HTML.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

from .common import HERE, OUT, RUN, SEEDS, SWITCH, folder, lines, load, require, sha

WEB = OUT / "viewer"
LINKS = (
    "PHASE12_8.md",
    "protocol.json",
    "manifest.json",
    "agent_timeline.json",
    "events.jsonl",
    "progress.json",
    "summary.json",
    "scenes.csv",
    "pairs.csv",
    "diagnostics.json",
    "baseline.json",
    "probes.json",
    "interpretation.md",
    "distributions.csv",
    "index.csv",
    "composites.csv",
    "baseline_audit.json",
    "interface_probe/replay.json",
    "review/first_panel.json",
    "review/endpoints.json",
    "preflight_tests.log",
    "final_tests.log",
    "paused.json",
    "acceptance/30.json",
    "delivery.json",
)
RAW = (
    "decisions.jsonl",
    "interactions.jsonl",
    "trajectory.jsonl",
    "score.json",
    "metrics.json",
    "replay.json",
    "complete.json",
    "cleanup.json",
)
ATOM_FIELDS = (
    "source",
    "substep_index",
    "step",
    "command",
    "feedback",
    "executed",
    "charged",
    "frame_before",
    "frame_after",
    "start_s",
    "end_s",
    "execution_s",
    "image",
    "stop",
)


def encode(data):
    # Escaping angle brackets keeps arbitrary model strings inert, including
    # when a case script is copied into an HTML document for debugging.
    return (
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def put(path, text):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _select(row, keys):
    return {k: row[k] for k in keys if k in row}


def _episode(path, row, key):
    atoms = defaultdict(list)
    images = []
    for event in lines(path / "interactions.jsonl"):
        atom = _select(event, ATOM_FIELDS)
        atom.setdefault("source", "model")
        atom.setdefault("substep_index", 1)
        atom.setdefault("charged", int("name" in (atom["command"] or {})))
        if atom["image"]:
            rgb = Path(atom["image"])
            require(
                rgb.parent == Path("rgb")
                and rgb.suffix == ".png"
                and rgb.stem.isdigit()
                and (path / rgb).is_file(),
                "invalid RGB reference",
            )
            images.append(
                {
                    "round": event["round"],
                    "image": str(rgb),
                    "frame": atom["frame_after"],
                }
            )
        atoms[event["round"]].append(atom)
    source = path / "decisions.jsonl"
    if not source.is_file():
        source = path / "interactions.jsonl"
    turns = []
    for d in lines(source):
        require(d["round"] == len(turns) + 1, f"missing model decision in {key}")
        children = atoms.pop(d["round"])
        require(
            [a["substep_index"] for a in children] == list(range(1, len(children) + 1)),
            "invalid child order",
        )
        turns.append(
            {
                **_select(
                    d,
                    (
                        "round",
                        "command",
                        "latency_s",
                        "start_s",
                        "end_s",
                        "stop",
                        "frame_before",
                        "frame_after",
                        "requests_before",
                        "requests_after",
                    ),
                ),
                "output": _select(
                    d["output"],
                    ("raw_text", "text", "input_tokens", "generated_tokens"),
                ),
                "context": d.get("context_audit", {}),
                "atoms": children,
                "composite": d.get("composite"),
            }
        )
    require(len(turns) == row["rounds"] and not atoms, f"incomplete trace {key}")
    require(
        sum(a["charged"] for d in turns for a in d["atoms"]) == row["requests"],
        "request counter differs",
    )
    require(
        sum(a["executed"] for d in turns for a in d["atoms"]) == row["executed"],
        "sent counter differs",
    )
    result = load(path / "metrics.json")
    replay = load(path / "replay.json")
    require(replay["verified"] and replay["same_guard"], "unverified episode")
    return {
        "key": key,
        "turns": turns,
        "frames": images,
        "replay": replay,
        "metrics": _select(
            result,
            (
                "initial_ml",
                "removed_ml",
                "remaining_ml",
                "balance_error_ml",
                "conditions",
                "model_finish",
                "flags",
                "watchdog_calls",
                "failures",
            ),
        ),
    }


def build(rows, summary, diagnostics):
    """Materialize only new traces. The caller supplies rows after cache verification."""
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "cases").mkdir(exist_ok=True)
    baseline = load(OUT / "baseline.json")
    prior = load(WEB / "sources.json") if (WEB / "sources.json").is_file() else {}
    version = sha(Path(__file__))
    rebuilt = 0
    index = {}
    for row in rows:
        seed, group = row["seed"], row["group"]
        key = f"{group}_{seed}"
        require(key not in index, "duplicate episode")
        path = folder(seed, group, baseline)
        script = WEB / "cases" / f"{key}.js"
        token = sha(path / "complete.json")
        old = prior.get(key, {})
        if (
            old.get("complete") != token
            or old.get("version") != version
            or not script.is_file()
            or old.get("bytes") != script.stat().st_size
        ):
            payload = _episode(path, row, key)
            put(script, "window.ruaTrace(" + encode(payload) + ");\n")
            rebuilt += 1
        index[key] = {
            "dir": os.path.relpath(path, WEB),
            "files": [n for n in RAW if (path / n).is_file()],
            "script": str(script.relative_to(WEB)),
            "version": version,
            "complete": token,
            "bytes": script.stat().st_size,
            "historical": group == "A" and seed in baseline["eligible"],
        }
    progress = load(OUT / "progress.json") if (OUT / "progress.json").is_file() else {}
    data = {
        "run": RUN,
        "seeds": SEEDS,
        "switches": SWITCH,
        "rows": rows,
        "progress": progress,
        "summary": summary,
        "index": index,
        "files": [name for name in LINKS if (OUT / name).is_file()],
        "diagnostic_keys": sorted(diagnostics or {}),
    }
    put(WEB / "sources.json", encode(index))
    put(WEB / "data.js", "window.ruaData=" + encode(data) + ";\n")
    for name in ("style.css", "app.js", "index.html"):
        put(WEB / name, (HERE / name).read_text(encoding="utf-8"))
    return {
        "page": str((WEB / "index.html").relative_to(OUT)),
        "cases": len(index),
        "rebuilt": rebuilt,
    }
