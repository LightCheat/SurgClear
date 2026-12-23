"""Versioned, model-neutral records. Evaluation channels never enter the tool view."""

import json
from pathlib import Path

VERSION = 1
INSTRUCTION = "清除当前手术区域内的可见积血，避免组织碰撞，结束时关闭吸引并撤离。"
PRIVATE = {
    "removed_ml",
    "last_removed_ml",
    "total_removed_ml",
    "mean_flow_ml_s",
    "remaining_ml",
    "suction_ml",
    "volume_ml",
    "emitted_ml",
    "overflow_ml",
    "truth_pixels",
    "oracle_decision",
    "ground_truth",
}


def public(value):
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items() if k not in PRIVATE}
    if isinstance(value, list):
        return [public(v) for v in value]
    return value


def dump(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    temp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write_line(stream, data):
    stream.write(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )
    stream.flush()


def rows(path):
    with Path(path).open(encoding="utf8") as src:
        for line in src:
            yield json.loads(line)
