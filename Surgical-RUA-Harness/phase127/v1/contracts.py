"""Shared v1 contracts. All writable paths are relative to a private run."""
import json
import math
import os
import re
import stat
from pathlib import Path
from typing import TypedDict

SCHEMA_VERSION = "12.7.v1"
H = Path(__file__).absolute().parents[2]
BASE = H / "outputs/phase12_7/v1"
NAMES = ("scenes.csv", "events.jsonl", "context_cost.csv", "main_done.json")
LIMIT = 2 * 1024 * 1024
STATUS = ("queued", "running", "success", "failed", "interrupted", "blocked")
KINDS = ("start", "start_case", "done", "complete", "cache_hit", "commit",
         "failed", "skipped", "unknown", "release_after_commit",
         "independent_load", "panel_complete", "model_ready")


class Event(TypedDict):
    source: str
    stage: str
    group: str
    split: str
    task_id: str
    event: str
    time_s: float
    attempt: int


def valid_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
        raise ValueError("invalid ID")
    return value


def directories(path: Path) -> Path:
    """Check directory ancestry top down without resolving (following) links."""
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe directory")
    for item in (*reversed(path.parents), path):
        if not stat.S_ISDIR(item.lstat().st_mode):
            raise ValueError("unsafe directory or symlink")
    return path


def run_path(run_id: str, *, create=False) -> Path:
    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}", run_id):
        raise ValueError("invalid run_id")
    dest = directories(BASE) / run_id
    if create:
        dest.mkdir(mode=0o700)
    return directories(dest)


def guard_queue(root) -> Path:
    path = Path(root)
    if not path.is_relative_to(BASE) or ".." in path.parts:
        raise ValueError("queue outside sandbox")
    parts = path.relative_to(BASE).parts
    if len(parts) < 3 or parts[1] not in ("tmp", "queue_demo", "demos"):
        raise ValueError("invalid queue location")
    run_path(parts[0])
    return directories(path)


def safe_path(root, name: str) -> Path:
    """A single leaf in an already trusted directory. Never follow links."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", name):
        raise ValueError("invalid filename")
    p = directories(Path(root)) / name
    try:
        s = p.lstat()
    except FileNotFoundError:
        return p
    if stat.S_ISDIR(s.st_mode) or (stat.S_ISREG(s.st_mode) and s.st_nlink == 1):
        return p
    raise ValueError("unsafe file")


def read_bytes(path: Path, limit=LIMIT) -> bytes:
    p = safe_path(path.parent, path.name)
    info = p.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError(f"not a small file: {p.name}")
    with open(os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        if os.fstat(f.fileno()) != info:
            raise ValueError("input changed")
        data = f.read(limit+1)
    if not data or len(data) != info.st_size:
        raise ValueError("empty or changed input")
    return data


def dumps(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n"


def write_new(root, name, content):
    p = safe_path(root, name)
    data = content if isinstance(content, bytes) else content.encode("utf-8")
    if len(data) > LIMIT:
        raise ValueError("artifact too large")
    with p.open("xb") as f:
        f.write(data)
    return p


def parse_events(text: str) -> tuple[list[dict], list[dict]]:
    events, issues = [], []
    for n, line in enumerate(text.splitlines(), 1):
        try:
            obj = json.loads(line)
            dumps(obj)
            if not isinstance(obj, dict) or not isinstance(obj.get("event"), str):
                raise ValueError("invalid event")
            t = obj.get("time", obj.get("utc_s", obj.get("time_s")))
            if type(t) not in (int, float) or not math.isfinite(t):
                raise ValueError("invalid timestamp")
            events.append(obj)
        except (ValueError, OverflowError, RecursionError) as exc:
            issues.append({"line": n, "reason": str(exc)})
    return events, issues
