"""Content-addressed per-arm checkpoints. Scores and policy traces precede physical replay."""

import time

from .common import OUT, event, load, once, require, save, sha

# These are the only extra files that may appear after a sealed pre-replay score.
EXTRA = {"ready.json", "complete.json", "replay.json", "audit.json", "row.json"}
CORE = {
    "initial.json",
    "scenario.yaml",
    "cache_key.json",
    "metadata.json",
    "interactions.jsonl",
    "decisions.jsonl",
    "trajectory.jsonl",
    "post.jsonl",
    "evaluation.jsonl",
    "score.json",
    "cleanup.json",
    "metrics.json",
    "safety.json",
    "substeps.npy",
}


def hashes(path, exclude):
    return {
        str(f.relative_to(path)): sha(f)
        for f in sorted(path.rglob("*"))
        if f.is_file() and not f.name.endswith(".tmp") and f.name not in exclude
    }


def lock_score(path, key):
    files = hashes(path, EXTRA)
    require(CORE <= files.keys(), "missing score or trajectory")
    require(load(path / "cache_key.json") == key, "run key")
    once(path / "ready.json", dict(key=key, files=files))


def validate(path, key, kind="complete"):
    marker = load(path / (kind + ".json"))
    files = marker["files"]
    require(
        marker["key"] == key and load(path / "cache_key.json") == key,
        "cache fingerprint mismatch",
    )
    expected = CORE if kind == "ready" else CORE | (EXTRA - {"complete.json"})
    require(expected <= files.keys(), "incomplete file list")
    for name, value in files.items():
        p = path / name
        require(
            p.resolve().is_relative_to(path.resolve())
            and p.is_file()
            and sha(p) == value,
            "cache hash mismatch " + name,
        )
    if kind == "complete":
        replay = load(path / "replay.json")
        require(
            replay["verified"]
            and replay["same_guard"]
            and load(path / "audit.json")["ok"],
            "unverified commit",
        )
    return marker


def commit(path, key):
    validate(path, key, "ready")
    replay = load(path / "replay.json")
    require(
        replay["verified"] and replay["same_guard"] and load(path / "audit.json")["ok"],
        "invalid audit",
    )
    files = hashes(path, {"complete.json"})
    require(
        CORE | (EXTRA - {"complete.json"}) <= files.keys(), "missing post-replay files"
    )
    once(path / "complete.json", dict(key=key, files=files))
    return sha(path / "complete.json")


def archive(p, reason):
    dest = OUT / "interrupted" / p.parent.name / (p.name + "-" + str(time.time_ns()))
    dest.parent.mkdir(parents=True, exist_ok=True)
    p.rename(dest)
    save(dest / "interruption.json", dict(reason=reason, utc_s=time.time()))
    event("isolated", path=str(dest.relative_to(OUT)), reason=reason)


def recover(path, key):
    if (path / "complete.json").is_file():
        validate(path, key)
        return "committed"
    if (path / "ready.json").is_file():
        validate(path, key, "ready")
        return "replay"
    if (path / "metrics.json").is_file():
        require(load(path / "cache_key.json") == key, "partial identity mismatch")
        score = load(path / "score.json")
        m = load(path / "metrics.json")
        require(
            all(m[k] == v for k, v in score.items())
            and m["fingerprint"] == key["fingerprint"],
            "orphaned result differs",
        )
        lock_score(path, key)
        return "replay"
    if path.exists():
        archive(path, "no completed pre-replay record; reschedule exact input")
    return "run"
