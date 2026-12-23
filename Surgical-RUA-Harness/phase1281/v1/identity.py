"""Read-only receipts for exactly the archived 30 development D trajectories."""

import csv
import hashlib
import json
from itertools import islice
from .common import (
    ROOT,
    P,
    OUT,
    ADAPTER,
    R1,
    SEEDS,
    load,
    lines,
    record,
    require,
    save,
    sha,
    sig,
)


def source(seed):
    require(type(seed) is int and seed in SEEDS, "unknown development seed")
    return P / "runs/D" / str(seed)


def signature(value):
    # Same JSON whitespace as benchmark.scenes.signature (not the compact cache key).
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def prefix_digest(seed, k):
    """Cover only prefix decisions and RGBs. Never fetch a future command."""
    require(type(k) is int and 1 <= k <= 256, "invalid split")
    path = source(seed)
    digest = hashlib.sha256()
    digest.update(
        sig([seed, k, sha(path / "initial.json"), sha(path / "scenario.yaml")]).encode()
    )
    count = 0
    with (path / "decisions.jsonl").open("rb") as f:
        for count, raw in enumerate(islice(f, k), 1):
            d = json.loads(raw)
            require(d["round"] == count and not d["stop"], "invalid archived prefix")
            digest.update(raw)
            if d["image"]:
                require(d["image"] == f"rgb/{d['frame_after']:06d}.png", "RGB path")
                digest.update(sha(path / d["image"]).encode())
    require(count == k, "short prefix")
    return digest.hexdigest()


def _match(base, hashes):
    for rel, digest in hashes.items():
        path = base / rel
        require(
            path.resolve().is_relative_to(base.resolve()) and sha(path) == digest,
            f"receipt drift {rel}",
        )


def verify_history():
    from phase128.v1.storage import validate

    receipt = load(P / "review/final.json")
    require(
        receipt["verified"]
        and receipt["run"] == P.name
        and receipt["prior_scores_agree"]
        and receipt["same_guard"]
        and receipt["coverage"]["index"] == 150
        and not receipt["pending"],
        "historical acceptance",
    )
    _match(P, receipt["files"])
    _match(ROOT / "phase128/v1", receipt["source_sha256"])
    manifest = load(P / "manifest.json")
    require(
        manifest["fingerprint"]
        == sig({k: v for k, v in manifest.items() if k != "fingerprint"}),
        "manifest mismatch",
    )
    _match(
        P, {str((ROOT / k).relative_to(P)): v for k, v in manifest["inputs"].items()}
    )
    cfg = load(P / "protocol.json")
    require(
        sha(ADAPTER / "adapter_model.safetensors") == R1 == cfg["model"]["weight"]
        and sha(ADAPTER / "adapter_config.json") == cfg["info"]["adapter_config"],
        "adapter receipt",
    )
    require(tuple(cfg["seeds"]) == SEEDS, "unexpected development set")
    with (P / "index.csv").open(encoding="utf-8-sig") as f:
        entries = list(csv.DictReader(f))
    require(
        len(entries) == len({(r["group"], int(r["seed"])) for r in entries}) == 150,
        "archive coverage",
    )
    result = {}
    for r in entries:
        if r["group"] != "D":
            continue
        seed = int(r["seed"])
        path = source(seed)
        require(
            ROOT / r["folder"] == path and r["marker"] == sha(path / "complete.json"),
            "D marker",
        )
        state = record(seed)
        key = dict(
            manifest=manifest["fingerprint"],
            seed=seed,
            group="D",
            state=sig(state),
            features=dict(state=False, composite=False, progress=True),
        )
        key["fingerprint"] = sig(key)
        marker = validate(path, key)
        hashes = marker["files"]
        require(
            r["key"] == hashes["cache_key.json"]
            and r["replay"] == hashes["replay.json"]
            and r["score"] == hashes["score.json"],
            "index references",
        )
        initial = load(path / "initial.json")
        scene = load(path / "scenario.yaml")
        meta = load(path / "metadata.json")
        require(
            sig(state) == manifest["case_signatures"][str(seed)]
            and state == dict(seed=seed, scene=scene, initial=initial)
            and signature(scene) == initial["config"]
            and signature(initial) == meta["state"]
            and meta["checkpoint_sha256"] == cfg["info"]["unet"]
            and meta["limits"] == cfg["budget"]
            and meta["recipe"] == key["fingerprint"],
            "D initial identity",
        )
        replay = load(path / "replay.json")
        stats = load(path / "audit.json")
        require(
            replay["calls"] == stats["executed"] == int(r["replayed_atoms"])
            and replay["frames"] == stats["frames"] == int(r["frames"])
            and stats["rounds"] == sum(1 for _ in lines(path / "decisions.jsonl")),
            "D replay coverage",
        )
        result[str(seed)] = dict(
            verified=True,
            same_guard=True,
            files=len(hashes),
            state=key["state"],
            marker=r["marker"],
            scene=initial["config"],
            initial=meta["state"],
            decisions=hashes["decisions.jsonl"],
            rounds=stats["rounds"],
            calls=replay["calls"],
            frames=replay["frames"],
            replay=r["replay"],
        )
    require(set(result) == set(map(str, SEEDS)), "D count")
    return result


if __name__ == "__main__":
    rows = verify_history()
    save(OUT / "agent2/history.json", rows)
    print(
        {
            k: sum(v[k] for v in rows.values())
            for k in ("files", "rounds", "calls", "frames")
        }
    )
