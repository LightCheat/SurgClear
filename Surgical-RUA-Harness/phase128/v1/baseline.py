"""Read-only, pinned R1/new-development evidence for arm A. Never starts an old pipeline."""

import csv
import hashlib
import json
import platform
from importlib.metadata import version
from statistics import mean

from .common import ADAPTER, R1, ROOT, SEEDS, P, load, record, require, sha
from .metrics import QUERIES, scene

# Do not import closed_loop.protocol or a training runner here: some imports
# create directories. The original hash convention includes comma spacing.
PROTOCOL = "f977fb388dd45219d4437418331d4d0c284095e123c0aed236b7639db9c8f231"


def signature(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _sealed(obj, key):
    require(
        signature({k: v for k, v in obj.items() if k != "fingerprint"})
        == obj["fingerprint"]
        == key,
        "untrusted run manifest",
    )


def _files(base, hashes):
    for name, digest in hashes.items():
        path = base / name
        require(
            path.resolve().is_relative_to(base.resolve()) and sha(path) == digest,
            "file mismatch " + str(path),
        )


def verify_inputs():
    from rua_agent.tool_schema import schemas
    from training.sft.download import BASE, MANIFEST, check
    from training.sft.trajectory_converter import START

    protocol = load(P / "protocol.json")
    _sealed(protocol, PROTOCOL)
    env = protocol["env"]
    old = load(ROOT / "outputs/phase12_5/v1/freeze.json")
    _sealed(old, protocol["previous"])
    require(env == old["recipe"] and START == env["start"], "recipe / system prompt")
    require(env["tools"] == schemas() and len(env["tools"]) == 14, "atomic tools")
    require(
        protocol["T"]
        == old["protocol"]["exact_T"]
        == (ROOT / "phase125/task.txt").read_text().strip(),
        "T",
    )
    _files(ROOT.parent, env["sources"])
    _files(ROOT / "phase125", old["protocol"]["inputs"])
    system = env["system"]
    require(
        platform.python_version() == system["python"]
        and platform.platform() == system["host"],
        "runtime",
    )
    for k, v in system["libraries"].items():
        require(version(k) == v, "library " + k)
    fixed = load(P / "training/fixed.json")
    require(
        fixed["selection"] == "fixed_600" and fixed["hashes"]["R1"] == R1, "step 600"
    )
    adapter_files = load(ADAPTER / "sha256.json")
    require(adapter_files["adapter_model.safetensors"] == R1, "R1 SHA")
    _files(
        ADAPTER,
        {
            name: adapter_files[name]
            for name in (
                "adapter_model.safetensors",
                "adapter_config.json",
                "manifest.json",
            )
        },
    )
    weights = env["weights"]
    require(
        weights["base"] == str(BASE) and weights["manifest"] == MANIFEST,
        "base manifest",
    )
    require(sha(ROOT / "checkpoints/blood_unet.pt") == weights["unet"], "segmentation")
    adapter = load(ADAPTER / "manifest.json")
    require(
        adapter["base"] == str(BASE) and adapter["revision"] == MANIFEST["revision"],
        "base revision",
    )
    cfg = env["config"]
    require(
        cfg["revision"] == MANIFEST["revision"]
        and cfg["max_length"] == 4096
        and cfg["max_new_tokens"] == 220,
        "window",
    )
    require(
        env["generation"]
        == {
            "batch": 1,
            "max_new_tokens": 220,
            "do_sample": False,
            "quant": "nf4_double",
            "dtype": "bfloat16",
            "attention": "sdpa",
            "cache": True,
        },
        "greedy recipe",
    )
    # Force a complete HF file check once, not once per episode.
    for name, info in MANIFEST["files"].items():
        check(BASE / name, info)
    ident = load(P / "versions/evaluation.json")
    require(
        ident["plan"] == PROTOCOL and ident["extra"] == sha(P / "training/fixed.json"),
        "evaluation recipe",
    )
    _files(ROOT / "phase126/v1", ident["files"])
    runs = load(P / "completed/dev/R1.json")
    require(
        runs["key"] == signature([signature(ident), "dev", "R1"]), "R1 development key"
    )
    loads = [load(f) for f in sorted((P / "loads/dev/R1").glob("*.json"))]
    require(
        loads
        and all(
            l["group"] == "R1"
            and l["phase"] == "dev"
            and l["adapter"] == R1
            and l["origin"] == fixed["hashes"]["B0"]
            and l["recipe"] == signature(cfg)
            and not l["trainable"]
            and l["device"] == system["gpu"]
            for l in loads
        ),
        "historical model loads",
    )
    require(
        tuple(x["seed"] for x in protocol["splits"]["new"]) == SEEDS,
        "development seeds",
    )
    identity = {
        "protocol": PROTOCOL,
        "version": env["version"],
        "sources": len(env["sources"]),
        "system": system,
        "adapter": R1,
        "adapter_config": adapter_files["adapter_config.json"],
        "base_revision": MANIFEST["revision"],
        "base_verified_files": len(MANIFEST["files"]),
        "unet": weights["unet"],
        "recipe": signature(cfg),
        "start": signature(START),
        "T": signature(protocol["T"]),
        "tools": signature(schemas()),
        "loads": len(loads),
        "evaluation_key": runs["key"],
        "index": sha(P / "completed/dev/R1.json"),
        "scenes": sha(P / "results/new/scenes.csv"),
    }
    return protocol, runs, identity


def verify_seed(item, protocol, runs, prior):
    seed = item["seed"]
    ref = record(seed)
    p = P / "development/new/R1" / str(seed)
    state = signature(ref["initial"])
    require(
        signature(ref["scene"]) == item["scene_hash"] == ref["initial"]["config"],
        "scene hash",
    )
    require(
        ref["scene"]["seed"] == seed
        and ref["initial"]["pinned"]
        and not (
            ref["initial"]["bleeding"]
            or ref["initial"]["smoke"]
            or ref["scene"]["transport"]
        ),
        "static scene",
    )
    marker = sha(p / "complete.json")
    require(
        marker == runs["items"]["new"][str(seed)] == prior["source"],
        "completion index mismatch",
    )
    require(not (p / "decisions.jsonl").exists(), "shadowing historical interactions")
    manifest = load(p / "complete.json")
    _files(p, manifest["files"])
    require(
        load(p / "initial.json") == ref["initial"]
        and load(p / "scenario.yaml") == ref["scene"],
        "different reset",
    )
    key = {
        "identity": runs["key"],
        "phase": "dev",
        "group": "R1",
        "split": "new",
        "seed": seed,
        "signature": signature(ref),
    }
    recipe = signature(key)
    require(
        load(p / "cache_key.json") == key
        and manifest["key"]
        == {"manifest": recipe, "group": "R1", "state": state, "seed": seed},
        "cache key",
    )
    meta = load(p / "metadata.json")
    require(
        meta["seed"] == seed
        and meta["group"] == "R1"
        and meta["recipe"] == recipe
        and meta["state"] == state
        and meta["limits"] == protocol["env"]["limits"]
        and meta["checkpoint_sha256"] == protocol["env"]["weights"]["unet"],
        "sensor/limits",
    )
    score = load(p / "score.json")
    require(
        score["fingerprint"] == recipe and score["state"] == state, "score identity"
    )
    replay = load(p / "replay.json")
    require(replay["verified"] and replay["same_guard"], "physical replay")
    row = scene(p, "A", seed)
    for k, v in {
        "reached": "reached",
        "legacy": "legacy",
        "success": "success",
        "strict": "strict",
        "unable": "unable",
        "wrong": "wrong",
        "claim": "claim",
        "forced": "forced",
        "reason": "end",
        "clearance": "clearance",
        "review": "review",
        "off": "off",
        "home": "home",
        "executed": "calls",
        "rounds": "rounds",
        "safe_unable": "safe_unable",
        "total_wall_s": "wall_s",
        "input_tokens": "tokens",
        "output_tokens": "generated",
        "inference_s": "inference_s",
        "collision": "collision",
    }.items():
        require(
            str(row[k]) == prior[v], f"published {v} mismatch {row[k]} != {prior[v]}"
        )
    return row, {
        "path": str(p.relative_to(ROOT)),
        "complete": marker,
        "files": len(manifest["files"]),
        "cache": recipe,
        "state": state,
        "scene": item["scene_hash"],
        "verified": True,
        "same_guard": True,
        "scoring_match": True,
    }


def reconcile(rows):
    reached = [x for x in rows if x["reached"]]
    summary = {
        k: sum(x[k] for x in rows)
        for k in (
            "strict",
            "reached",
            "request_limit",
            "executed",
            "rounds",
            "queries",
            "query_s",
            "detect_after_observe",
            "observes",
            "detections",
            "collision",
            *QUERIES,
        )
    }
    summary.update(
        n=len(rows),
        query_share=summary["queries"] / summary["executed"]
        if summary["executed"]
        else None,
    )
    for k in ("clearance", "total_wall_s", "rounds", "executed"):
        summary["mean_" + k] = mean(x[k] for x in rows) if rows else None
    for k in (
        "post90_executed",
        "post90_inference_s",
        "post_gain_executed",
        "post_gain_inference_s",
    ):
        summary["reached_mean_" + k] = mean(x[k] for x in reached) if reached else None
    return summary


def verify():
    """Integrity failures for one episode do not invalidate unrelated scenes."""
    protocol, runs, identity = verify_inputs()
    with (P / "results/new/scenes.csv").open(encoding="utf-8-sig") as f:
        rows = [
            x for x in csv.DictReader(f) if x["model"] == "R1" and x["split"] == "new"
        ]
    checks, accepted, rejected = {}, [], {}
    for item in protocol["splits"]["new"]:
        n = str(item["seed"])
        try:
            (prior,) = [x for x in rows if x["seed"] == n]
            row, result = verify_seed(item, protocol, runs, prior)
        except (
            OSError,
            KeyError,
            IndexError,
            RuntimeError,
            ValueError,
            TypeError,
        ) as exc:
            rejected[n] = f"{type(exc).__name__}: {exc}"
            continue
        checks[n] = result
        accepted.append(row)
    return {
        "eligible": [x["seed"] for x in accepted],
        "rejected": rejected,
        "identity": identity,
        "checks": checks,
        "rows": accepted,
        "summary": reconcile(accepted),
    }
