"""Incremental CPU-only inspection of sealed prompts. No inference or simulation.

Replay only the public feedback projection into a fresh policy. Use each turn's
stored model input solely as an equality target. Archived input IDs are not
available; reconstruct them with the frozen processor and compare against a
second, explicit image-pad expansion, plus the archived real input length.
"""

from itertools import islice
import csv
import hashlib
import json
import os
from pathlib import Path
import time

from .common import OUT, P, lines, load, require, save, sha, sig
from .identity import source

DEST = OUT / "agent2/receipts"
PUBLIC = (
    "decision_id",
    "round",
    "command",
    "feedback",
    "executed",
    "frame_before",
    "frame_after",
    "step",
    "requests_before",
    "requests_after",
    "image",
    "repeated_period",
    "start_s",
    "end_s",
    "stop",
)
PROOF = ("messages", "context_audit", "output")


def compare_fields(actual, reference, fields, where):
    for key in fields:
        require(sig(actual[key]) == sig(reference[key]), f"{where}: {key}")


def cache_key(stage, group, seed, marker, reference, protocol):
    return dict(
        stage=stage,
        group=group,
        seed=seed,
        complete=marker,
        reference=reference,
        version=sha(Path(__file__)),
        protocol=protocol,
    )


def cached(path, key):
    if not path.is_file():
        return False
    item = load(path)
    if item.get("key") != key:
        return False
    require(
        item.get("verified")
        and item.get("digest") == sig({k: v for k, v in item.items() if k != "digest"}),
        "receipt modified",
    )
    return True


def check_image_inputs(enc, prompt, prior, seed):
    from PIL import Image
    from phase128.v1.audit import clean_text
    from .fork import tokens

    paths = clean_text(prompt, seed)
    require(all(isinstance(s, str) and s in prior for s in paths), "unseen image")
    rgb = []
    for rel in paths:
        with Image.open(enc.root / rel) as frame:
            rgb.append(frame.convert("RGB"))
    wire = enc.render(prompt, True)
    require(
        str(seed) not in wire and "/home/" not in wire and "rgb/" not in wire,
        "private label in template",
    )
    tensors = enc.processor(text=[wire], images=rgb or None, return_tensors="pt")
    ids = tensors["input_ids"][0].tolist()
    require(ids == tokens(enc, prompt), "native visual token mismatch")
    digests = {
        k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()
        for k, v in tensors.items()
    }
    return dict(
        input_tokens=len(ids),
        wire=sig(wire),
        tensors=digests,
        images=[prior[s] for s in paths],
    )


def reconstruct(path, key, cfg, reference):
    from .policy import make
    from .execution import budget
    from .metrics import trigger
    from phase128.v1.policy import projection
    from phase128.v1.audit import decode

    seed, group = key["seed"], key["group"]
    live = make(path, group)
    require(live.enc.tools == cfg["schema14"], "schema drift")
    k = load(path / "cache_key.json")["k"]
    atoms = list(lines(path / "interactions.jsonl"))
    detected = trigger(atoms)
    prefix = k if k else (detected["k"] or len(atoms)) if reference else 0
    ref = []
    if reference:
        ref = list(islice(lines(reference / "interactions.jsonl"), prefix))
        require(len(ref) == prefix, "short D prefix")
        if k:
            require(
                k == detected["k"] and detected == cfg["triggers"][str(seed)],
                "archived trigger",
            )
    observed = {}
    steps = []
    charged = 0
    pairs = zip(atoms, lines(path / "decisions.jsonl"), strict=True)
    for i, (a, d) in enumerate(pairs, 1):
        require(
            i == a["round"] == a["decision_id"] and a["requests_before"] == charged,
            "decision ordering",
        )
        # No command or observation from this decision has reached live yet.
        prompt = live.prompt()
        require(prompt[0]["content"].endswith(cfg["T"]), "T missing")
        require(
            prompt == d["messages"] and live.audit == d["context_audit"], f"rebuild {i}"
        )
        if group == "A":
            require(
                live.audit["arm"] == "T" and not live.audit["feedback"],
                "unexpected A intervention",
            )
        if group in ("D1", "D2"):
            expected = detected["k"] if detected["k"] and i > detected["k"] else None
            require(
                live.tracker.k == live.audit.get("trigger_k") == expected,
                "signal activation",
            )
        check = check_image_inputs(live.enc, prompt, observed, seed)
        require(
            0
            < check["input_tokens"]
            == d["output"]["input_tokens"]
            == live.audit["final_tokens"]
            <= 3876,
            "input length",
        )
        compare_fields(a, d, PUBLIC + PROOF, "atom/decision")
        require(decode(a["output"]) == a["command"], "action decode")
        ids = a["output"]["token_ids"]
        require(
            live.enc.tok.decode(ids, skip_special_tokens=False)
            == a["output"]["raw_text"]
            and live.enc.tok.decode(ids, skip_special_tokens=True)
            == a["output"]["text"],
            "output tokens",
        )
        if i <= prefix:
            compare_fields(a, ref[i - 1], PUBLIC + PROOF + ("charged",), "D prefix")
        if a["image"]:
            rel = a["image"]
            require(
                a["executed"]
                and rel == f"rgb/{a['frame_after']:06d}.png"
                and rel not in observed,
                "image provenance",
            )
            observed[rel] = sha(path / rel)
            if i <= prefix:
                require(observed[rel] == sha(reference / rel), "D prefix image")
        charged += a["charged"]
        require(
            a["requests_after"] == charged
            and charged <= 240
            and bool(a["stop"]) == (i == len(atoms)),
            "budget or stop",
        )
        steps.append(
            dict(
                round=i,
                **check,
                command=sig(a["command"]),
                memory=sig(live.audit),
                dropped=len(live.audit["removed_turns"]),
                prefix=i <= prefix,
            )
        )
        if hasattr(live, "update"):
            live.update(
                dict(projection(a), stop=a["stop"]), budget(i, charged, a["end_s"])
            )
        if not a["stop"]:
            live.record(a["command"], a["feedback"], a["frame_after"], a["image"])
    require(len(steps) > k and len(atoms) == len(steps), "empty suffix")
    return dict(
        rounds=len(steps),
        generated=len(steps) - k,
        comparison_prefix=prefix,
        trigger=detected,
        frames=len(observed),
        cropped=sum(bool(s["dropped"]) for s in steps),
        max_tokens=max(s["input_tokens"] for s in steps),
        steps=steps,
    )


def scan():
    from .protocol import verify, key as case_key
    from .storage import validate

    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "", "disable CUDA before receipt scan"
    )
    started = time.time()
    cfg = verify()
    with (P / "index.csv").open(encoding="utf-8-sig") as f:
        archive = {
            int(r["seed"]): r["marker"] for r in csv.DictReader(f) if r["group"] == "D"
        }
    plan = [("branch", g, n) for g, n in cfg["branch_order"]]
    plan.extend(
        ("fresh", g, c["seed"]) for c in cfg["fresh"] for g in ("A", "D", "D1", "D2")
    )
    checked = hits = 0
    waiting = []
    for stage, g, n in plan:
        path = OUT / stage / g / str(n)
        if not (path / "complete.json").is_file():
            continue
        begin = time.time()
        reference = None
        marker = None
        if stage == "branch":
            reference = source(n)
            marker = sha(reference / "complete.json")
            require(archive[n] == marker, "historical D marker")
        elif g in ("D1", "D2"):
            reference = OUT / stage / "D" / str(n)
            if not (reference / "complete.json").is_file():
                waiting.append([g, n])
                continue
            marker = sha(reference / "complete.json")
        validate(path, case_key(cfg, stage, g, n))
        key = cache_key(stage, g, n, sha(path / "complete.json"), marker, cfg["digest"])
        dest = DEST / f"{stage}_{g}_{n}.json"
        if cached(dest, key):
            hits += 1
            continue
        if reference:
            hashes = load(reference / "complete.json")["files"]
            require(
                sha(reference / "interactions.jsonl") == hashes["interactions.jsonl"],
                "D source altered",
            )
        data = reconstruct(path, key, cfg, reference)
        result = dict(
            verified=True, key=key, started=begin, seconds=time.time() - begin, **data
        )
        save(dest, dict(**result, digest=sig(result)))
        checked += 1
        print(json.dumps({k: v for k, v in result.items() if k != "steps"}), flush=True)
    return dict(
        checked=checked,
        cached=hits,
        waiting_for_D=waiting,
        elapsed_s=time.time() - started,
    )


if __name__ == "__main__":
    print(json.dumps(scan()))
