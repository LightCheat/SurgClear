"""Local v2 only. Verify all spans and provenance before creating the training run."""

import os
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

from .download import BASE, MANIFEST, ROOT, check

for lib in ("sft", "training"):
    sys.path.insert(0, str(ROOT / ".runtime" / lib))
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    WANDB_DISABLED="true",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TOKENIZERS_PARALLELISM="false",
    MPLCONFIGDIR=str(ROOT / ".runtime/mpl"),
)
from rua_agent.tool_schema import schemas
from trajectory_collection.trajectory_schema import dump, load, rows

from .data_validator import digest, verify_messages
from .encoding import Encoder, images

DATA = ROOT / "sft_dataset/sft_v2"
HERE = Path(__file__).resolve().parent
HOME = ROOT / "outputs/training"
KINDS = ["normal", "spatial", "recovery", "review", "termination"]


def config(mode):
    def get(name):
        return yaml.safe_load((HERE / "configs" / name).read_text())

    cfg = get(mode + ".yaml")
    if "inherits" in cfg:
        cfg = {**get(cfg.pop("inherits")), **cfg}
    if (
        cfg["model"] != MANIFEST["repo"]
        or cfg["revision"] != MANIFEST["revision"]
        or DATA != ROOT / cfg["dataset"]
    ):
        raise ValueError("wrong model or dataset")
    if (
        cfg["sampling"] != "natural"
        or cfg["packing"]
        or cfg["use_cache"]
        or cfg["fp16"]
        or cfg["batch_size"] != 1
        or cfg["eval_batch_size"] != 1
        or cfg["compute_dtype"] != "bfloat16"
    ):
        raise ValueError("unsupported training regime")
    return cfg


def select(items, n, seed, visual=False):
    rng = random.Random(seed)
    indices = []
    for k in KINDS:
        pool = [
            i
            for i, r in enumerate(items)
            if r["kind"] == k and (not visual or r["layout"]["images"])
        ]
        indices.extend(rng.sample(pool, n))
    return indices


def plans(train, val, cfg):
    rng = random.Random(cfg["seed"])
    orders = []
    for _ in range(cfg["epochs"]):
        a = list(range(len(train)))
        rng.shuffle(a)
        if "steps" in cfg:
            # Include extremes and both RGB modes, and draw the rest without replacement.
            required = select(train, 1, cfg["seed"], True)
            for n in [0, 1, 2]:
                candidates = [i for i in a if train[i]["layout"]["images"] == n]
                for f in [min, max]:
                    required.append(f(candidates, key=lambda i: train[i]["layout"]["tokens"]))
            a = list(dict.fromkeys(required + a))[: cfg["steps"] * cfg["accumulate"]]
            rng.shuffle(a)
        orders.append(a)
    generation = select(val, cfg["generation_per_kind"], cfg["seed"] + 3, True)
    if "steps" not in cfg:
        # Fix the qualitative panel before the first update, independently of model output.
        # Include an actual end decision as well as the preceding checks.
        finishes = [
            i
            for i, r in enumerate(val)
            if r["kind"] == "termination"
            and r["layout"]["images"]
            and not r["messages"][-1].get("tool_calls")
        ]
        if not set(finishes).intersection(generation):
            generation[-2] = random.Random(cfg["seed"] + 4).choice(finishes)
    return dict(
        epochs=orders,
        subset=select(val, cfg["intermediate_per_kind"], cfg["seed"] + 2),
        generation=generation,
    )


def hashes():
    expected = load(ROOT / "outputs/sft_v2/integrity.json")["sha256"]
    if expected != load(DATA / "dataset_report.json")["verified"]["sha256"]:
        raise ValueError("integrity mismatch")
    for name, h in expected.items():
        if digest(DATA / name) != h:
            raise ValueError("changed " + name)
    if load(DATA / "tools.json") != schemas():
        raise ValueError("registry mismatch")
    return expected


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    cfg = config("sft_v0")
    h = hashes()
    for name, info in MANIFEST["files"].items():
        check(BASE / name, info)
    print("local checkpoint and v2 files verified", flush=True)
    meta = load(DATA / "dataset_report.json")
    entries = load(DATA / "split_manifest.json")["episodes"]
    roster = {e["episode"]: e for e in entries}
    if (
        len(roster) != 100
        or len({e["seed"] for e in entries}) != 100
        or Counter(e["split"] for e in entries) != {"train": 80, "validation": 20}
    ):
        raise ValueError("bad split")
    enc = Encoder(DATA)
    audit = {}
    image_partition = {}
    ids = set()
    samples = []
    for part, n in [("train", 8795), ("validation", 2242)]:
        data = list(rows(DATA / (part + ".jsonl")))
        if len(data) != n or Counter(r["kind"] for r in data) != meta["counts"][part]:
            raise ValueError(part)
        chosen = set(select(data, 5, cfg["seed"] + 1)) if part == "train" else set()
        effective = []
        lengths = []
        for i, r in enumerate(data):
            rec = roster[r["episode"]]
            if not (
                r["seed"] == rec["seed"]
                and 310000 <= r["seed"] < 400000
                and r["split"] == rec["split"] == part
                and r["id"] not in ids
            ):
                raise ValueError("source/split")
            ids.add(r["id"])
            m = r["messages"]
            verify_messages(m)
            span = enc.layout(m, verify=True)
            if (
                span != r["layout"]
                or not 0
                < span["label_start"]
                < span["label_end"]
                < span["tokens"]
                <= cfg["max_length"]
            ):
                raise ValueError(r["id"])
            effective.append(span["label_end"] - span["label_start"])
            lengths.append(span["tokens"])
            for p in images(m):
                path = DATA / p
                if p not in image_partition:
                    if path.parent != DATA / "images" or digest(path) != path.stem:
                        raise ValueError(p)
                    image_partition[p] = part
                elif image_partition[p] != part:
                    raise ValueError("shared image")
            if i in chosen:
                b = enc.batch(r)
                v = b["labels"][0]
                active = v != -100
                if (
                    int(active.sum()) != effective[-1]
                    or (active & (b["input_ids"][0] == enc.image_id)).any()
                ):
                    raise ValueError("bad mask")
                samples.append(
                    dict(
                        **r,
                        processor_length=int(v.numel()),
                        actual_supervised_text=enc.tok.decode(v[active]),
                        effective_tokens=int(active.sum()),
                        truncated=False,
                        paired=True,
                        format_ok=True,
                        future_leak=False,
                    )
                )
            if i % 1000 == 0:
                print(part, i, flush=True)
        audit[part] = dict(
            n=n,
            labels=sum(effective),
            min_labels=min(effective),
            max_labels=max(effective),
            tokens=sum(lengths),
            max_length=max(lengths),
            counts=meta["counts"][part],
        )
    if len(samples) != 25 or len(image_partition) != 557:
        raise ValueError("coverage")
    dump(root / "mask_examples.json", samples)
    dump(
        root / "preflight.json",
        dict(
            splits=audit,
            sha256=h,
            images=len(image_partition),
            sampled=Counter(s["kind"] for s in samples),
            model=MANIFEST["revision"],
            verified=True,
        ),
    )
    print(audit)


if __name__ == "__main__":
    prepare(HOME / sys.argv[1])
