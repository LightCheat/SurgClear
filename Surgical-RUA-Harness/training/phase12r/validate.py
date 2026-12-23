"""Validate the entire v2 corpus, including native Qwen multimodal and padding boundaries."""

import json
from collections import Counter

import numpy as np

from rua_agent.tool_schema import schemas
from training.sft.data_validator import verify_messages
from training.sft.encoding import LIMIT, Encoder, images
from trajectory_collection.trajectory_schema import dump, load, rows

from .dataset import MIX, Windows, digest, generate
from .safety import DATA, EX, OUT, ROOT
from .split import pixels, sha


class Collator:
    """Right-padded causal tokens and image patches flattened in sample order."""

    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, items):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        native = [self.encoder.batch(row) for row in items]
        result = {}
        for key, pad in (
            ("input_ids", self.encoder.tok.pad_token_id),
            ("attention_mask", 0),
            ("mm_token_type_ids", 0),
            ("labels", -100),
        ):
            result[key] = pad_sequence(
                [x[key][0] if key in x else torch.zeros_like(x["input_ids"][0]) for x in native],
                batch_first=True,
                padding_value=pad,
            )
        for key in ("pixel_values", "image_grid_thw"):
            values = [x[key] for x in native if key in x]
            if values:
                result[key] = torch.cat(values)
        for i, (item, b) in enumerate(zip(items, native, strict=True)):
            n = item["layout"]["tokens"]
            lo, hi = item["layout"]["label_start"], item["layout"]["label_end"]
            labels = result["labels"][i]
            ids = result["input_ids"][i]
            keep = torch.arange(len(ids))
            expected = (keep >= lo) & (keep < hi)
            if not (
                torch.equal(labels != -100, expected)
                and torch.equal(labels[expected], ids[expected])
                and torch.equal(ids[:n], b["input_ids"][0])
                and int(result["attention_mask"][i].sum()) == n
                and (labels[ids == self.encoder.image_id] == -100).all()
            ):
                raise ValueError("invalid native mask")
        if "pixel_values" in result:
            grid = result["image_grid_thw"]
            patches = int(grid.prod(dim=1).sum())
            if (
                grid.shape[0] != sum(x["layout"]["images"] for x in items)
                or patches != result["pixel_values"].shape[0]
                or patches // self.encoder.processor.image_processor.merge_size**2
                != int((result["input_ids"] == self.encoder.image_id).sum())
            ):
                raise ValueError("misaligned image grid")
        return result


def run():
    manifest = load(DATA / "split_manifest.json")
    source = load(EX / "manifests/split.json")
    if {k: manifest[k] for k in source} != source or load(DATA / "tools.json") != schemas():
        raise ValueError("provenance changed")
    report = load(DATA / "dataset_report.json")
    if (
        report["mix"] != MIX
        or MIX != load(ROOT / "sft_dataset/dataset_report.json")["suggested_sampling"]
    ):
        raise ValueError("sampling proportions changed")
    enc = Encoder(DATA)
    w = Windows(enc)
    images_seen = {}
    file_ids = set()
    old = {pixels(p) for p in (ROOT / "sft_dataset/images").glob("*.png")}
    counts = {}
    origins = Counter()
    examples = {}
    longest = {}
    lengths = []
    rounds = []
    num_images = Counter()
    tokens = 0
    seen = {}
    duplicates = []
    errors = Counter()
    full_pairs = []
    supervised = Counter()
    label_types = Counter()
    poses = 0
    for split in ("train", "validation"):
        data = rows(DATA / (split + ".jsonl"))
        counts[split] = Counter()
        for entry in manifest["episodes"]:
            if entry["split"] != split:
                continue
            name = entry["episode"]
            ep = load(DATA / "episodes" / (name + ".json"))
            full, expected = generate(entry, w, manifest["branches"], None)
            if ep != dict(**entry, messages=full):
                raise ValueError(name + " full episode")
            full_pairs.append(sum(m["role"] == "assistant" for m in full))
            for raw in expected:
                key = digest(raw["messages"])
                src = [raw["episode"], raw["step"], raw["origin"], raw["branch"]]
                if key in seen:
                    duplicates.append(dict(id=key, source=src, kept=seen[key]))
                    continue
                seen[key] = src
                row = next(data, None)
                if not row or row != {**raw, "id": key, "layout": row["layout"]}:
                    raise ValueError(f"source mismatch {src}")
                messages = row["messages"]
                decision = verify_messages(messages)
                if row["origin"] == "visual" and decision in ("move_relative", "move_to_pose"):
                    poses += 1
                for rel in images(messages):
                    path = DATA / rel
                    if rel not in file_ids:
                        if path.parent != DATA / "images" or path.stem != sha(path):
                            raise ValueError("RGB digest")
                        pix = pixels(path)
                        if pix in old:
                            raise ValueError("old RGB")
                        if pix in images_seen and images_seen[pix] != split:
                            raise ValueError("cross-split RGB")
                        images_seen[pix] = split
                        file_ids.add(rel)
                span = enc.layout(messages, verify=True)
                size = span["tokens"]
                if (
                    not 0 < span["label_start"] < span["label_end"] < size <= LIMIT
                    or span != row["layout"]
                ):
                    raise ValueError("mask/length")
                kind = row["kind"]
                if row["origin"] == "verified_finish" and (
                    decision != "finish" or span["images"] != 2
                ):
                    raise ValueError("unconfirmed finish")
                if row["origin"] == "branch" and row["branch"] != "no_progress":
                    earlier = [
                        json.loads(m["content"])
                        for m in messages
                        if m["role"] == "tool" and isinstance(m["content"], str)
                    ]
                    failed = [r for r in earlier if not r["ok"]]
                    if not failed:
                        raise ValueError("missing branch error")
                    errors[failed[-1]["error"]] += 1
                if kind == "review" and span["images"] != 2:
                    # Later localizations after a recheck can be bound to the latest image alone.
                    if decision not in ("localize_blood", "get_tcp_pose"):
                        raise ValueError("missing comparison")
                lengths.append(size)
                rounds.append(sum(m["role"] == "assistant" for m in messages))
                num_images[span["images"]] += 1
                tokens += span["label_end"] - span["label_start"]
                counts[split][kind] += 1
                origins[row["origin"]] += 1
                supervised[decision] += 1
                label_types[(kind, decision)] += 1
                group = (split, kind, span["images"])
                if group not in longest or longest[group]["layout"]["tokens"] < size:
                    longest[group] = row
                if split == "train" and span["images"]:
                    score = (
                        decision
                        == dict(
                            normal="move_relative",
                            spatial="move_relative",
                            recovery="move_relative",
                            review="localize_blood",
                            termination="finish",
                        )[kind],
                        span["images"],
                        -len(messages),
                    )
                    if kind not in examples or score > examples[kind][0]:
                        examples[kind] = (score, row)
            print("verified", name, len(seen), flush=True)
        if next(data, None) is not None:
            raise ValueError("unexpected surplus")
    if (
        counts != report["counts"]
        or len(seen) != report["samples"]
        or duplicates != load(DATA / "duplicates.json")
        or len(full_pairs) != 100
    ):
        raise ValueError("dataset counts")
    if any(set(v) != set(MIX) for v in counts.values()):
        raise ValueError("missing category")
    collate = Collator(enc)
    batches = []
    samples = sorted(longest.values(), key=lambda r: r["layout"]["tokens"])
    for a, b in zip(samples, reversed(samples), strict=True):
        batch = collate([a, b])
        batches.append(
            dict(
                ids=[a["id"], b["id"]],
                kinds=[a["kind"], b["kind"]],
                shapes={k: list(v.shape) for k, v in batch.items()},
            )
        )
    if max(lengths) != max(batch["shapes"]["input_ids"][-1] for batch in batches):
        raise ValueError("did not process longest")

    def stats(xs):
        return dict(
            mean=float(np.mean(xs)),
            p95=float(np.percentile(xs, 95)),
            min=int(min(xs)),
            max=int(max(xs)),
        )

    details = dict(
        counts=counts,
        origins=origins,
        supervised=supervised,
        layout_cases=batches,
        branch_errors=errors,
        decisions=len(seen),
        token_length=stats(lengths),
        label_tokens=tokens,
        poses=poses,
        rounds=stats(rounds),
        multiturn=sum(x > 1 for x in rounds),
        complete_rounds=stats(full_pairs),
        unique_files=len(file_ids),
        unique_rgb=len(images_seen),
        images=num_images,
        old_overlap=0,
        split_overlap=0,
        sha256={
            file: sha(DATA / file)
            for file in ("train.jsonl", "validation.jsonl", "split_manifest.json", "tools.json")
        },
    )
    dump(OUT / "validation.json", details)
    dump(DATA / "dataset_report.json", dict(report, verified=details))
    dump(OUT / "examples.json", {k: v[1] for k, v in examples.items()})
    print(len(seen), details["token_length"], counts)


if __name__ == "__main__":
    run()
