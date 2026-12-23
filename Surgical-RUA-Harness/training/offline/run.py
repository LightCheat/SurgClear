"""One worker, sequential fresh model loads. Log and resume at complete row boundaries."""

import fcntl
import gc
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

from PIL import Image

from training.sft.v0_data import BASE, MANIFEST, Encoder, check, config, dump, images
from training.sft.v0_infer import verify_adapter
from training.sft.v0_model import base_model, compare_action, peft, seed_all, torch
from training.sft.v0_store import valid_dir

from .protocol import DATA, HOME, MODELS, OUT, SEED, V0, digest, ensure, inputs, load

JOBS = (
    ("generate", "validation"),
    ("generate", "train_motion"),
    ("nll", "validation"),
    ("nll", "matched_train"),
)
stop = False


def on_stop(*_):
    global stop
    stop = True


def manifest(panels, hashes, cfg):
    ensure(cfg == config("sft_v0") and (V0.parent / "done.json").exists(), "training provenance")
    for name, info in MANIFEST["files"].items():
        check(BASE / name, info)
    adapters = {}
    for i, key in enumerate(MODELS[1:], 1):
        p = V0 / key
        ensure(valid_dir(p) and load(p / "source.json")["step"] == i * 1100, "weights " + key)
        adapters[key] = digest(p / "adapter_model.safetensors")
    ensure(len(set(adapters.values())) == 3, "not three distinct weights")
    return dict(
        data=hashes,
        base_revision=cfg["revision"],
        adapters=adapters,
        models=list(MODELS),
        panels={k: [x["id"] for x in v] for k, v in panels.items()},
        seed=SEED,
        decode=dict(
            batch=1,
            max_new_tokens=cfg["max_new_tokens"],
            do_sample=False,
            quant="nf4_double",
            dtype="bfloat16",
            attention=cfg["attention"],
            cache=True,
        ),
        schedule=[list(x) for x in JOBS],
        source={
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("protocol.py"),
                Path(__file__).parents[1] / "sft/v0_model.py",
                Path(__file__).parents[1] / "sft/encoding.py",
            ]
        },
    )


def worker_model(key, cfg, meta):
    seed_all(cfg["seed"])
    m = base_model(cfg)
    m.requires_grad_(False)
    if key != "original":
        m = peft.PeftModel.from_pretrained(
            m, str(V0 / key), is_trainable=False, local_files_only=True
        )
        ensure(verify_adapter(m, V0 / key) == meta["adapters"][key], "adapter mismatch")
    m.eval()
    ensure(not any(p.requires_grad for p in m.parameters()), "unfrozen parameter")
    return m


def partitions(tokenizer, ids):
    # Assign every supervised token exactly once. Label spans are used only for NLL.
    text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    tok = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ensure(tok["input_ids"] == ids, "label roundtrip")
    spans = []
    for match in re.finditer(r'"(position_m|delta_m|quaternion_wxyz)"\s*:\s*\[([^\]]*)\]', text):
        spans.append((*match.span(2), "rotation" if match[1] == "quaternion_wxyz" else "xyz"))
    return [
        next((key for low, high, key in spans if a < high and b > low), "rest")
        for a, b in tok["offset_mapping"]
    ]


@torch.inference_mode()
def score(model, enc, r):
    batch = enc.batch(r).to("cuda")
    labels = batch.pop("labels")[0]
    pos = torch.where(labels != -100)[0]
    ensure(len(pos) == r["layout"]["label_end"] - r["layout"]["label_start"] > 0, "label range")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**batch, use_cache=False, logits_to_keep=pos - 1).logits[0].float()
        losses = (
            torch.nn.functional.cross_entropy(logits, labels[pos], reduction="none").cpu().tolist()
        )
    parts = partitions(enc.tok, labels[pos].tolist())
    fields = {key: [0, 0.0] for key in ("xyz", "rotation", "rest")}
    for key, value in zip(parts, losses, strict=True):
        ensure(math.isfinite(value), "nonfinite NLL")
        fields[key][0] += 1
        fields[key][1] += value
    return dict(n=len(parts), total=sum(losses), fields=fields)


def completed(path, items, key):
    if not path.exists():
        return 0
    count = 0
    with path.open("rb+") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                path.with_suffix(f".partial-{time.time_ns()}").write_bytes(line)
                f.truncate(offset)
                break
            saved = json.loads(line)
            ensure(
                saved["id"] == items[count]["id"]
                and saved["model"] == key
                and saved["index"] == count,
                "resume order",
            )
            count += 1
    return count


def signature(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


@torch.inference_mode()
def predict(model, enc, prompt, cfg, expected=None):
    # This function has no access to the target, metrics, or later actions.
    block = enc.render(prompt, True)
    rgb = []
    for file in images(prompt):
        with Image.open(DATA / file) as im:
            rgb.append(im.convert("RGB"))
    inputs = enc.processor(text=[block], images=rgb or None, return_tensors="pt").to("cuda")
    n = inputs["input_ids"].shape[1]
    ensure(expected is None or n == expected, "prompt boundary")
    ensure(n <= cfg["max_length"], "unsafe truncation")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        seq = model.generate(
            **inputs,
            max_new_tokens=cfg["max_new_tokens"],
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            pad_token_id=enc.tok.pad_token_id,
            logits_to_keep=1,
        )
    new = seq[0, n:].cpu()
    return dict(
        text=enc.tok.decode(new, skip_special_tokens=True),
        raw_text=enc.tok.decode(new, skip_special_tokens=False),
        token_ids=new.tolist(),
        input_tokens=n,
        generated_tokens=len(new),
        token_hash=hashlib.sha256(new.numpy().tobytes()).hexdigest(),
    )


def inference(model, key, job, condition, enc, r, cfg, prompt, idx, protocol):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    if job == "nll":
        out = score(model, enc, r)
    else:
        out = predict(
            model,
            enc,
            prompt,
            cfg,
            r["layout"]["label_start"]
            if condition in ("A", "validation", "train_motion", "repro")
            else None,
        )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    if job != "nll":
        out.update(compare_action(r, out["text"]))
    return dict(
        id=r["id"],
        model=key,
        index=idx,
        kind=r["kind"],
        seed=r["seed"],
        seconds=elapsed,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        job=job,
        condition=condition,
        cache_key=signature([protocol, key, job, condition, r["id"], prompt]),
        output=out,
    )


def reproduce(run_job, panels, cfg, meta, enc):
    refs = V0 / "examples"
    examples = [panels["validation"][i] for i in load(V0 / "plan.json")["generation"]]
    report = {}
    for key in MODELS:
        rows = run_job(key, "repro", "repro", examples)
        old = load(refs / (key + ".json"))
        ensure(len(rows) == len(old) == 25, "repro size")
        same = sum(
            x["id"] == y["id"] and x["output"]["token_hash"] == y["output"]["token_hash"]
            for x, y in zip(rows, old, strict=True)
        )
        stats = {
            k: sum(rec["output"][k] for rec in rows)
            for k in ("valid", "tool_correct", "arguments_exact", "arguments_close")
        }
        report[key] = dict(identical=same, **stats)
        print("reproduction", key, report[key], flush=True)
        ensure(
            same == 25 and (key != "epoch_1" or list(stats.values()) == [25, 25, 18, 23]),
            "reproduction failed",
        )
    dump(OUT / "reproduction.json", report)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "repro"
    ensure(stage in ("repro", "full", "vision"), "select repro, full or vision")
    OUT.mkdir(exist_ok=True, parents=True)
    lock = (HOME / "gpu.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)
    ctx = dict(stage=stage, pid=os.getpid(), start=time.time())

    def status(state, **kw):
        dump(OUT / "status.json", dict(**ctx, state=state, time=time.time(), **kw))

    def frozen(name, info):
        p = OUT / name
        if p.exists():
            ensure(load(p) == info, "changed " + name)
        else:
            dump(p, info)
        return signature(info)

    try:
        free = shutil.disk_usage(OUT).free / 2**30
        ensure(free > 3, "disk space")
        status("checking", free_gib=free)
        cfg = load(V0 / "config.json")
        panels, sha = inputs()
        meta = manifest(panels, sha, cfg)
        meta.update(
            config=cfg,
            template=digest(BASE / "chat_template.json"),
            adapter_configs={k: digest(V0 / k / "adapter_config.json") for k in MODELS[1:]},
            hardware=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            versions={
                k: __import__(k).__version__ for k in ("peft", "transformers", "bitsandbytes")
            },
        )
        protocol = frozen("manifest.json", meta)
        enc = Encoder(DATA)
        if stage != "repro":
            check25 = load(OUT / "reproduction.json")
            ensure(
                set(check25) == set(MODELS) and all(x["identical"] == 25 for x in check25.values()),
                "missing gate",
            )
        if stage == "vision":
            from .ablation import CONDITIONS, prepare

            variants, info = prepare(panels["validation"])
            protocol = frozen("vision_manifest.json", dict(base=protocol, **info))
        total = {
            "repro": 100,
            "full": sum(len(panels[p]) for _, p in JOBS) * 4,
            "vision": len(variants) * len(CONDITIONS) * 2 if stage == "vision" else 0,
        }[stage]
        ctx.update(total=total, done=0)
        current = None
        model = None

        def run_job(key, job, part, items):
            nonlocal model, current
            folder = OUT / key
            folder.mkdir(exist_ok=True)
            path = folder / f"{job}_{part}.jsonl"
            ctx.update(job=job, model=key, split=part, n=len(items))
            offset = completed(path, items, key)
            results = [json.loads(s) for s in path.read_text().splitlines()] if offset else []
            ctx["done"] += offset

            def prefix(r):
                if job == "vision":
                    return variants[r["id"]][part]
                if job == "nll":
                    return r["messages"]
                return r["messages"][:-1]

            for saved, r in zip(results, items[:offset], strict=True):
                ensure(
                    saved["cache_key"] == signature([protocol, key, job, part, r["id"], prefix(r)]),
                    "stale cache",
                )
            if offset == len(items):
                return results
            if key != current:
                status("loading", i=offset)
                del model
                gc.collect()
                torch.cuda.empty_cache()
                model = worker_model(key, cfg, meta)
                current = key
            print(time.strftime("%F %T"), "start", key, job, part, offset, len(items), flush=True)
            with path.open("a") as stream:
                for i in range(offset, len(items)):
                    r = items[i]
                    ctx["row_id"] = r["id"]
                    if stop or (OUT / "STOP").exists():
                        status("paused", i=i)
                        sys.exit(0)
                    rec = inference(model, key, job, part, enc, r, cfg, prefix(r), i, protocol)
                    stream.write(
                        json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                        + "\n"
                    )
                    stream.flush()
                    ctx["done"] += 1
                    if job == "repro":
                        results.append(rec)
                    status("running", i=i + 1, peak_gib=rec["peak_gib"])
                    if (i + 1) % 100 == 0 or i == len(items) - 1:
                        os.fsync(stream.fileno())
                        print(
                            time.strftime("%F %T"),
                            key,
                            job,
                            part,
                            i + 1,
                            len(items),
                            ctx["done"],
                            total,
                            flush=True,
                        )
            return results

        if stage == "repro":
            reproduce(run_job, panels, cfg, meta, enc)
        elif stage == "full":
            for key in MODELS:
                for job, part in JOBS:
                    run_job(key, job, part, panels[part])
        else:
            selected = [x for x in panels["validation"] if x["id"] in variants]
            for key in MODELS[:2]:
                for part in CONDITIONS:
                    run_job(key, "vision", part, selected)
        ensure(ctx["done"] == total, "missing rows")
        status("completed", i=ctx["n"])
        done = OUT / (stage + "_done.json")
        if not done.exists():
            dump(done, dict(done=total, start=ctx["start"], time=time.time(), free_gib=free))
    except Exception:
        status("error", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
