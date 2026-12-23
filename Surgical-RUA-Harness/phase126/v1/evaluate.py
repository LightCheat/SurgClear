"""Independent fresh processes. Student receives only the causal Variant('T') input."""

import os
import shutil
import time

import peft
import torch
from safetensors.torch import load_file

from phase125.runner import cache as historical_cache
from training.offline.run import predict
from training.sft.encoding import Encoder
from training.sft.v0_infer import verify_adapter
from training.sft.v0_model import base_model, compare_action, loss_sum, seed_all

from .common import (
    OLD,
    OUT,
    ROOT,
    TRAIN,
    V0,
    cache,
    check_cache,
    ensure,
    full_case,
    journal,
    load,
    path_for,
    pin,
    prior,
    readplan,
    record,
    sealed,
    sha,
    signature,
    write_line,
)
from .data import teacher_path
from .fork import branch
from .train import NAMES, WEIGHT, ckpt, corpus, fixed, generation_prompt


def init_model(group, task):
    hashes = load(TRAIN / "fixed.json")["hashes"]
    cfg = readplan()["env"]["config"]
    seed_all(cfg["seed"])
    base = base_model(cfg)
    base.requires_grad_(False)
    folder = V0 / "epoch_3" if group == "B0" else ckpt(group)
    model = peft.PeftModel.from_pretrained(
        base, str(folder), is_trainable=False, local_files_only=True
    )
    model.eval()
    ensure(verify_adapter(model, folder) == hashes[group], "adapter mismatch")
    a = load_file(str(folder / WEIGHT))
    b = load_file(str(V0 / "epoch_3" / WEIGHT))
    ensure(a.keys() == b.keys(), "params differ")
    change = [(a[k].float() - b[k].float()).square().sum().item() for k in a]
    ensure(
        (group == "B0") == bool(sum(change) == 0) and len(change) == 504,
        "parameter identity",
    )
    del a, b
    identity = dict(
        group=group,
        phase=task,
        adapter=hashes[group],
        origin=hashes["B0"],
        tensors=len(change),
        changed=sum(z > 0 for z in change),
        l2=sum(change) ** 0.5,
        recipe=signature(cfg),
        pid=os.getpid(),
        load_time_s=time.time(),
        device=torch.cuda.get_device_name(),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    sealed(OUT / "loads" / task / group / f"{time.time_ns()}.json", identity)
    journal("independent_load", **identity)
    return model


def dev_path(group, split, n):
    if split == "old" and group == "B0":
        return path_for("main", "epoch_3", "T", n)
    return OUT / "development" / split / group / str(n)


def fork_path(group, tag):
    return OUT / "branches" / group / tag


def inferences(group, key, lazy):
    root = OUT / "offline" / group
    cfg = readplan()["env"]["config"]
    enc = Encoder(ROOT)
    agg = {}
    for source in ("legacy", "special"):
        data = corpus(source + "_validation")
        d = root / source
        sealed(
            d / "config.json",
            dict(
                key=key,
                source=source,
                size=len(data),
                samples=signature([r["id"] for r in data]),
            ),
        )
        file = d / "generated.jsonl"
        samples = []
        if file.exists():
            import json

            with file.open("rb+") as f:
                while True:
                    mark = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        (d / f"partial_{time.time_ns()}.txt").write_bytes(line)
                        f.seek(mark)
                        f.truncate()
                        break
                    o = json.loads(line)
                    ensure(
                        o["id"] == data[len(samples)]["id"]
                        and o["key"] == key
                        and o["input_tokens"] == data[len(samples)]["expected"],
                        "offline cache mismatch",
                    )
                    samples.append(o)
        with file.open("a") as f:
            for j, r in enumerate(data[len(samples) :], len(samples) + 1):
                if (OUT / "STOP").exists():
                    return None
                model = lazy()
                prompt = generation_prompt(r["messages"][:-1])
                ensure(
                    enc.render(prompt, True) == enc.render(r["messages"][:-1], True),
                    "image path leak",
                )
                torch.cuda.synchronize()
                t = time.perf_counter()
                with torch.inference_mode():
                    out = predict(model, enc, prompt, cfg, r["expected"])
                    torch.cuda.synchronize()
                    inference = time.perf_counter() - t
                    # Score labels only after the raw greedy decision has been locked.
                    loss, n = loss_sum(model, enc.batch(r), False)
                    ensure(torch.isfinite(loss).item() and n > 0, "NLL")
                verdict = compare_action(r, out["text"])
                if out["generated_tokens"] >= cfg["max_new_tokens"] and not out[
                    "raw_text"
                ].endswith("<|im_end|>"):
                    verdict.update(
                        valid=False,
                        tool_correct=False,
                        arguments_exact=False,
                        arguments_close=False,
                        assessment="生成超长",
                    )
                item = {
                    **out,
                    **verdict,
                    "key": key,
                    "id": r["id"],
                    "index": j,
                    "seed": r["seed"],
                    "episode": r["episode"],
                    "step": r["step"],
                    "stage": r["stage"],
                    "kind": r["kind"],
                    "detail": r["detail"],
                    "nll": loss.item(),
                    "labels": n,
                    "inference_s": inference,
                }
                samples.append(item)
                write_line(f, item)
                if j == 1 or not j % 100:
                    journal("offline", group=group, source=source, i=j, total=len(data))
        agg[source] = dict(
            sha256=sha(file),
            decisions=len(samples),
            labels=sum(x["labels"] for x in samples),
            tool=sum(x["tool_correct"] for x in samples),
            near=sum(x["arguments_close"] for x in samples),
            loss=sum(x["nll"] for x in samples) / sum(x["labels"] for x in samples),
        )
        journal("evaluated", group=group, source=source, **agg[source])
    return agg


def forks(group, key, lazy):
    valid = load(TRAIN / "preflight.json")["identities"][1]
    items = {a["seed"]: a for a in readplan()["splits"]["validation"]}
    output = {}
    for tag in valid["idents"]:
        if (OUT / "STOP").exists():
            return None
        ref = teacher_path("validation", tag)
        a = load(ref / "case.json")
        rec = record("validation", items[a["seed"]])
        p = fork_path(group, tag)
        m = branch(
            key,
            a,
            rec,
            p,
            group,
            lazy() if not (p / "complete.json").exists() else None,
            ref,
        )
        ensure(
            sha(p / "at_fork.json") == sha(ref / "at_fork.json")
            or signature(load(p / "at_fork.json"))
            == signature(load(ref / "at_fork.json")),
            "snapshot mismatch",
        )
        output[tag] = sha(p / "complete.json")
        journal(
            "same_state", group=group, id=tag, calls=m["tool_calls"], end=m["reason"]
        )
    return output


def development(group, key, lazy):
    m = load(OLD / "freeze.json")
    info = {}
    for split, scenes in [
        ("old", m["scenarios"]),
        ("new", readplan()["splits"]["new"]),
    ]:
        markers = {}
        for i, scene in enumerate(scenes, 1):
            if (OUT / "STOP").exists():
                return None
            s = scene if split == "old" else record(split, scene)
            n = s["seed"]
            p = dev_path(group, split, n)
            if group == "B0" and split == "old":
                expect = historical_cache(m, "main", "epoch_3", "T", s, 0)
                ensure(
                    check_cache(expect, "epoch_3", s, p)
                    and m["recipe"] == readplan()["env"]
                    and m["protocol"]["exact_T"] == readplan()["T"],
                    "old cache identity",
                )
            else:
                expect = cache(
                    key,
                    phase="dev",
                    group=group,
                    split=split,
                    seed=n,
                    signature=signature(s),
                )
                if not check_cache(expect, group, s, p):
                    journal("dev_start", split=split, group=group, n=n, index=i)
                    val = full_case(lazy(), group, p, s, expect)
                    journal(
                        "dev_done",
                        split=split,
                        group=group,
                        n=n,
                        index=i,
                        calls=val["tool_calls"],
                        end=val["reason"],
                    )
            markers[str(n)] = sha(p / "complete.json")
        info[split] = markers
    return info


def evaluate(task, group):
    ensure(group in NAMES, "group")
    fixed()
    prev, _, _ = prior()
    ensure(prev["fingerprint"] == readplan()["previous"], "historical references")
    for required in ["offline", "forks", "dev"][
        : ["offline", "forks", "dev"].index(task)
    ]:
        for name in NAMES:
            ensure(
                (OUT / "completed" / required / (name + ".json")).exists(),
                "missing earlier evaluation",
            )
    identity = pin(
        "evaluation",
        ["evaluate.py", "common.py", "fork.py", "run.sh"],
        sha(TRAIN / "fixed.json"),
    )
    model = None

    def lazy():
        nonlocal model
        if model is None:
            model = init_model(group, task)
        return model

    ensure(shutil.disk_usage(OUT).free > 6 * 2**30, "evaluation disk reserve")
    key = signature([identity, task, group])
    details = {"offline": inferences, "forks": forks, "dev": development}[task](
        group, key, lazy
    )
    if details:
        sealed(
            OUT / "completed" / task / (group + ".json"), dict(key=key, items=details)
        )
        journal("panel_complete", task=task, group=group)
