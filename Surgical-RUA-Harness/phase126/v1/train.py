"""Two independent, fixed-length NF4 continuations. No model selection on development."""

import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict

import bitsandbytes as bnb
import peft
import torch
from safetensors.torch import load_file

from training.sft import v0_store as store
from training.sft.encoding import Encoder
from training.sft.train import schedule
from training.sft.v0_model import (
    base_model,
    compare_action,
    fingerprint,
    loss_sum,
    seed_all,
)

from .common import (
    CONFIG,
    OUT,
    ROOT,
    TRAIN,
    V0,
    csvout,
    ensure,
    journal,
    load,
    pin,
    readplan,
    rows,
    sealed,
    sha,
    signature,
)
from .data import DATABASE, ident

NAMES = ("B0", "C1", "R1")
WEIGHT = "adapter_model.safetensors"


def check_data():
    x = load(TRAIN / "preflight.json")
    ensure(
        x["code"] == ident() and signature(x["files"]) == x["sha256"], "input identity"
    )
    for name, digest in x["files"].items():
        ensure(sha(DATABASE / name / "data.jsonl") == digest, "data changed " + name)
    return x


def corpus(name):
    return list(rows(DATABASE / name / "data.jsonl"))


def supervised(r):
    return r["layout"]["label_end"] - r["layout"]["label_start"]


def by_scene(data, n, g):
    tree = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, r in enumerate(data):
        # Rotate decision families within branches. A read/query cannot occupy
        # every visit just because there are many of them.
        tree[r["seed"]][r["episode"]][r["detail"]].append(i)
    cycles = {}

    def draw(key, options):
        if not cycles.get(key):
            cycles[key] = list(options)
            g.shuffle(cycles[key])
        return cycles[key].pop()

    out = []
    for _ in range(n):
        s = draw("scene", tree)
        b = draw(s, tree[s])
        d = draw((s, b), tree[s][b])
        i = draw((s, b, d), tree[s][b][d])
        out.append(i)
    return out


def plans(old, new, steps, seed):
    n = steps * CONFIG["accumulate"]
    k = round(n * 0.30)
    g = random.Random(seed)
    ensure(n <= len(old), "legacy sample size")
    c = g.sample(range(len(old)), n)
    extra = by_scene(new, k, g)
    positions = set(g.sample(range(n), k))
    r = [(len(old) + extra.pop()) if i in positions else v for i, v in enumerate(c)]
    return c, r


def freeze_config():
    cfg = readplan()["env"]["config"].copy()
    ensure(
        cfg["learning_rate"] / 5 == CONFIG["lr"]
        and cfg["seed"] == CONFIG["seed"]
        and cfg["accumulate"] == CONFIG["accumulate"],
        "V0 recipe",
    )
    cfg.update(
        learning_rate=CONFIG["lr"],
        save_steps=200,
        keep_checkpoints=10,
        name="sft_v1",
        epochs=None,
        sampling="source/branch/decision 30% in R1 only; 70% matched positions",
        dataset=str(DATABASE.relative_to(ROOT)),
    )
    return cfg


def training_version():
    return pin("training", ["train.py", "data.py", "run.sh"], check_data()["sha256"])


def plan():
    version = training_version()
    old, new = map(corpus, ("legacy_train", "special_train"))
    c, r = plans(old, new, CONFIG["steps"], CONFIG["seed"])
    val = corpus("legacy_validation")
    g = random.Random(CONFIG["seed"])
    diag = []
    for cat in ("normal", "termination", "review", "spatial", "recovery"):
        pool = [i for i, q in enumerate(val) if q["kind"] == cat]
        diag += g.sample(pool, 5)
    config = freeze_config()
    trial = r[: CONFIG["trial"] * CONFIG["accumulate"]]
    people = old + new
    ensure(sum(a == b for a, b in zip(c, r)) == 3360, "matching")
    for group, order in [("trial", trial), ("C1", c), ("R1", r)]:
        calls = [people[i] for i in order]
        count = Counter(x["source"] for x in calls)
        if group == "R1":
            ensure(count["special"] == 1440 and count["legacy"] == 3360, "composition")
            for status in ("completed", "unable"):
                ensure(
                    any(
                        q["source"] == "special" and q["detail"] == "finish:" + status
                        for q in calls
                    ),
                    "no visits to " + status,
                )
            ensure(
                set(x["episode"] for x in new)
                == set(x["episode"] for x in calls if x["source"] == "special"),
                "unvisited branch",
            )
        if group == "C1":
            ensure(not count["special"], "C1 contamination")
        obj = dict(
            group=group,
            recipe=config,
            code=version,
            start=epoch_hash(),
            order=order,
            probe=diag,
            visits=count,
            total=len(calls),
            total_labels=sum(map(supervised, calls)),
            ids=signature([x["id"] for x in calls]),
        )
        sealed(TRAIN / group / "plan.json", obj)
        journal("training_plan", group=group, visits=count, labels=obj["total_labels"])
    sealed(
        TRAIN / "frozen.json",
        dict(
            code=version,
            recipe=config,
            epoch3=epoch_hash(),
            plans={k: sha(TRAIN / k / "plan.json") for k in ("C1", "R1", "trial")},
            steps=CONFIG["steps"],
            primary="600",
        ),
    )


def epoch_hash():
    expected = readplan()["env"]["weights"]["adapters"]["epoch_3"]["sha256"]
    ensure(sha(V0 / "epoch_3" / WEIGHT) == expected, "Epoch 3 mismatch")
    return expected


def verify_trainable(model, folder):
    expected = load_file(str(folder / WEIGHT))
    loaded = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    ensure(len(expected) == 504 and expected.keys() == loaded.keys(), "LoRA keys")
    for k, v in loaded.items():
        ensure(
            torch.equal(v.cpu(), expected[k]) and "language_model.layers." in k,
            "not Epoch 3: " + k,
        )
    train = {n: p for n, p in model.named_parameters() if p.requires_grad}
    ensure(
        len(train) == 504
        and all(
            "language_model.layers." in k and ".lora_" in k and p.dtype == torch.float32
            for k, p in train.items()
        )
        and sum(p.numel() for p in train.values()) == 43646976,
        "trainable parameters",
    )
    return train


def initialize(cfg):
    seed_all(cfg["seed"])
    base = base_model(cfg)
    base.requires_grad_(False)
    base.config.text_config.use_cache = False
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    layers = [
        (n, q) for n, q in base.named_modules() if isinstance(q, bnb.nn.Linear4bit)
    ]
    ensure(
        len(layers) == 252
        and all(
            "language_model.layers." in n
            and q.weight.quant_state.nested
            and q.weight.quant_state.quant_type == "nf4"
            and q.compute_dtype == torch.bfloat16
            for n, q in layers
        ),
        "NF4 mismatch",
    )
    model = peft.PeftModel.from_pretrained(
        base, str(V0 / "epoch_3"), is_trainable=True, local_files_only=True
    )
    model.train()
    base.model.visual.eval()
    train = verify_trainable(model, V0 / "epoch_3")
    return model, train


def generation_prompt(messages):
    from copy import deepcopy

    # V0 predict resolves relative filenames against its legacy dataset, whereas
    # the new manifests use Harness-relative references for both sources.
    prompt = deepcopy(messages)
    for m in prompt:
        if isinstance(m["content"], list):
            for b in m["content"]:
                if b["type"] == "image":
                    p = (ROOT / b["image"]).resolve(strict=True)
                    ensure(p.is_relative_to(ROOT), "nonlocal input")
                    b["image"] = str(p)
    return prompt


def run_probe(model, enc, probe, cfg):
    from training.offline.run import predict

    model.eval()
    results = []
    for r in probe:
        with torch.no_grad():
            err, n = loss_sum(model, enc.batch(r), False)
            out = predict(
                model,
                enc,
                generation_prompt(r["messages"][:-1]),
                cfg,
                r["layout"]["label_start"],
            )
        results.append(
            dict(
                id=r["id"],
                kind=r["kind"],
                response=out,
                label_tokens=n,
                nll=float(err),
                **compare_action(r, out["text"]),
            )
        )
    model.train()
    model.get_base_model().model.visual.eval()
    ensure(
        all(math.isfinite(x["nll"]) for x in results)
        and any(x["valid"] for x in results),
        "bad probe",
    )
    return dict(
        probe=results,
        valid=sum(x["valid"] for x in results),
        tool=sum(x["tool_correct"] for x in results),
        joint=sum(x["arguments_close"] for x in results),
        nll=sum(x["nll"] for x in results) / sum(x["label_tokens"] for x in results),
    )


def ckpt(group, step=600):
    return TRAIN / group / "checkpoints" / f"step-{step:08d}"


def summarize(dest, total, trainable):
    series = list(rows(dest / "metrics/steps.jsonl"))
    ensure([x["step"] for x in series] == list(range(1, total + 1)), "step count")
    group = dest.name
    obj = load(dest / "plan.json")
    entries = [dict(step=x["step"], **v) for x in series for v in x["visits"]]
    ensure(
        len(entries) == total * 8
        and signature([v["id"] for v in entries]) == obj["ids"],
        "training visits differ from plan",
    )
    csvout(dest / "visits.csv", entries)
    strata = defaultdict(
        lambda: dict(visits=0, nll=0.0, labels=0, input_tokens=0, nonzero_grad=0)
    )
    for v in entries:
        for key in (
            "all",
            v["source"],
            v["source"] + "/" + v["kind"],
            v["source"] + "/stage/" + v["stage"],
            v["source"] + "/target/" + v["detail"],
        ):
            m = strata[key]
            m["visits"] += 1
            m["input_tokens"] += v["input"]
            m["nll"] += v["nll"]
            m["labels"] += v["labels"]
            m["nonzero_grad"] += int(v["gradient_probe"] > 0)
    for m in strata.values():
        m["loss"] = m["nll"] / m["labels"]
    ensure(strata["all"]["labels"] == obj["total_labels"], "supervision accounting")
    if group == "R1":
        for key in [
            "finish:completed",
            "finish:unable",
            "set_suction:True",
            "set_suction:False",
            "wait",
            "retreat",
            "observe_scene",
            "detect_blood",
            "move_relative",
        ]:
            ensure(
                strata["special/target/" + key]["nonzero_grad"] > 0,
                "missing target gradient " + key,
            )
    result = dict(
        group=group,
        strata=dict(strata),
        steps=total,
        unique=len({x["id"] for x in entries}),
        branches=len({x["episode"] for x in entries if x["source"] == "special"}),
        peak_gib=max(x["peak_gib"] for x in series),
        wall_compute_s=sum(x["seconds"] for x in series),
        initial=load(dest / "initial.json"),
        final=fingerprint(trainable),
        checkpoint=sha(ckpt(group, total) / WEIGHT),
        plan=sha(dest / "plan.json"),
        step_log=sha(dest / "metrics/steps.jsonl"),
        available_gib=shutil.disk_usage(dest).free / 2**30,
    )
    ensure(result["initial"]["parameters"] != result["final"], "weights did not change")
    sealed(dest / "complete.json", result)
    journal(
        "trained",
        group=group,
        checkpoint=result["checkpoint"],
        peak=result["peak_gib"],
        **strata["all"],
    )


def run(group):
    ensure(group in ("trial", "R1", "C1"), "training group")
    version = training_version()
    frozen = load(TRAIN / "frozen.json")
    dest = TRAIN / group
    cfg = freeze_config()
    total = CONFIG["trial" if group == "trial" else "steps"]
    ensure(
        frozen["code"] == version
        and sha(dest / "plan.json") == frozen["plans"][group]
        and frozen["recipe"] == cfg
        and epoch_hash() == frozen["epoch3"],
        "frozen training identity",
    )
    if group != "trial":
        ensure((TRAIN / "trial/complete.json").exists(), "independent smoke first")
    if (dest / "complete.json").exists():
        ensure(
            sha(ckpt(group, total) / WEIGHT)
            == load(dest / "complete.json")["checkpoint"],
            "complete hash",
        )
        return
    for p in ("metrics", "checkpoints"):
        (dest / p).mkdir(exist_ok=True)
    ensure(store.free(dest) > 9, "disk")
    journal(
        "train_start", group=group, pid=os.getpid(), total=total, free=store.free(dest)
    )
    order = load(dest / "plan.json")["order"]
    data = corpus("legacy_train")
    if group != "C1":
        data += corpus("special_train")
    if group == "trial":
        v = corpus("legacy_validation")
        probe = [v[i] for i in load(dest / "plan.json")["probe"]]
        del v
    enc = Encoder(ROOT)
    torch.cuda.reset_peak_memory_stats()
    model, train = initialize(cfg)
    opt = bnb.optim.PagedAdamW8bit(
        train.values(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    warm = max(1, math.ceil(total * cfg["warmup_ratio"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: schedule(i, total, warm))
    ensure(not opt.state and sched.last_epoch == 0, "non-empty optimizer")
    init = dict(
        epoch3=epoch_hash(),
        parameters=fingerprint(train),
        trainable=sum(p.numel() for p in train.values()),
        train_names=list(train),
        optimizer=signature([len(opt.state), sched.last_epoch, sched.get_last_lr()]),
        start_lr=sched.get_last_lr(),
        warm=warm,
        seed=cfg["seed"],
    )
    sealed(dest / "initial.json", init)
    if group == "R1":
        ensure(
            load(TRAIN / "C1/initial.json") == init, "arms not initialized identically"
        )
    if group == "trial" and not (dest / "before.json").exists():
        sealed(dest / "before.json", run_probe(model, enc, probe, cfg))
    seed_all(cfg["seed"])
    step = 0
    if store.checkpoints(dest):
        step = store.load_checkpoint(dest, "latest", cfg, model, train, opt, sched)[
            "step"
        ]
    elif (dest / "metrics/steps.jsonl").exists():
        from .common import archive

        archive(dest / "metrics/steps.jsonl")
    grad_probe = []
    # Parameter hooks see the individual backward contribution BEFORE accumulation.
    key = next(n for n in reversed(list(train)) if ".lora_B." in n)
    handle = train[key].register_hook(lambda g: grad_probe.append(g.detach().norm()))
    sealed(
        dest / "gradient_probe.json",
        dict(parameter=key, statistic="L2 per normalized backward before accumulation"),
    )
    while step < total:
        t = time.perf_counter()
        ids = order[step * 8 : (step + 1) * 8]
        size = sum(supervised(data[i]) for i in ids)
        opt.zero_grad(set_to_none=True)
        visits = []
        for idx in ids:
            row = data[idx]
            loss, n = loss_sum(model, enc.batch(row), True)
            ensure(
                n == supervised(row) > 0 and torch.isfinite(loss).item(),
                "invalid decision loss",
            )
            grad_probe.clear()
            (loss / size).backward()
            ensure(
                len(grad_probe) == 1 and torch.isfinite(grad_probe[0]).item(),
                "gradient probe missing",
            )
            visits.append(
                dict(
                    id=row["id"],
                    episode=row["episode"],
                    source=row["source"],
                    step_in_episode=row["step"],
                    stage=row["stage"],
                    detail=row["detail"],
                    kind=row["kind"],
                    labels=n,
                    input=row["expected"],
                    nll=loss.detach().item(),
                    gradient_probe=grad_probe[0].item(),
                )
            )
            del loss
        ensure(
            all((p.grad is not None) == p.requires_grad for p in model.parameters()),
            "gradient scope",
        )
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                train.values(), cfg["max_grad_norm"], error_if_nonfinite=True
            )
        )
        lr = opt.param_groups[0]["lr"]
        ensure(norm > 0, "zero gradient")
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        step += 1
        ensure(
            sched.last_epoch == step
            and (step != 1 or fingerprint(train) != init["parameters"]),
            "update failed",
        )
        entry = dict(
            step=step,
            lr=lr,
            visits=visits,
            loss=sum(v["nll"] for v in visits) / size,
            grad_norm=norm,
            labels=size,
            seconds=time.perf_counter() - t,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        store.append(dest / "metrics/steps.jsonl", entry)
        if step == 1 or not step % 10:
            journal(
                "update",
                group=group,
                **{k: v for k, v in entry.items() if k != "visits"},
            )
        stop = (OUT / "STOP").exists()
        if (
            stop
            or step % 100 == 0
            or step == total
            or (group == "trial" and step == 25)
        ):
            store.save(
                dest,
                cfg,
                dict(step=step, lr=sched.get_last_lr()[0]),
                model,
                train,
                opt,
                sched,
            )
            if stop:
                return
            if group == "trial" and step == 25:
                # Verify optimizer and RNG restoration at a real update boundary.
                store.load_checkpoint(dest, "latest", cfg, model, train, opt, sched)
    handle.remove()
    if group == "trial":
        if not (dest / "after.json").exists():
            sealed(dest / "after.json", run_probe(model, enc, probe, cfg))
        for name in ["before", "after"]:
            journal(
                "smoke_probe",
                when=name,
                **{
                    k: v
                    for k, v in load(dest / (name + ".json")).items()
                    if k != "probe"
                },
            )
    summarize(dest, total, train)


def fixed():
    ensure(
        load(TRAIN / "frozen.json")["code"] == training_version(), "training version"
    )
    m = {g: load(TRAIN / g / "complete.json") for g in ("C1", "R1")}
    hashes = {"B0": epoch_hash()}
    for g, d in m.items():
        ensure(
            store.valid_dir(ckpt(g))
            and sha(ckpt(g) / WEIGHT) == d["checkpoint"]
            and d["plan"] == sha(TRAIN / g / "plan.json")
            and d["steps"] == 600,
            "incorrect checkpoint",
        )
        hashes[g] = d["checkpoint"]
    ensure(
        m["C1"]["initial"] == m["R1"]["initial"] and len(set(hashes.values())) == 3,
        "initialization or collision",
    )
    sealed(
        TRAIN / "fixed.json",
        dict(hashes=hashes, selection="fixed_600", frozen=sha(TRAIN / "frozen.json")),
    )
