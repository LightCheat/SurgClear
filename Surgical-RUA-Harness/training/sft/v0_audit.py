"""Reconcile the run with the saved permutation, actual per-example counts and losses."""

import math
import statistics as st
from collections import Counter

from .v0_data import DATA, KINDS, config, digest, hashes, load, plans, rows
from .v0_store import checkpoints, valid_dir


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def records(dest, key):
    path = dest / "metrics" / (key + ".jsonl")
    return list(rows(path)) if path.exists() else []


def weighted(items):
    return sum(x["loss_sum"] for x in items) / sum(x["supervised_tokens"] for x in items)


def inspect_steps(log, order, train, cfg):
    offset = 0
    for t, r in enumerate(log, 1):
        epoch = (t - 1) // math.ceil(len(order[0]) / cfg["accumulate"])
        require(r["step"] == t and r["epoch"] == epoch + 1, f"step order {t}")
        expected = order[epoch][offset : offset + cfg["accumulate"]]
        batch = r["micro"]
        require(len(batch) == r["visits"] == len(expected) > 0, f"batch size {t}")
        for x, i in zip(batch, expected, strict=True):
            item = train[i]
            require(
                x["id"] == item["id"]
                and x["kind"] == item["kind"]
                and all(x[k] == v for k, v in item["layout"].items()),
                f"order or span {t}",
            )
            require(
                0 < x["label_start"] < x["label_end"] <= x["tokens"] <= cfg["max_length"]
                and x["duration_s"] > 0
                and math.isfinite(x["loss_sum"])
                and x["loss_sum"] >= 0,
                f"micro {t}",
            )
        labels = sum(x["label_end"] - x["label_start"] for x in batch)
        loss_sum = sum(x["loss_sum"] for x in batch)
        require(
            r["supervised_tokens"] == labels
            and math.isclose(loss_sum, r["loss_sum"])
            and math.isclose(r["loss"], loss_sum / labels)
            and r["input_tokens"] == sum(x["tokens"] for x in batch),
            f"loss accounting {t}",
        )
        require(
            all(math.isfinite(x) for x in r.values() if type(x) in (int, float))
            and r["seconds"] > 0
            and r["lr"] > 0
            and r["grad_norm"] >= 0,
            f"step metrics {t}",
        )
        if t > 1:
            require(r["lr"] == log[t - 2]["next_lr"], f"schedule gap {t}")
        offset = (offset + len(batch)) % len(order[epoch])


def inspect_val(events, val, plan, cfg, per):
    expected = [
        (t, "full" if t % per == 0 and "steps" not in cfg else "subset")
        for t in range(1, cfg["epochs"] * per + 1)
        if t % cfg["eval_steps"] == 0 or t % per == 0
    ]
    require([(x["step"], x["kind"]) for x in events] == expected, "validation schedule")
    for v in events:
        subset = v["kind"] == "subset"
        items = [val[i] for i in plan["subset"]] if subset else val
        for key in ["all", *KINDS]:
            stats = v["scores"][key]
            selected = [x for x in items if key == "all" or x["kind"] == key]
            denominator = sum(
                x["layout"]["label_end"] - x["layout"]["label_start"] for x in selected
            )
            require(
                stats["n"] == len(selected)
                and stats["labels"] == denominator > 0
                and math.isfinite(stats["loss"])
                and math.isclose(stats["total_loss"] / denominator, stats["loss"]),
                f"validation count/loss {v['step']} {key}",
            )
            if subset and key != "all":
                require(stats["n"] == cfg["intermediate_per_kind"], "stratified validation")
        require(
            math.isclose(
                sum(v["scores"][k]["total_loss"] for k in KINDS), v["scores"]["all"]["total_loss"]
            ),
            "validation sum",
        )


def inspect_examples(examples, val, plan, cfg):
    require(
        Counter(r["kind"] for r in examples) == dict.fromkeys(KINDS, cfg["generation_per_kind"]),
        "example coverage",
    )
    for ex, i in zip(examples, plan["generation"], strict=True):
        ref = val[i]
        o = ex["output"]
        require(
            ex["id"] == ref["id"]
            and ex["messages"] == ref["messages"][:-1]
            and len(ex["images"]) == ref["layout"]["images"] > 0
            and o["input_tokens"] == ref["layout"]["label_start"]
            and o["generated_tokens"] > 0,
            "generation prefix or missing visual input",
        )
    require(any(e["output"]["text"].strip() for e in examples), "all generations empty")


def audit(dest):
    smoke = dest.name == "sft_smoke"
    cfg = load(dest / "config.json")
    s = load(dest / "summary.json")
    model = load(dest / "model.json")
    pre = load(dest.parent / "preflight.json")
    plan = load(dest / "plan.json")
    train = list(rows(DATA / "train.jsonl"))
    val = list(rows(DATA / "validation.jsonl"))
    require(
        cfg == config(dest.name) and pre["verified"] and hashes() == pre["sha256"], "provenance"
    )
    require(plans(train, val, cfg) == plan, "changed plan")
    require(
        s["changes"]
        and model["base_frozen"]
        and model["vision_frozen"]
        and model["merger_frozen"]
        and model["checkpointing"]
        and not model["use_cache"],
        "gradient scope",
    )
    modules = load(dest / "modules.json")
    require(
        len(modules["injected"]) == 252
        and len(modules["requires_grad"]) == 504
        and all("language_model.layers." in n and ".lora_" in n for n in modules["requires_grad"]),
        "LoRA scope",
    )
    log = records(dest, "steps")
    n = 100 if smoke else 3300
    per = n // cfg["epochs"]
    require(len(log) == s["step"] == n and len(s["epochs"]) == cfg["epochs"], "unfinished")
    inspect_steps(log, plan["epochs"], train, cfg)
    events = records(dest, "validation")
    inspect_val(events, val, plan, cfg, per)
    for e in s["epochs"]:
        i = e["epoch"]
        steps = log[(i - 1) * per : i * per]
        selected = [x for r in steps for x in r["micro"]]
        require(
            len({x["id"] for x in selected})
            == len(selected)
            == e["visits"]
            == (800 if smoke else 8795)
            and Counter(x["kind"] for x in selected) == e["counts"]
            and math.isclose(weighted(steps), e["loss"])
            and e["validation"] == next(v for v in events if v["step"] == per * i),
            "epoch totals",
        )
        inspect_examples(load(dest / f"examples/epoch_{i}.json"), val, plan, cfg)
    for k, f in [("visits", "visits"), ("labels", "supervised_tokens"), ("tokens", "input_tokens")]:
        require(s[k] == sum(x[f] for x in log), "run totals " + k)
    require(s["peak_reserved"] < 24 and max(x["grad_norm"] for x in log) > 0, "memory or gradients")
    saved = records(dest, "checkpoints")
    require(
        {t for t in range(1, n + 1) if t % cfg["save_steps"] == 0 or t % per == 0}
        <= {c["step"] for c in saved},
        "checkpoint schedule",
    )
    valid = [p for p in checkpoints(dest) if valid_dir(p) and (p / "resume.pt").exists()]
    require(
        1 <= len(valid) <= cfg["keep_checkpoints"]
        and load(valid[0] / "trainer.json")["step"] == n
        and load(valid[0] / "manifest.json")["adapter"] != model["adapter_initial_sha256"],
        "last checkpoint",
    )
    restarts = records(dest, "resume")
    if smoke:
        require(
            any(r["step"] == 50 and r["verified"] and r["lr"] == log[50]["lr"] for r in restarts),
            "missing verified restart at 50",
        )
        require(
            {x["images"] for x in selected} == {0, 1, 2}
            and max(x["tokens"] for x in selected) >= 4000,
            "missing smoke coverage",
        )
        for start in [0, 50]:
            mem = [x["allocated_gib"] for x in log[start : start + 50]]
            require(
                st.median(mem[-10:]) - st.median(mem[:10]) < 1, "increasing live GPU allocations"
            )
        require(weighted(log[-10:]) <= max(2 * weighted(log[:10]), 1.0), "diverging smoke loss")
    else:
        best = min(s["epochs"], key=lambda e: e["validation"]["scores"]["all"]["loss"])
        require(
            best["epoch"] == s["best"]["epoch"] and s["best"] == load(dest / "best/source.json"),
            "best must use full validation",
        )
        for name in ("epoch_1", "epoch_2", "epoch_3", "best", "final"):
            require(valid_dir(dest / name), "adapter integrity " + name)
        for name, i in [("best", best["epoch"]), ("final", 3)]:
            require(
                digest(dest / name / "adapter_model.safetensors")
                == digest(dest / f"epoch_{i}/adapter_model.safetensors"),
                "saved copy " + name,
            )
        require(
            digest(valid[0] / "adapter_model.safetensors")
            == digest(dest / "final/adapter_model.safetensors"),
            "final checkpoint weights",
        )
    return dict(
        steps=n,
        verified=True,
        labels=s["labels"],
        visits=s["visits"],
        resume=restarts,
        saved_steps=[x["step"] for x in saved],
        errors=records(dest, "errors"),
        first_loss=log[0]["loss"],
        last_loss=log[-1]["loss"],
        first10=weighted(log[:10]),
        last10=weighted(log[-10:]),
        norm_max=max(x["grad_norm"] for x in log),
        norm_min=min(x["grad_norm"] for x in log),
        temp_max=max(x["temp_c"] for x in log),
        mean_utilization=st.mean(x["gpu_percent"] for x in log),
        min_free=min(x["free_gib"] for x in log),
        checkpoints=[str(p) for p in valid],
    )
