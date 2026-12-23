"""Execute only local V0 policies. Reuse the original simulator, loop, guard and score."""

import gc
import shutil
import time
from functools import partial
from unittest.mock import patch

import torch

from closed_loop import rollout as base
from closed_loop.__main__ import check_cache, commit, reconcile
from closed_loop.policy import Live
from closed_loop.protocol import ROOT
from trajectory_collection.replay import compare
from trajectory_collection.trajectory_schema import write_line

from .common import (
    ARMS,
    DIR,
    LIMITS,
    MODELS,
    OLD,
    OUT,
    RULES,
    TASK,
    check_original,
    ensure,
    load,
    old_path,
    raw,
    rows,
    sealed,
    sha,
    signature,
)
from .policy import Variant
from .probes import digest, snapshot


def journal(event, **kw):
    with (OUT / "events.jsonl").open("a") as f:
        write_line(f, dict(time=time.time(), event=event, **kw))
    print(time.strftime("%F %T"), event, kw, flush=True)


def spec(original, debug):
    files = [
        DIR / s
        for s in (
            "common.py",
            "policy.py",
            "runner.py",
            "metrics.py",
            "geometry.py",
            "task.txt",
            "__main__.py",
            "audit.py",
            "probes.py",
            "run.sh",
        )
    ]
    return dict(
        inputs={p.name: sha(p) for p in files},
        original=original["fingerprint"],
        debug=debug["fingerprint"],
        seed_manifest=sha(OLD / "main.json"),
        sources={
            f"{m}/{q['seed']}": sha(old_path(m, q["seed"]) / "complete.json")
            for m in MODELS
            for q in original["scenarios"]
        },
        rules=RULES,
        limits=LIMITS,
        exact_T=TASK,
        format="F only after public rejection. Preserve F and latest pair, trim whole turns. Same v0_02 prompt otherwise.",
        conditions={a: dict(F="F" in a, T="T" in a) for a in ARMS},
        models=MODELS,
        forks=sha(OUT / "audit/forks.json"),
        probes=sha(OUT / "probes/summary.json"),
        base_reused=40,
        endpoints="raw legacy, exclude unable from success, strict additionally requires completed and recheck. Report execution before cleanup.",
        schedule="debug FT then same-prefix A/F (B), full E2 F,T,FT and E3 F,T,FT from reset. Separate datasets.",
        errors="preserve policy failures, no resampling. Stop and archive unfinished runs on infrastructure faults.",
    )


def manifest(stage, create=False):
    origin, debug = check_original()
    verify = spec(origin, debug)
    ensure(
        load(OUT / "rules.json") == RULES
        and not load(OUT / "audit/audit.json")["discrepancies"],
        "audit incomplete",
    )
    key = "pilot" if stage == "pilot" else "freeze"
    path = OUT / (key + ".json")
    if create and not path.exists():
        if stage != "pilot":
            ensure(
                load(OUT / "pilot.json")["protocol"] == loadable(verify)
                and (OUT / "pilot_done.json").exists(),
                "debug protocol mismatch",
            )
            ensure((OUT / "tests_pass.json").exists(), "preflight gate")
        data = dict(
            protocol=verify,
            created=time.time(),
            free_bytes=shutil.disk_usage(ROOT).free,
            scenarios=debug["scenarios"][:1]
            if stage == "pilot"
            else origin["scenarios"],
            recipe=origin["recipe"],
            stage=key,
        )
        ensure(data["free_bytes"] > 15 * 2**30, "disk space")
        sealed(path, dict(**data, fingerprint=signature(data)))
        journal("frozen", stage=key, fingerprint=signature(data))
    saved = load(path)
    ensure(
        signature(saved["protocol"]) == signature(verify)
        and saved["fingerprint"]
        == signature({k: v for k, v in saved.items() if k != "fingerprint"}),
        "protocol mismatch",
    )
    return saved


def loadable(v):
    import json

    return json.loads(json.dumps(v))


def jobs(m, stage):
    if stage == "pilot":
        yield "epoch_2", "FT", m["scenarios"][0], 0
    elif stage == "branch":
        forks = {x["seed"]: x["fork"] for x in load(OUT / "audit/forks.json")}
        for s in m["scenarios"]:
            if s["seed"] in forks:
                for arm in ("A", "B"):
                    yield "epoch_2", arm, s, forks[s["seed"]]
    elif stage == "main":
        for k in MODELS:
            for a in ARMS[1:]:
                for s in m["scenarios"]:
                    yield k, a, s, 0


def path_for(stage, group, arm, seed):
    if stage == "main" and arm == "A":
        return old_path(group, seed)
    return OUT / stage / group / arm / str(seed)


def cache(m, stage, group, arm, s, fork):
    key = dict(
        freeze=m["fingerprint"],
        stage=stage,
        group=group,
        arm=arm,
        seed=s["seed"],
        scene=signature(s),
        fork=fork,
    )
    return dict(fingerprint=signature(key), cache_key=key)


def fork_runner(parent, fork, arm, folder):
    """Replay *only* the archived past. No later actions are provided to either continuation."""
    import itertools

    prefix = list(itertools.islice(rows(parent / "interactions.jsonl"), fork))
    prior = [x for x in prefix if x["executed"]]
    old_post = list(itertools.islice(rows(parent / "post.jsonl"), len(prior)))
    ensure(
        len(prefix) == fork
        and prefix[-1]["feedback"].get("error") == "INSUFFICIENT_CLEARANCE",
        "fork alignment",
    )
    original = base.run_model
    executor = base.ToolExecutor

    def run(rec, safety, stream, model):
        c = rec.robot
        live_ex = None

        class HostExecutor(executor):
            def __init__(self, invoke):
                nonlocal live_ex
                super().__init__(invoke)
                live_ex = self

        class Replay(Variant):
            def __init__(self, f):
                super().__init__(f, "A" if arm == "A" else "F")

            def record(self, cmd, res, frame, image):
                idx = len(self.history)
                if idx < fork:
                    x = prefix[idx]
                    ensure(
                        x["command"] == cmd
                        and x["feedback"] == res
                        and frame == x["frame_after"]
                        and image == x["image"],
                        "prefix public mismatch",
                    )
                    if image:
                        ensure(sha(folder / image) == sha(parent / image), "prefix RGB")
                    if x["executed"]:
                        compare(
                            old_post[x["step"] - 1], base.telemetry(c), "prefix live"
                        )
                super().record(cmd, res, frame, image)

            def generate(self, model):
                n = len(self.history)
                if n < fork:
                    x = prefix[n]
                    seen = Live.prompt(self)
                    ensure(
                        seen == x["messages"]
                        and x["start_s"] == c.d.time
                        and x["frame_before"] == base.view(rec.tools),
                        "prefix history drift",
                    )
                    return x["command"], dict(
                        messages=seen,
                        output=x["output"],
                        latency_s=0.0,
                        replayed_prefix=True,
                    )
                if n == fork:
                    actual = snapshot(c, rec.tools, live_ex)
                    actual.update(
                        history=signature(prefix),
                        next_base=signature(Live.prompt(self)),
                        visited=digest(self.visited),
                        remaining=dict(
                            rounds=LIMITS["rounds"] - n,
                            requests=LIMITS["requests"]
                            - sum("name" in (x["command"] or {}) for x in prefix),
                            sim_s=LIMITS["sim_s"] - c.d.time,
                        ),
                    )
                    sealed(folder / "at_fork.json", actual)
                return super().generate(model)

        with (
            patch.object(base, "Live", Replay),
            patch.object(base, "ToolExecutor", HostExecutor),
        ):
            return original(rec, safety, stream, model)

    return run


def execute(m, stage, group, arm, s, fork, model, folder, key):
    sealed(folder / "cache_key.json", key["cache_key"])
    parent = old_path(group, s["seed"])
    change = (
        patch.object(base, "run_model", fork_runner(parent, fork, arm, folder))
        if fork
        else patch.object(base, "Live", partial(Variant, arm=arm))
    )
    with change:
        base.rollout(folder, s, group, model, key)


def verify_run(m, stage, g, a, s, fork, p, key):
    metrics = reconcile(p, g, s, key)
    log = raw(p)
    ensure(load(p / "cache_key.json") == key["cache_key"], "cache identity")
    for i, x in enumerate(log):
        if i < fork:
            ensure(x.get("replayed_prefix"), "prefix not identified")
        else:
            audit = x["context_audit"]
            ensure(
                x["output"]["input_tokens"] == audit["final_tokens"], "token accounting"
            )
            ensure(("T" in a) == (TASK in x["messages"][0]["content"]), "T mismatch")
            ensure(
                bool(audit["feedback"])
                == bool(audit["active"] and a in ("F", "FT", "B")),
                "feedback loss",
            )
    if fork:
        prev = old_path(g, s["seed"])
        at = load(p / "at_fork.json")
        archive = raw(prev)

        def stamp(x):
            return (
                x["output"]["token_hash"],
                x["command"],
                x["feedback"],
                x["frame_after"],
                x["end_s"],
            )

        ensure(
            at["next_base"] == signature(archive[fork]["messages"]),
            "next historical prompt mismatch",
        )
        for name in ("trajectory.jsonl", "evaluation.jsonl", "post.jsonl"):
            # Exact checks over the entire physical prefix, including robot state and liquid telemetry.
            import itertools

            n = sum(x["executed"] for x in log[:fork])
            for x, y in zip(
                itertools.islice(rows(p / name), n),
                itertools.islice(rows(prev / name), n),
                strict=True,
            ):
                ensure(x == y, "recorded prefix differs: " + name)
        if a == "B":
            other = load(path_for(stage, g, "A", s["seed"]) / "at_fork.json")
            ensure(at == other, "branch states or RNG differ")
        suffix = [
            i + 1 for i, (x, y) in enumerate(zip(log, archive)) if stamp(x) != stamp(y)
        ]
        if len(log) != len(archive):
            suffix.append(min(len(log), len(archive)) + 1)
        sealed(
            p / "match.json",
            dict(
                fork=fork,
                original_prefix=True,
                original_next_context=True,
                matched_to_A=a == "B",
                agrees_with_original=not suffix,
                first_difference=suffix[0] if suffix else None,
                current=signature(at),
                six=[
                    {
                        k: x[k]
                        for k in (
                            "round",
                            "command",
                            "feedback",
                            "frame_after",
                            "end_s",
                        )
                    }
                    for x in log[fork : fork + 6]
                ],
            ),
        )
    return metrics


def main_batch(stage):
    m = manifest(stage, create=stage == "pilot")
    if stage == "main":
        ensure((OUT / "branch_done.json").is_file(), "finish paired fork first")
    model = loaded = None
    plan = list(jobs(m, stage))
    journal("start", stage=stage, total=len(plan))
    for i, (g, a, s, fork) in enumerate(plan, 1):
        folder = path_for(stage, g, a, s["seed"])
        key = cache(m, stage, g, a, s, fork)
        if check_cache(key, g, s, folder):
            continue
        state = dict(stage=stage, model=g, arm=a, seed=s["seed"], index=i)
        if (OUT / "STOP").exists():
            journal("pause", **state)
            return False
        journal("start_case", **state)
        if not (folder / "metrics.json").is_file():
            if folder.exists():
                dest = (
                    OUT
                    / "interrupted"
                    / stage
                    / g
                    / a
                    / (folder.name + "_" + str(time.time_ns()))
                )
                dest.parent.mkdir(exist_ok=True, parents=True)
                folder.rename(dest)
            if loaded != g:
                model = None
                gc.collect()
                torch.cuda.empty_cache()
                from training.offline.run import worker_model

                t = time.perf_counter()
                model = worker_model(
                    g,
                    m["recipe"]["config"],
                    dict(
                        adapters={
                            k: v["sha256"]
                            for k, v in m["recipe"]["weights"]["adapters"].items()
                        }
                    ),
                )
                journal(
                    "model_ready", stage=stage, model=g, seconds=time.perf_counter() - t
                )
                loaded = g
            folder.mkdir(exist_ok=False, parents=True)
            execute(m, stage, g, a, s, fork, model, folder, key)
        metrics = verify_run(m, stage, g, a, s, fork, folder, key)
        replay = base.verify_replay(folder, s)
        if not (folder / "replay.json").exists():
            sealed(folder / "replay.json", replay)
        commit(key, g, s, folder)
        journal(
            "done",
            **state,
            legacy=metrics["success"],
            reason=metrics["reason"],
            rounds=metrics["model_rounds"],
            clearance=metrics["clearance_ratio"],
            seconds=metrics["total_wall_s"],
            replay_s=replay["wall_s"],
        )
        gc.collect()
    ensure(
        all(
            check_cache(
                cache(m, stage, g, a, s, n), g, s, path_for(stage, g, a, s["seed"])
            )
            for g, a, s, n in plan
        ),
        "completion",
    )
    sealed(
        OUT / (stage + "_done.json"), dict(freeze=m["fingerprint"], verified=len(plan))
    )
    journal("complete", stage=stage, total=len(plan))
    return True


def status():
    for stage in ("pilot", "branch", "main"):
        f = OUT / ("pilot.json" if stage == "pilot" else "freeze.json")
        if not f.exists():
            continue
        from collections import Counter

        m = load(f)
        total = Counter()
        done = Counter()
        for g, a, s, n in jobs(m, stage):
            key = f"{stage}/{g}/{a}"
            total[key] += 1
            p = path_for(stage, g, a, s["seed"])
            if (p / "complete.json").exists():
                done[key] += 1
            elif (p / "interactions.jsonl").exists():
                print(
                    "partial",
                    key,
                    s["seed"],
                    len((p / "interactions.jsonl").read_bytes().splitlines()),
                )
        for k in total:
            print(k, done[k], "/", total[k])
