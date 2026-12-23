"""python -m closed_loop {risks,debug,freeze,main,replay,status,report}"""

import argparse
import fcntl
import gc
import time
import traceback

from trajectory_collection.trajectory_schema import rows, write_line

from .protocol import (
    OUT,
    ROOT,
    ensure,
    freeze,
    load,
    sealed,
    sha,
    signature,
    verify,
)


def journal(event, **kw):
    with (OUT / "events.jsonl").open("a") as dest:
        write_line(dest, dict(utc_s=time.time(), event=event, **kw))
    print(time.strftime("%F %T"), event, kw, flush=True)


def plan(m):
    for group in (
        ["epoch_2"]
        if m["stage"] == "debug"
        else ["epoch_2", "original", "epoch_1", "epoch_3", "visual"]
    ):
        for s in m["scenarios"]:
            folder = OUT / m["stage"] / group / str(s["seed"])
            yield group, s, folder


def check_cache(m, group, s, folder):
    expected = dict(
        manifest=m["fingerprint"],
        group=group,
        state=signature(s["initial"]),
        seed=s["seed"],
    )
    if not (folder / "complete.json").exists():
        return False
    marker = load(folder / "complete.json")
    ensure(marker["key"] == expected, "wrong cache key")
    for name, value in marker["files"].items():
        ensure(sha(folder / name) == value, "cache integrity failure " + name)
    ensure(load(folder / "replay.json")["verified"], "missing replay")
    return True


def commit(m, group, s, folder):
    key = dict(
        manifest=m["fingerprint"],
        group=group,
        state=signature(s["initial"]),
        seed=s["seed"],
    )
    files = {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "complete.json"
    }
    sealed(folder / "complete.json", dict(key=key, files=files))


def reconcile(folder, group, s, m):
    d = load(folder / "metrics.json")
    ensure(
        d["fingerprint"] == m["fingerprint"]
        and d["group"] == group
        and d["seed"] == s["seed"]
        and signature(load(folder / "initial.json"))
        == d["state"]
        == signature(s["initial"]),
        "wrong episode",
    )
    calls = list(rows(folder / "interactions.jsonl"))
    trace = list(rows(folder / "trajectory.jsonl"))
    sent = [a for a in calls if a["executed"]]
    ensure(len(trace) == len(sent) == d["tool_calls"], "call count")
    ensure(len(list(rows(folder / "post.jsonl"))) == len(trace), "post count")
    for i, (log, line) in enumerate(zip(sent, trace, strict=True), 1):
        ensure(
            log["step"] == i
            and log["command"] == line["tool_call"]
            and log["start_s"] == line["sim_time"]
            and log["end_s"] == line["end_time"],
            "call drift",
        )
    if group != "visual":
        ensure(
            len(calls) == d["model_rounds"]
            and sum(a["output"]["generated_tokens"] for a in calls)
            == d["output_tokens"],
            "usage",
        )
        seen = set()
        from training.sft.encoding import images
        from trajectory_collection.trajectory_schema import PRIVATE

        for a in calls:
            ensure(set(images(a["messages"])) <= seen, "future image")
            text = str(a["messages"])
            ensure(not any(k in text for k in PRIVATE), "private input detected")
            if a["image"]:
                seen.add(a["image"])
    return d


def batch(m, verify_only=False):
    import torch

    from .rollout import rollout, verify_replay

    stage = m["stage"]
    loaded = model = None
    for group, s, p in plan(m):
        info = dict(stage=stage, group=group, seed=s["seed"])
        if check_cache(m, group, s, p):
            if verify_only:
                reconcile(p, group, s, m)
                if not verify_replay(p, s)["verified"]:
                    raise ValueError(p)
                journal("replay_verified", **info)
            continue
        ensure(not verify_only, f"missing {p}")
        if (OUT / "STOP").exists():
            journal("paused", **info)
            return
        journal("begin", **info)
        if not (p / "metrics.json").is_file():
            if p.exists():
                archive = (
                    OUT
                    / "interrupted"
                    / stage
                    / group
                    / (p.name + "_" + str(time.time_ns()))
                )
                archive.parent.mkdir(exist_ok=True, parents=True)
                p.rename(archive)
            if loaded != group:
                model = None
                gc.collect()
                torch.cuda.empty_cache()
                if group != "visual":
                    from training.offline.run import worker_model

                    t = time.perf_counter()
                    adapters = {
                        k: v["sha256"]
                        for k, v in m["recipe"]["weights"]["adapters"].items()
                    }
                    model = worker_model(
                        group, m["recipe"]["config"], dict(adapters=adapters)
                    )
                    journal(
                        "model_ready",
                        group=group,
                        stage=stage,
                        seconds=time.perf_counter() - t,
                        gpu_gib=torch.cuda.memory_allocated() / 2**30,
                    )
                loaded = group
            p.mkdir(exist_ok=False, parents=True)
            rollout(p, s, group, model, m)
        d = reconcile(p, group, s, m)
        result = verify_replay(p, s)
        if not (p / "replay.json").exists():
            sealed(p / "replay.json", result)
        commit(m, group, s, p)
        journal(
            "done",
            **info,
            success=d["success"],
            reason=d["reason"],
            clearance=d["clearance_ratio"],
            calls=d["tool_calls"],
            wall_s=d["total_wall_s"],
            replay_s=result["wall_s"],
        )
        gc.collect()
    if verify_only:
        return
    entries = [load(p / "metrics.json") for _, _, p in plan(m)]
    ensure(all(check_cache(m, g, s, p) for g, s, p in plan(m)), "unverified episodes")
    sealed(
        OUT / (stage + "_pass.json"),
        dict(
            episodes=len(entries),
            fingerprint=m["fingerprint"],
            calls=sum(x["tool_calls"] for x in entries),
            verified=len(entries),
            coverage=sorted(set().union(*(e["tool_counts"] for e in entries))),
        ),
    )
    journal("stage_verified", stage=stage, count=len(entries))


def status():
    for stage in ("debug", "main"):
        file = OUT / (stage + ".json")
        if not file.exists():
            continue
        m = load(file)
        for group in dict.fromkeys(g for g, s, p in plan(m)):
            folders = [p for g, s, p in plan(m) if g == group]
            missing = [p.name for p in folders if not (p / "complete.json").exists()]
            print(
                stage,
                group,
                f"{len(folders) - len(missing)}/{len(folders)}",
                "missing",
                ",".join(missing) or "none",
            )
            for p in folders:
                f = p / "interactions.jsonl"
                if f.exists() and p.name in missing:
                    print("partial", p.name, len(f.read_bytes().splitlines()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices="risks debug freeze main replay status report".split()
    )
    a = ap.parse_args().action
    if a == "status":
        return status()
    if a == "report":
        from .report import report

        return report()
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "outputs/training/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal("start", action=a)
        try:
            if a == "risks":
                from .risks import run

                return run()
            ensure((OUT / "risk.json").is_file(), "run risks first")
            if a == "debug":
                batch(freeze("debug"))
            elif a == "freeze":
                d = freeze("main")
                journal("frozen", fingerprint=d["fingerprint"])
            else:
                ensure((OUT / "debug_pass.json").exists(), "debug first")
                batch(verify("main"), a == "replay")
        except BaseException:
            journal("infrastructure_exception", action=a, detail=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
