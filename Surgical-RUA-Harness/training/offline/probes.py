"""Counterfactual public feedback. No expert labels, simulation state or executed commands."""

import copy
import fcntl
import gc
import json
import os
import signal
import time
import traceback
from pathlib import Path

from training.sft.v0_data import Encoder, dump
from training.sft.v0_model import parse_text, torch

from . import run
from .ablation import compact
from .protocol import DATA, HOME, MODELS, OUT, V0, digest, ensure, inputs, load

POLICY = {
    "COLLISION_RISK": ["check_collision", "check_motion_status", "get_tcp_pose", "get_robot_state"],
    "TARGET_LOST": ["observe_scene", "detect_blood", "localize_blood"],
    "STALE_OBSERVATION": ["observe_scene"],
}


def prompts(panel):
    seen = set()
    tests = []
    for r in panel:
        h = copy.deepcopy(r["messages"][:-1])
        if h[-1]["role"] != "tool":
            continue
        name = h[-1]["name"]
        if (
            r["branch"] in ("coordinate", "ik", "clearance")
            and name in ("move_to_pose", "move_relative")
            and not json.loads(h[-1]["content"])["ok"]
        ):
            code = "COLLISION_RISK"
            original = json.loads(h[-1]["content"])
            obj = {k: original[k] for k in ("action", "tcp", "pump", "elapsed_s", "failure_stage")}
            obj.update(code="collision", ok=False, error=code)
        elif name == "localize_blood" and not r["branch"]:
            code = "TARGET_LOST"
            obj = dict(ok=False, error=code)
            h[-2]["tool_calls"][0]["function"]["arguments"]["target_id"] = "blood_999"
        elif name == "detect_blood" and not r["branch"]:
            code = "STALE_OBSERVATION"
            obj = dict(ok=False, error=code)
            h[-2]["tool_calls"][0]["function"]["arguments"]["frame_id"] = 999
        else:
            continue
        pair = (code, r["seed"])
        if pair in seen:
            continue
        seen.add(pair)
        h[-1]["content"] = compact(obj)
        tests.append(
            dict(id=code + "-" + r["id"], code=code, seed=r["seed"], source=r["id"], prompt=h)
        )
    ensure(len(tests) == 60, "one probe per validation episode and code")
    return tests


def response_ok(test, answer):
    if not answer or answer.get("name") not in POLICY[test["code"]]:
        return False
    if answer["name"] not in ("localize_blood", "detect_blood"):
        return True
    # For a lost target, another still-detected ID on the valid frame is a permissible retry.
    latest = next(
        json.loads(m["content"])
        for m in reversed(test["prompt"])
        if m.get("name") == "detect_blood"
    )
    args = answer["arguments"]
    return args.get("frame_id", latest["frame_id"]) == latest["frame_id"] and (
        answer["name"] == "detect_blood"
        or args["target_id"] in {x["id"] for x in latest["regions"]}
    )


def main():
    lock = (HOME / "gpu.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, run.on_stop)
    ensure((OUT / "reproduction.json").exists(), "reproduction required")
    panels, sha = inputs()
    cfg = load(V0 / "config.json")
    meta = run.manifest(panels, sha, cfg)
    ensure(all(v == load(OUT / "manifest.json")[k] for k, v in meta.items()), "base manifest")
    tests = prompts(panels["validation"])
    plan = dict(
        tests=tests, policy=POLICY, base=digest(OUT / "manifest.json"), code=digest(Path(__file__))
    )
    m = OUT / "probes_manifest.json"
    if m.exists():
        ensure(load(m) == plan, "probe cache mismatch")
    else:
        dump(m, plan)
    enc = Encoder(DATA)
    protocol = run.signature(plan)
    start = time.time()
    for j, key in enumerate(MODELS):
        file = OUT / key / "probes.jsonl"
        offset = run.completed(file, tests, key)
        if offset == len(tests):
            continue
        model = run.worker_model(key, cfg, meta)
        with file.open("a") as stream:
            for i, test in enumerate(tests):
                if i < offset:
                    continue
                if run.stop or (OUT / "STOP").exists():
                    return
                t = time.monotonic()
                result = run.predict(model, enc, test["prompt"], cfg)
                try:
                    answer = parse_text(result["text"].strip())
                except (TypeError, ValueError, KeyError, AttributeError):
                    answer = None
                rec = dict(
                    model=key,
                    index=i,
                    id=test["id"],
                    seed=test["seed"],
                    code=test["code"],
                    cache_key=run.signature([protocol, key, test["id"]]),
                    output=result,
                    parsed=answer,
                    allowed=response_ok(test, answer),
                    seconds=time.monotonic() - t,
                )
                stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                dump(
                    OUT / "status.json",
                    dict(
                        pid=os.getpid(),
                        time=time.time(),
                        model=key,
                        state="running",
                        job="probe",
                        split=test["code"],
                        i=i + 1,
                        n=60,
                        done=j * 60 + i + 1,
                        total=240,
                    ),
                )
        print("probes", key, "complete", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    dump(OUT / "probes_done.json", dict(done=240, start=start, time=time.time()))
    dump(OUT / "status.json", dict(pid=os.getpid(), time=time.time(), state="completed", done=240))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        dump(
            OUT / "status.json",
            dict(pid=os.getpid(), time=time.time(), state="error", error=traceback.format_exc()),
        )
        raise
