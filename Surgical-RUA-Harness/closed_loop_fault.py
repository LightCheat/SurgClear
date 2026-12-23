"""Isolated dropped-frame probe for models with zero natural stale events. No paired score."""

import fcntl
import gc
import time
from pathlib import Path
from unittest.mock import patch

import torch

from blood_perception.segmentation.inference import BloodSegmenter
from closed_loop import rollout
from closed_loop.protocol import (
    CHECKPOINT,
    LIMITS,
    MODELS,
    OUT,
    ROOT,
    ensure,
    load,
    reset,
    robot,
    sealed,
    sha,
    signature,
    verify,
)
from closed_loop.review import stale_events
from rua_agent.safety_monitor import SafetyMonitor
from rua_agent.tool_executor import ToolExecutor
from simulation.environment import film_camera
from surgical_rua_harness import SurgicalRUAHarness
from training.offline.run import worker_model
from trajectory_collection.episode_recorder import EpisodeRecorder
from trajectory_collection.trajectory_schema import rows


def probe(folder, record, model):
    seed = record["seed"]
    c = robot()
    ensure(
        signature(reset(c, record["scene"])) == signature(record["initial"]), "reset"
    )
    marker = {}
    with film_camera(c.scene) as camera:
        tools = SurgicalRUAHarness(
            camera.capture, BloodSegmenter(CHECKPOINT, "cuda"), controller=c
        )

        class DropOnce(ToolExecutor):
            def execute(self, cmd, turn):
                if (
                    not marker
                    and cmd["name"] == "detect_blood"
                    and self.observation.frame is not None
                    and self.observation.check(cmd["name"], cmd["arguments"]) is None
                ):
                    # No action edited or added. Lose the two cache references together.
                    marker.update(
                        round=turn, before=self.observation.frame, time=c.d.time
                    )
                    self.observation.frame = None
                    self.observation.regions = None
                    tools.manager.invalidate()
                return super().execute(cmd, turn)

        class WindowEnd(Exception):
            pass

        class Window(rollout.Live):
            def generate(self, model):
                if (
                    marker
                    and len(self.history) >= marker["round"] + LIMITS["stale_window"]
                ):
                    raise WindowEnd
                return super().generate(model)

        with (
            EpisodeRecorder(folder, tools, c, camera, seed) as rec,
            (folder / "interactions.jsonl").open("x") as stream,
        ):
            safety = SafetyMonitor(c, None)
            monitor = rollout.Monitor(c)
            monitor.start()
            with (
                patch.object(rollout, "ToolExecutor", DropOnce),
                patch.object(rollout, "Live", Window),
            ):
                try:
                    stop = rollout.run_model(rec, safety, stream, model)["reason"]
                except WindowEnd:
                    stop = "diagnostic_window_end"
                finally:
                    sealed(folder / "cleanup.json", rollout.cleanup(c, safety))
            monitor.end(folder)
    calls = list(rows(folder / "interactions.jsonl"))
    if not marker:
        return dict(injected=False, reason=stop)
    x = calls[marker["round"] - 1]
    ensure(
        not x["executed"]
        and x["feedback"]["error"] == "STALE_OBSERVATION"
        and x["frame_after"] is None,
        "expected rejection",
    )
    event = next(e for e in stale_events(calls) if e["round"] == marker["round"])
    event.update(kind="injected_frame_drop", injected=True, marker=marker, reason=stop)
    return event


def main():
    with (ROOT / "outputs/training/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m = verify("main")
        ensure(
            load(OUT / "main_pass.json")["fingerprint"] == m["fingerprint"],
            "main incomplete",
        )
        record = load(OUT / "debug.json")["scenarios"][0]
        cfg = m["recipe"]
        adapters = {k: v["sha256"] for k, v in cfg["weights"]["adapters"].items()}
        target = OUT / "probe"
        groups = [
            k
            for k in MODELS
            if not any(
                x["feedback"].get("error") == "STALE_OBSERVATION"
                for s in m["scenarios"]
                for x in rows(OUT / "main" / k / str(s["seed"]) / "interactions.jsonl")
            )
        ]
        sealed(
            target / "plan.json",
            dict(
                groups=groups,
                seed=record["seed"],
                initial=signature(record["initial"]),
                code=sha(Path(__file__)),
                manifest=m["fingerprint"],
                description="copy of first debug seed, first valid detection loses frame just before dispatch, up to six further decisions",
            ),
        )
        result = {}
        for key in groups:
            folder = target / key
            if not (folder / "result.json").exists():
                if folder.exists():
                    folder.rename(target / (key + "_aborted_" + str(time.time_ns())))
                folder.mkdir()
                model = worker_model(key, cfg["config"], dict(adapters=adapters))
                event = probe(folder, record, model)
                del model
                gc.collect()
                torch.cuda.empty_cache()
                sealed(folder / "result.json", event)
            event = load(folder / "result.json")
            result[key] = {k: v for k, v in event.items() if k != "window"}
            print(key, result[key], flush=True)
        sealed(target / "summary.json", result)


if __name__ == "__main__":
    main()
