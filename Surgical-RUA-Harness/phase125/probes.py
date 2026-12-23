"""Independent baseline counterfactuals. No calls here are used as model input."""

import hashlib
import pickle
import random

import mujoco as mj
import numpy as np
import torch

from blood_perception.segmentation.inference import BloodSegmenter
from closed_loop.protocol import CHECKPOINT, reset, robot
from closed_loop.rollout import Monitor, telemetry, view
from rua_agent.tool_executor import ToolExecutor
from simulation.environment import film_camera
from surgical_rua_harness import SurgicalRUAHarness
from trajectory_collection.replay import compare

from .common import (
    OLD,
    OUT,
    ensure,
    load,
    old_path,
    raw,
    rows,
    sealed,
    signature,
    table,
)


def digest(x):
    return hashlib.sha256(pickle.dumps(x, protocol=5)).hexdigest()


def rng():
    return dict(
        python=digest(random.getstate()),
        numpy=digest(np.random.get_state()),
        torch=digest(torch.get_rng_state().numpy()),
        cuda=digest(torch.cuda.get_rng_state().cpu().numpy()),
    )


def snapshot(c, h, ex):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mj.mj_stateSize(c.m, spec))
    mj.mj_getState(c.m, c.d, buf, spec)
    tracker = h.manager.tracker
    tr = tracker.previous
    obs = ex.observation
    return dict(
        integration=digest(buf),
        qpos=c.d.qpos.tolist(),
        qvel=c.d.qvel.tolist(),
        ctrl=c.d.ctrl.tolist(),
        hold=c.hold.tolist(),
        revision=c.revision,
        physical=telemetry(c),
        blood=digest(c.scene.film.depth),
        film_time=c.scene.film.time,
        last_motion=c.check_motion_status(),
        frame=view(h),
        frame_serial=h.manager._serial,
        tracker_serial=tracker.serial,
        tracker=digest(tr),
        frame_cache=digest(h.manager.perception_state),
        observation=dict(
            frame=obs.frame,
            regions=sorted(obs.regions or []),
            area=obs.area,
            pump=obs.active,
            since_view=obs.pumped_since_view,
        ),
        rng=rng(),
    )


def dry_probe(c):
    # Reproduce the implemented GridBlood candidates; no withdrawal, mutation or alternate pose.
    from suction_state import Terrain

    f = c.scene.film
    tip = c.d.site("suction_tip").xpos * 1000 - c.scene.origin
    axis = -c.d.site("suction_tip").xmat.reshape(3, 3)[:, 2]
    ii, jj = np.nonzero(f.depth > 1e-10)
    z = np.maximum(f.bed[ii, jj], np.minimum(f.bed[ii, jj] + f.depth[ii, jj], tip[2]))
    xyz = np.column_stack((f.axis[jj], f.axis[ii], z))
    delta = xyz - tip
    radius = c.scene.radius
    dist = np.linalg.norm(delta, axis=1)
    mask = dist < radius
    hemi = mask & (delta[:, 2] <= 0)
    sight = Terrain.weights(f, tip, xyz, radius) > 0
    orient = (delta @ axis) >= 0
    return dict(
        at=c.d.time,
        world_tip_m=c.d.site("suction_tip").xpos.tolist(),
        axis=axis.tolist(),
        radius_mm=radius,
        nearest_true_mm=float(dist.min()) if len(dist) else None,
        liquid_cells=len(ii),
        within=int(mask.sum()),
        below=int(hemi.sum()),
        line_of_sight=int(sight.sum()),
        direction=int((hemi & orient).sum()),
        effective=int((sight & orient).sum()),
    )


def probe(seed, stop=None, dry=None):
    folder = old_path("epoch_2", seed)
    actions = raw(folder)
    if stop:
        actions = actions[:stop]
    c = robot()
    ensure(
        signature(reset(c, load(folder / "scenario.yaml")))
        == signature(load(folder / "initial.json")),
        "state",
    )
    net = BloodSegmenter(CHECKPOINT, "cuda")
    monitor = Monitor(c)
    monitor.start()
    entry = {}
    samples = []
    post = iter(rows(folder / "post.jsonl"))
    with film_camera(c.scene) as camera:
        h = SurgicalRUAHarness(camera.capture, net, controller=c)
        ex = ToolExecutor(lambda n, a, d: getattr(h, n)(**a))
        for x in actions:
            cmd = x["command"]
            if not cmd or cmd.get("finish"):
                continue
            if dry and x["round"] == dry["start"]:
                initial = dry_probe(c)

                def sample():
                    if c.scene.pump:
                        samples.append(dry_probe(c))

                c.on_step = sample
            res, img, sent = ex.execute(cmd, x["round"])
            ensure(
                sent == x["executed"]
                and res == x["feedback"]
                and view(h) == x["frame_after"],
                "probe return",
            )
            if img:
                ensure(img == (folder / x["image"]).read_bytes(), "probe image")
            if sent:
                compare(next(post), telemetry(c), "probe telemetry")
            if dry and x["round"] == dry["end"]:
                break
        if stop:
            ensure(
                actions[-1]["feedback"].get("error") == "INSUFFICIENT_CLEARANCE",
                "wrong copy",
            )
            prefix = telemetry(c)
            reply = h.retreat()
            entry = dict(
                seed=seed,
                rejection_round=stop,
                prefix=prefix,
                retreat=reply,
                after=telemetry(c),
                safe=bool(
                    reply["ok"]
                    and not c.check_collision()["unsafe"]
                    and not c.scene.pump
                    and c.get_tcp_pose()["position_m"][2] >= c.home_z - 0.00015
                ),
            )
        else:
            ensure(samples and dry["removed_ml"] <= 1e-10, "missing sample")
            entry = dict(
                seed=seed,
                start=dry["start"],
                seconds=dry["seconds"],
                nearest_visible=dry["nearest_visible"],
                at_start=initial,
                throughout=samples,
                steps=len(samples),
                maxima={
                    k: max(x[k] for x in samples)
                    for k in (
                        "within",
                        "below",
                        "direction",
                        "line_of_sight",
                        "effective",
                    )
                },
                min_true_mm=min(
                    x["nearest_true_mm"]
                    for x in samples
                    if x["nearest_true_mm"] is not None
                ),
            )
        monitor.active = False
        entry["guard_events"] = monitor.events
        return entry


def run():
    folder = OUT / "probes"
    stalled = [
        x for x in table(OLD / "stalled_sequences.csv") if x["group"] == "epoch_2"
    ]
    tasks = []
    for e in stalled:
        seed = int(e["seed"])
        reject = next(
            x["round"]
            for x in raw(old_path("epoch_2", seed))
            if x["round"] >= int(e["start_round"])
            and x["executed"]
            and x["command"]["name"] in ("move_relative", "move_to_pose")
            and x["feedback"].get("error") == "INSUFFICIENT_CLEARANCE"
        )
        tasks.append(("retreat", seed, reject, None))
    for p in load(OLD / "pumps.json"):
        if p["group"] == "epoch_2" and not p["effective"]:
            tasks.append(("dry", p["seed"], None, p))
    ensure(len(tasks) == 14, "probe coverage")
    summary = []
    for kind, seed, stop, p in tasks:
        file = folder / f"{kind}_{seed}.json"
        if not file.exists():
            sealed(file, probe(seed, stop, p))
        d = load(file)
        summary.append(
            dict(
                kind=kind,
                seed=seed,
                **{
                    k: v
                    for k, v in d.items()
                    if k
                    in (
                        "start",
                        "min_true_mm",
                        "seconds",
                        "maxima",
                        "safe",
                        "rejection_round",
                    )
                },
            )
        )
        print(summary[-1], flush=True)
    sealed(folder / "summary.json", summary)


if __name__ == "__main__":
    run()
