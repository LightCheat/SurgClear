"""Fresh visual trajectories and independent, monitored replay. Simulation only."""

import atexit
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context

import mujoco as mj
import numpy as np

from blood_perception.segmentation.inference import BloodSegmenter
from experts.rule_based_expert import Config, VisualExpert
from experts.task_state_machine import Motion
from simulation.control import PiperController
from simulation.environment import film_camera
from simulation.static_task import initialize, materialize
from surgical_rua_harness import SurgicalRUAHarness
from trajectory_collection.audit import audit_episode
from trajectory_collection.episode_recorder import EpisodeRecorder
from trajectory_collection.replay import replay
from trajectory_collection.trajectory_schema import (
    INSTRUCTION,
    VERSION,
    dump,
    load,
    public,
)

from .safety import CHECKPOINT, EX, OUT, TISSUE, Monitor, compile_lib

QUOTAS = dict(single=15, double=20, triple=30, contrast=15, edge=10, residual=10)
N = dict(single=1, double=2, triple=3, contrast=2, edge=2, residual=1)
PILOT = ["single", "double", "triple", "contrast", "edge", "residual"] * 2 + [
    "triple",
    "double",
    "triple",
    "contrast",
]
BASE = 310000
POLICY = Config()


class Robot(PiperController):
    def reset(self, seed=None):
        super().reset(seed)
        rng = np.random.default_rng([int(seed), 12])
        self.scene.piper.place(
            self.d,
            1,
            np.array(
                [rng.uniform(0.04, 0.055), rng.uniform(-0.044, -0.030), rng.uniform(0.974, 0.981)]
            ),
        )
        mj.mj_forward(self.m, self.d)
        self.home_z = float(self.get_tcp_pose()["position_m"][2])
        self.hold = self.d.qpos[self.planner.q].copy()
        self.guard.ensure_safe(self.d)


class VisualMotion(Motion):
    def execute(self, plan, duration):
        # Fixed visual policy standoff. Does not inspect the guard or simulator.
        suction = np.array(plan["suction"])
        axis = np.array(plan["approach"]) - suction
        goal = suction + 0.0015 * axis / np.linalg.norm(axis)
        super().execute(dict(plan, suction=goal.tolist()), duration)


def scene(robot, seed, kind):
    rng = np.random.default_rng([seed, 34])
    cfg = materialize(robot, seed, pools=1)
    points = []
    low = (
        0.25
        if seed < 311000
        else float(rng.choice(load(EX / "manifests/limits.json")["formal_min_normal_z_mixture"]))
    )
    for j in range(N[kind]):
        for _ in range(300):
            point = robot.scene.surface.sample(rng, None, points, "hard")
            p = np.array(point["position"][:2])
            if point["normal"][2] < low:
                continue
            edge = max(abs(p))
            if edge > 0.072 or (kind == "edge" and not j and edge < 0.058):
                continue
            if any(np.linalg.norm(p - np.array(r["position"][:2])) < 0.031 for r in points):
                continue
            break
        else:
            raise ValueError("surface spacing")
        volume = rng.uniform(0.082, 0.193)
        sigma = rng.uniform(2.9, 4.65)
        if kind == "residual":
            volume, sigma = rng.uniform(0.026, 0.055), rng.uniform(2.3, 3.3)
        if kind == "contrast":
            volume, sigma = (
                (rng.uniform(0.185, 0.219), rng.uniform(4.25, 5.0))
                if j == 0
                else (rng.uniform(0.04, 0.06), rng.uniform(2.5, 3.1))
            )
        point.update(volume_ml=round(volume, 6), sigma_mm=round(sigma, 4))
        points.append(point)
    return dict(cfg, pools=points, category=kind, min_normal_z=low)


class Recorder(EpisodeRecorder):
    def record(self, name, args, decision, pre, raw):
        super().record(name, args, decision, pre, raw)
        self.after.append(
            dict(
                step_id=self.step,
                actual_after=public(self.robot.get_tcp_pose()),
                pump_after=public(self.robot.get_suction_state()),
            )
        )


class Run:
    def __init__(self):
        import cv2

        cv2.setNumThreads(1)
        self.c = Robot(TISSUE, seed=0, kind="clean", seconds=75.0)
        self.net = BloodSegmenter(CHECKPOINT, "cuda")
        self.camera = film_camera(self.c.scene)
        atexit.register(self.camera.close)
        self.monitor = Monitor(self.c)
        self.sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()

    def acquire(self, folder, seed, kind):
        start = time.perf_counter()
        folder.mkdir()
        c = self.c
        cfg = scene(c, seed, kind)
        initialize(c, cfg)
        cfg["home"] = c.get_tcp_pose()["position_m"]
        dump(folder / "scenario.yaml", cfg)
        np.save(folder / "initial_depth_mm.npy", c.scene.film.depth)
        dump(
            folder / "metadata.json",
            dict(
                schema_version=VERSION,
                episode_id=folder.name,
                seed=seed,
                expert="visual",
                policy=asdict(POLICY),
                policy_version="visual_v2_standoff_1.5mm",
                checkpoint_sha256=self.sha,
                instruction=INSTRUCTION,
                device="cuda",
                depth_unit="m",
                depth_type="axial",
                threshold=0.9,
            ),
        )
        self.monitor.start()
        tools = SurgicalRUAHarness(self.camera.capture, self.net, controller=c)
        with Recorder(folder, tools, c, self.camera, seed) as rec:
            rec.after = []
            policy = VisualExpert(rec.invoke, POLICY)
            policy.bot = VisualMotion(rec.invoke)
            outcome = policy.run()
            metrics = rec.metrics(outcome, 0.90)
        self.monitor.end(folder)
        dump(folder / "after.json", rec.after)
        metrics["collection_s"] = time.perf_counter() - start
        dump(folder / "metrics.json", metrics)
        return metrics

    def verify(self, folder):
        start = time.perf_counter()
        audit_episode(folder)
        # initialize() during replay resets the controller. Hook after initial blood placement
        # by arming the monitor after the robot's deterministic reset.
        robot = self.c
        original = robot.reset

        def reset(seed):
            original(seed)
            self.monitor.start()

        robot.reset = reset
        try:
            result = replay(folder, CHECKPOINT, session=self)
            stats = self.monitor.end(folder, "repeat_")
        finally:
            robot.reset = original
            self.monitor.active = False
        a, b = [np.load(folder / n) for n in ("substeps.npy", "repeat_substeps.npy")]
        result.update(
            same_substeps=a.shape == b.shape and bool(np.allclose(a, b, atol=1e-10, rtol=0)),
            guard_events=len(stats["events"]),
            final_safe=not self.c.check_collision()["unsafe"] and not self.c.scene.pump,
            home_error_m=float(
                np.linalg.norm(
                    np.subtract(
                        self.c.get_tcp_pose()["position_m"], load(folder / "scenario.yaml")["home"]
                    )
                )
            ),
            seconds=time.perf_counter() - start,
        )
        dump(folder / "replay.json", result)
        return result


def worker_init():
    global session
    session = Run()


def pool(workers):
    compile_lib()
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"), initializer=worker_init
    )


def acquire(job):
    seed, kind, pilot = job
    name = f"episode_{seed:06d}"
    folder = EX / "staging" / name
    if folder.exists() and not (folder / "metrics.json").exists():
        folder.rename(EX / "rejected" / (name + "_incomplete_" + str(time.time_ns())))
    if not folder.exists():
        session.acquire(folder, seed, kind)
    m = load(folder / "metrics.json")
    if pilot and not (folder / "replay.json").exists():
        session.verify(folder)
    return dict(
        seed=seed,
        kind=kind,
        ratio=m["clearance_ratio"],
        reason=m["reason"],
        guard=m["protection"],
        seconds=m["collection_s"],
    )


def pilot():
    fixtures = load(OUT / "fixtures.json")
    if len(fixtures) < 11 or not all(r["passed"] for r in fixtures):
        raise RuntimeError("fixtures")
    file = EX / "manifests/pilot.json"
    log = load(file) if file.exists() else dict(start=time.time(), entries=[])
    dump(file, log)
    jobs = [
        (BASE + i, k, True)
        for i, k in enumerate(PILOT)
        if BASE + i not in [j["seed"] for j in log["entries"]]
    ]
    with pool(5) as executor:
        for item in executor.map(acquire, jobs):
            log["entries"].append(item)
            print(item, flush=True)
            dump(file, log)
    log.setdefault("end", time.time())
    dump(file, log)


if __name__ == "__main__":
    pilot()
