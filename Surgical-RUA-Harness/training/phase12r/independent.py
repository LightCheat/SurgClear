"""Second pass: re-integrate all normal trajectories and save pre-descent fork states."""

import time

import mujoco as mj
import numpy as np

from trajectory_collection.replay import replay
from trajectory_collection.trajectory_schema import dump, load

from . import collect
from .quality import assess
from .safety import CHECKPOINT, EX

STATE = mj.mjtState.mjSTATE_INTEGRATION


def _inspect_one(folder):
    session = collect.session
    original = assess(folder)
    if not original["passed"]:
        return dict(ok=False, reason="source_integrity", seed=original["seed"])
    robot = session.c
    reset = robot.reset
    descend = robot.move_relative
    snap = {}

    def begin(seed):
        reset(seed)
        session.monitor.start()

    def capture(*args, **kwargs):
        if not snap:
            state = np.empty(mj.mj_stateSize(robot.m, STATE))
            mj.mj_getState(robot.m, robot.d, state, STATE)
            if (
                robot.scene.pump
                or robot.scene.film.sucked_ml
                or not np.array_equal(
                    robot.scene.film.depth, np.load(folder / "initial_depth_mm.npy")
                )
            ):
                raise ValueError("not the first descent")
            snap.update(
                state=state, hold=robot.hold.copy(), time=robot.scene.film.time, path=robot.path_m
            )
        return descend(*args, **kwargs)

    robot.reset = begin
    robot.move_relative = capture
    started = time.perf_counter()
    try:
        summary = replay(folder, CHECKPOINT, session=session)
        safety = session.monitor.end(folder, "independent_")
    finally:
        robot.reset = reset
        robot.move_relative = descend
        session.monitor.active = False
    before = np.load(folder / "substeps.npy")
    after = np.load(folder / "independent_substeps.npy")
    m = load(folder / "metrics.json")
    cfg = load(folder / "scenario.yaml")
    final = robot.get_robot_state()
    film = robot.scene.film
    checks = dict(
        replay=summary["verified"],
        ratio=film.sucked_ml / m["initial_ml"] >= 0.95,
        balance=abs(m["initial_ml"] - film.sucked_ml - film.volume_ml - film.overflow_ml) < 1e-8,
        no_guard=not safety["events"],
        full=safety["expected"] == safety["states"] and safety["clock_ok"],
        positive=safety["swept_lower_m"] > 0,
        pose=bool(np.linalg.norm(np.subtract(cfg["home"], final["tcp"]["position_m"])) < 0.00015),
        safe=not final["collision"]["unsafe"],
        off=not final["suction"]["enabled"],
        trace=before.shape == after.shape and bool(np.allclose(before, after, rtol=0, atol=1e-10)),
    )
    np.savez(folder / "fork.npz", **snap)
    info = dict(
        seed=cfg["seed"],
        name=folder.name,
        ok=all(checks.values()),
        checks={k: bool(v) for k, v in checks.items()},
        seconds=time.perf_counter() - started,
    )
    dump(folder / "independent.json", info)
    return info


def inspect_one(folder):
    """Keep data failures diagnostic and let the quota loop replace the episode."""
    started = time.perf_counter()
    try:
        result = _inspect_one(folder)
    except (ValueError, AssertionError, KeyError, IndexError, EOFError) as exc:
        result = dict(ok=False, reason="integrity_or_replay", message=str(exc)[:500])
    if not result["ok"]:
        result.update(
            name=folder.name,
            seed=int(folder.name.split("_")[-1]),
            seconds=time.perf_counter() - started,
        )
        dump(folder / "independent.json", result)
    return result


def run():
    while True:
        folders = sorted((EX / "accepted").glob("episode_*"))
        if len(folders) != 100:
            raise ValueError("complete quotas first")
        todo = [f for f in folders if not (f / "independent.json").exists()]
        if todo:
            with collect.pool(5) as executor:
                for info in executor.map(inspect_one, todo):
                    print(info["seed"], info["ok"], round(info["seconds"], 2), flush=True)
        invalid = [f for f in folders if not load(f / "independent.json")["ok"]]
        if not invalid:
            break
        for f in invalid:
            q = load(f / "quality.json")
            q.update(passed=False, exclusions=q["exclusions"] + ["independent_failed"])
            dump(f / "quality.json", q)
            f.rename(EX / "rejected" / f.name)
        from .batch import run as resume

        resume()
    dump(
        EX / "reports/independent.json",
        dict(completed=time.time(), episodes=[load(f / "independent.json") for f in folders]),
    )


if __name__ == "__main__":
    run()
