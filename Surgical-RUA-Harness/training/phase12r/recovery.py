"""Separate counterfactual rollouts from independently replayed pre-descent snapshots."""

import hashlib
import time

import mujoco as mj
import numpy as np

from experts.pose_generator import waypoints
from experts.suction_strategy import choose_sample, dwell
from experts.target_selector import rank_targets
from rua_agent.tool_executor import ToolExecutor
from simulation.static_task import initialize
from surgical_rua_harness import SurgicalRUAHarness
from trajectory_collection.replay import compare
from trajectory_collection.trajectory_schema import dump, load, public, rows

from . import collect
from .collect import POLICY, VisualMotion
from .independent import STATE
from .safety import EX

BRANCHES = EX / "branches"


def rollout(folder, kind, steps, out, repeat):
    session = collect.session
    robot = session.c
    scenario = load(folder / "scenario.yaml")
    initialize(robot, scenario)
    first = next(i for i, r in enumerate(steps) if r["tool_call"]["name"] == "move_relative")
    tools = SurgicalRUAHarness(session.camera.capture, session.net, controller=robot)
    raw = {}

    def invoke(name, args, meta):
        raw.clear()
        raw.update(getattr(tools, name)(**args))
        return raw.copy()

    executor = ToolExecutor(invoke)
    transcript = []

    def call(name, **args):
        action = dict(name=name, arguments=args)
        response, rgb, executed = executor.execute(action, first + len(transcript) + 1)
        if not executed:
            raise ValueError("branch call did not execute")
        entry = dict(cmd=action, feedback=response, frame=executor.observation.frame)
        if rgb:
            entry["image"] = hashlib.sha256(rgb).hexdigest() + ".png"
            if repeat:
                if (out / entry["image"]).read_bytes() != rgb:
                    raise ValueError("branch RGB mismatch")
            else:
                (out / entry["image"]).write_bytes(rgb)
        transcript.append(entry)
        return public(raw.copy())

    if kind == "no_progress":
        # Reconstruct the perception tracker from the same initial image.
        call("observe_scene")
        call("detect_blood", frame_id=1)
        if transcript[-1]["feedback"]["visible_pixels"] != next(
            r["metrics"]["visible_blood_pixels"]
            for r in steps
            if r["tool_call"]["name"] == "detect_blood"
        ):
            raise ValueError("fork detection differs")
        transcript.clear()
    with np.load(folder / "fork.npz") as snap:
        mj.mj_setState(robot.m, robot.d, snap["state"], STATE)
        mj.mj_forward(robot.m, robot.d)
        robot.scene.film.time = float(snap["time"])
        robot.scene.elapsed = robot.d.time
        robot.hold = snap["hold"].copy()
        robot.path_m = float(snap["path"])
        robot.revision += 1
    executor.observation.frame = None
    executor.observation.regions = None
    compare(
        steps[first]["observation"]["robot_state"]["tcp"],
        robot.get_robot_state()["tcp"],
        "fork TCP",
    )
    start = robot.d.time
    session.monitor.start()
    if kind == "no_progress":
        # Inject an ineffective intake before reaching the suction point. Never label the injection.
        call("set_suction", enabled=True)
        call("wait", duration_s=0.12)
        call("set_suction", enabled=False)
        if robot.scene.film.sucked_ml > 1e-10:
            raise ValueError("initial intake was effective")
        bot = VisualMotion(lambda name, args, decision: call(name, **args))
        bot.home = steps[0]["tool_response"]["tcp"]
        bot.limits = steps[0]["tool_response"]["limits"]
        bot.end = scenario["duration_s"]
        bot.return_home()
        fid = call("observe_scene")["frame_id"]
        det = call("detect_blood", frame_id=fid)
        if transcript[-1]["feedback"].get("warning") != "NO_SUCTION_PROGRESS":
            raise ValueError("no public stall")
        targets = []
        for reg in det["regions"]:
            loc = call("localize_blood", target_id=reg["id"], frame_id=fid, sample_count=10)
            if loc["samples"]:
                targets.append(loc)
        tcp = call("get_tcp_pose")["position_m"]
        target = rank_targets(targets, tcp, POLICY.selector, POLICY.weights)[0]
        sample = choose_sample(target, POLICY.strategy, [])
        bot.execute(waypoints(sample, bot.limits), dwell(target))
        supervised = [
            i
            for i, r in enumerate(transcript)
            if r["cmd"]["name"] in ("observe_scene", "detect_blood", "localize_blood")
            and r["feedback"]["ok"]
        ]
        supervised.extend([2, 3])
    else:
        locs = [
            r["tool_response"]
            for r in steps[:first]
            if r["tool_call"]["name"] == "localize_blood" and r["tool_response"].get("samples")
        ]
        limits = steps[0]["tool_response"]["limits"]
        tip = steps[first]["observation"]["robot_state"]["tcp"]["position_m"]
        chosen = rank_targets(
            locs, steps[0]["tool_response"]["tcp"]["position_m"], POLICY.selector, POLICY.weights
        )[0]
        patch = choose_sample(chosen, POLICY.strategy, [])
        plan = waypoints(patch, limits)
        if kind == "coordinate":
            failed = call("move_relative", delta_m=patch["position_world"], speed_m_s=0.075)
        elif kind == "ik":
            failed = call(
                "move_to_pose", position_m=tip, quaternion_wxyz=[0, 0, 0, 1], speed_m_s=0.075
            )
        else:
            failed = call(
                "move_to_pose",
                position_m=[*tip[:2], limits["workspace_m"][0][2] + 0.0001],
                speed_m_s=0.075,
            )
        if failed["ok"] or failed["failure_stage"] != "preflight" or robot.d.time != start:
            raise ValueError("injection did not remain a rejected prediction")
        call("check_collision")
        pose = call("get_tcp_pose")
        axis = np.subtract(plan["approach"], plan["suction"])
        goal = np.array(plan["suction"]) + 0.0015 * axis / np.linalg.norm(axis)
        delta = (goal - pose["position_m"]).tolist()
        compare(steps[first]["tool_call"]["arguments"]["delta_m"], delta, "expert correction")
        for r in steps[first:]:
            cmd = r["tool_call"]
            if cmd["name"] == "move_relative":
                result = call("move_relative", delta_m=delta, speed_m_s=0.075)
            else:
                result = call(cmd["name"], **cmd["arguments"])
            result.pop("episode", None)
            compare(
                {k: v for k, v in r["tool_response"].items() if k != "episode"}, result, "branch"
            )
            if cmd["name"] == "retreat":
                break
        supervised = [1, 2, 3]
    safety = session.monitor.end(out, "repeat_" if repeat else "")
    film = robot.scene.film
    if (
        any(e["kind"] != "forecast" for e in safety["events"])
        or safety["swept_lower_m"] <= 0
        or not safety["clock_ok"]
        or safety["states"] != 1 + round((robot.d.time - start) / robot.dt)
        or film.sucked_ml < 0.001
        or robot.scene.pump
        or robot.check_collision()["unsafe"]
        or abs(film.emitted_ml - film.sucked_ml - film.volume_ml - film.overflow_ml) > 1e-8
        or any(not transcript[i]["feedback"]["ok"] for i in supervised)
    ):
        raise ValueError("branch did not pass")
    return dict(
        kind=kind,
        source=folder.name,
        prefix=first,
        transcript=transcript,
        labels=sorted(supervised),
        initial_s=start,
        seconds=robot.d.time - start,
        removed_ml=film.sucked_ml,
        states=safety["states"],
        sweep=safety["swept_lower_m"],
    )


def job(params):
    folder, kind = params
    out = BRANCHES / folder.name / kind
    out.mkdir(parents=True, exist_ok=True)
    path = out / "verified.json"
    if not path.exists():
        started = time.perf_counter()
        steps = list(rows(folder / "trajectory.jsonl"))
        if not load(folder / "independent.json")["ok"]:
            raise ValueError("parent not accepted")
        a = rollout(folder, kind, steps, out, False)
        b = rollout(folder, kind, steps, out, True)
        compare(a, b, "branch replay")
        np.testing.assert_allclose(
            np.load(out / "substeps.npy"), np.load(out / "repeat_substeps.npy"), atol=1e-10, rtol=0
        )
        dump(path, dict(**a, verified=True, wall_s=time.perf_counter() - started))
    return folder.name, kind


def run():
    manifest = load(EX / "manifests/split.json")
    plan = []
    for i, item in enumerate(manifest["episodes"]):
        kind = ["coordinate", "clearance", "ik"][i % 3]
        parent = EX / "accepted" / item["episode"]
        plan.append((parent, kind))
        if i % 10 == 0:
            plan.append((parent, "no_progress"))
    dump(EX / "manifests/recovery.json", [[f.name, k] for f, k in plan])
    with collect.pool(5) as executor:
        for i, record in enumerate(executor.map(job, plan), 1):
            print(i, record, flush=True)


if __name__ == "__main__":
    run()
