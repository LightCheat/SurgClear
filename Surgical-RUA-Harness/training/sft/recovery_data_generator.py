"""Validate corrective branches on a fresh MuJoCo development scene, without training."""

from collections import Counter

from rua_agent.tool_executor import ERRORS, display
from rua_agent.tool_schema import validate
from simulation.control import PiperController
from simulation.static_task import initialize
from trajectory_collection.replay import compare
from trajectory_collection.trajectory_schema import dump, load, public, rows

from .audit import DEV, OUT, VISUAL, ZERO
from .download import ROOT


def run(robot, cmd):
    name, args = cmd["name"], cmd["arguments"]
    if name not in (
        "get_tcp_pose",
        "move_to_pose",
        "move_relative",
        "set_suction",
        "wait",
        "retreat",
        "check_motion_status",
        "check_collision",
    ) or validate(name, args):
        raise ValueError(cmd)
    actual = display(public(getattr(robot, name)(**args)))
    if not actual["ok"]:
        actual["error"] = ERRORS[actual["code"]]
    return actual


def same_state(robot, row):
    compare(
        display(row["observation"]["robot_state"]),
        display(public(robot.get_robot_state())),
        "robot",
    )


def branches(report):
    robot = None
    checked = []
    skipped = 0
    for item in report["details"]:
        seed = item["seed"]
        if seed not in DEV or item["episode_id"] != f"episode_{seed - 11999:06d}":
            raise ValueError(seed)
        v, z = VISUAL / item["episode_id"], ZERO / item["episode_id"]
        if seed != 12000 and not item["visual_eligible"]:
            continue
        scene = load(v / "scenario.yaml")
        if scene != load(z / "scenario.yaml") or scene["seed"] != seed:
            raise ValueError("scenario mismatch")
        if robot is None:
            robot = PiperController(
                ROOT.parent / scene["tissue"], seed=0, kind="clean", seconds=scene["duration_s"]
            )
        source = list(rows(z / "trajectory.jsonl"))
        rejected = {}
        for r in source:
            if (
                r["sim_time"] == r["end_time"] == 0
                and r["tool_response"].get("failure_stage") == "preflight"
                and not r["observation"]["suction_state"]["enabled"]
            ):
                rejected.setdefault(r["tool_response"]["code"], r)
        # Additional IK probes at known test poses; never attribute these to the VLM.
        if seed != 12000 and (not rejected or seed % 5 == 0):
            rejected["ik_unreachable"] = None
        visual = list(rows(v / "trajectory.jsonl"))
        for code, fail in rejected.items():
            initialize(robot, scene)
            if fail:
                same_state(robot, fail)
                cmd = fail["tool_call"]
            else:
                cmd = dict(
                    name="move_to_pose",
                    arguments=dict(position_m=[0.038, -0.032, 0.978], quaternion_wxyz=[0, 0, 0, 1]),
                )
            negative = run(robot, cmd)
            if negative["code"] != code or negative["elapsed_s"] != 0 or negative["ok"]:
                raise ValueError("rejection did not reproduce")
            if fail:
                compare(
                    display(fail["tool_response"]),
                    {k: v for k, v in negative.items() if k != "error"},
                    "rejection",
                )
            if seed == 12000:
                # An actual model-initiated relative recovery, not the final completion claim.
                if not fail or code != "clearance_limit":
                    continue
                planned = source[fail["step_id"] :]
                origin = "local"
            else:
                first = next(
                    i for i, r in enumerate(visual) if r["tool_call"]["name"] == "get_tcp_pose"
                )
                planned = visual[first:]
                origin = "visual"
            same_state(robot, planned[0])
            start = robot.scene.film.sucked_ml
            for r in planned:
                same_state(robot, r)
                actual = run(robot, r["tool_call"])
                compare(display(r["tool_response"]), actual, "corrective continuation")
                if not actual["ok"] or actual.get("unsafe"):
                    raise ValueError("unsafe corrective continuation")
                if r["tool_call"]["name"] == "retreat":
                    break
            if (
                r["tool_call"]["name"] != "retreat"
                or robot.scene.pump
                or robot.check_collision()["unsafe"]
            ):
                raise ValueError("branch did not end safely")
            if robot.scene.film.sucked_ml - start <= 1e-10:
                skipped += 1
                continue
            checked.append(
                dict(
                    seed=seed,
                    origin=origin,
                    negative_step=fail["step_id"] if fail else None,
                    correction_step=planned[0]["step_id"],
                    rejected=cmd,
                    feedback=negative,
                )
            )
        print(seed, len(checked), flush=True)
    result = dict(
        verified=checked,
        skipped_without_progress=skipped,
        by_error=Counter(x["feedback"]["error"] for x in checked),
    )
    dump(OUT / "branches.json", result)
    print(result["by_error"])
    return result


if __name__ == "__main__":
    branches(load(OUT / "audit.json"))


def guard_probes(turns):
    """Reject invalid requests through the Phase 11 frame guard, without changing state."""
    from rua_agent.tool_executor import ToolExecutor

    from .trajectory_converter import Turn

    def unexpected(*args):
        raise ValueError("invalid call reached the simulation")

    guard = ToolExecutor(unexpected)
    used = set()
    for i, t in enumerate(turns):
        bad = None
        if (
            t.name == "observe_scene"
            and t.feedback["frame_id"] > 1
            and guard.observation.frame is None
            and "STALE_OBSERVATION" not in used
        ):
            bad = dict(name="detect_blood", arguments=dict(frame_id=t.feedback["frame_id"] - 1))
        if t.name == "localize_blood" and t.feedback["ok"] and "TARGET_LOST" not in used:
            bad = dict(
                name="localize_blood", arguments=dict(frame_id=t.frame, target_id="blood_999")
            )
        if bad:
            failure, _, executed = guard.execute(bad, i)
            if executed or failure["error"] not in ("STALE_OBSERVATION", "TARGET_LOST"):
                raise ValueError("unexpected guard response")
            used.add(failure["error"])
            yield i, Turn(bad, failure, guard.observation.frame)
        guard.observation.update(t.name, dict(t.feedback))
