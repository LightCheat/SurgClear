"""Before rollouts: trace two validation outliers and exercise protections on isolated copies."""

import csv
import json
from collections import Counter
from unittest.mock import patch

import numpy as np

from blood_perception.segmentation.inference import BloodSegmenter
from experts.pose_generator import waypoints
from rua_agent.safety_monitor import SafetyMonitor
from rua_agent.tool_executor import ToolExecutor
from rua_agent.tool_schema import validate
from simulation.environment import film_camera
from simulation.piper_motion import Rejected, tcp
from surgical_rua_harness import SurgicalRUAHarness
from training.offline.diagnostics import feedback_categories
from trajectory_collection.trajectory_schema import rows

from .policy import decode
from .protocol import (
    CHECKPOINT,
    DATA,
    EX,
    OFFLINE,
    OUT,
    ensure,
    load,
    reset,
    robot,
    scene,
    sealed,
)


def prediction(model, ident):
    r = next(
        x
        for x in rows(OFFLINE / model / "generate_validation.jsonl")
        if x["id"] == ident
    )
    cmd = decode(r["output"]["text"])
    ensure(not validate(cmd["name"], cmd["arguments"]), "not schema-valid")
    return dict(id=ident, seed=r["seed"], raw=r["output"]["raw_text"], cmd=cmd)


def trace():
    with (OFFLINE / "geometry.csv").open(encoding="utf-8-sig") as src:
        worst = max(
            (
                x
                for x in csv.DictReader(src)
                if x["model"] == "epoch_2" and x["error_mm"]
            ),
            key=lambda x: float(x["error_mm"]),
        )
    refs = load(OFFLINE / "references.json")
    k = worst["id"]
    r = refs[k]
    item = prediction("epoch_2", k)
    hist = list(rows(EX / "accepted" / f"episode_{item['seed']}" / "trajectory.jsonl"))
    a = hist[r["source_step"] - 1]
    ensure(
        a["tool_call"] == r["source_decision"]
        and a["decision"]["target_id"] == r["target_id"],
        "source",
    )
    p = np.array(item["cmd"]["arguments"]["position_m"])
    tcp0 = r["measured_tcp"]["position_m"]

    def distance(q):
        return float(np.linalg.norm(p - q) * 1000)

    window = next(x for x in rows(DATA / "validation.jsonl") if x["id"] == k)
    candidates = []
    for m in window["messages"][:-1]:
        if m.get("name") == "localize_blood":
            v = json.loads(m["content"])
            plan = waypoints(v["samples"][0], hist[0]["tool_response"]["limits"])
            top = [*plan["approach"][:2], tcp0[2]]
            candidates.append(
                dict(
                    **v,
                    traverse=top,
                    distance_mm=distance(top),
                    approach_mm=distance(plan["approach"]),
                    surface_xy_mm=float(
                        np.linalg.norm(
                            p[:2] - np.array(v["samples"][0]["position_world"][:2])
                        )
                        * 1000
                    ),
                )
            )
    ensure(
        abs(distance(r["goal"]) - float(worst["error_mm"])) < 1e-3,
        "coordinate mismatch",
    )
    item.update(
        phase=r["phase"],
        step=r["source_step"],
        expert=a["tool_call"],
        target_id=r["target_id"],
        frame_id=r["source_frame"],
        tcp=r["measured_tcp"],
        error_mm=distance(r["goal"]),
        error_vector_mm=((p - r["goal"]) * 1000).tolist(),
        route_mm={name: distance(pt) for name, pt in r["route"].items()},
        public_candidates=candidates,
        full_alternatives=[
            dict(id=t, top=q, distance_mm=distance(q)) for t, q in r["alternatives"]
        ],
        coordinate="absolute world m, no rotation specified, TCP orientation held",
        rgb=str(
            DATA
            / next(
                b["image"]
                for m in window["messages"]
                if isinstance(m["content"], list)
                for b in m["content"]
                if b["type"] == "image"
            )
        ),
    )
    recovery = Counter()
    unmatched = []
    for x in rows(DATA / "validation.jsonl"):
        if x["kind"] != "recovery":
            continue
        tags, _ = feedback_categories(x)
        recovery[",".join(tags) or "before_warning"] += 1
        if not tags:
            unmatched.append(
                {
                    k: x[k]
                    for k in ("id", "seed", "step", "branch", "messages")
                    if k != "messages"
                }
                | {"next": x["messages"][-1]["tool_calls"][0]["function"]}
            )
    ensure(sum(recovery.values()) == 69 and len(unmatched) == 3, "recovery census")
    k3 = next(
        x["id"]
        for x in rows(DATA / "validation.jsonl")
        if x["seed"] == 310003 and x["step"] == 87 and x["origin"] == "visual"
    )
    y = prediction("epoch_3", k3)
    y.update(step=87, tcp=refs[k3]["measured_tcp"], expert=refs[k3]["source_decision"])
    y["world_goal"] = (
        np.array(y["tcp"]["position_m"]) + y["cmd"]["arguments"]["delta_m"]
    ).tolist()
    return dict(outlier=item, extreme=y, recovery=recovery, unmatched=unmatched)


def guard_probe(c, cmd):
    def state():
        return (
            c.d.qpos.tobytes(),
            c.d.qvel.tobytes(),
            c.d.ctrl.tobytes(),
            c.d.time,
            c.path_m,
            c.scene.film.depth.tobytes(),
            c.scene.film.time,
            c.revision,
            c.get_tcp_pose(),
        )

    def reject(cmd, code):
        before = state()
        with patch.object(c, "_step", side_effect=AssertionError("unsafe integration")):
            r = getattr(c, cmd["name"])(**cmd["arguments"])
        ensure(not r["ok"] and r["code"] == code and state() == before, code)
        return r

    delta = cmd["arguments"]["delta_m"]
    ensure(abs(delta[1] + 2.079921111111111) < 1e-10, "wrong outlier")
    p, r = tcp(c.d)
    result = reject(cmd, "workspace_limit")
    ensure(
        np.array_equal(result["target"]["position_m"], p + delta), "relative clipped"
    )
    absolute = reject(
        dict(name="move_to_pose", arguments=dict(position_m=delta)), "workspace_limit"
    )
    ensure(np.array_equal(absolute["target"]["position_m"], delta), "absolute clipped")
    for v in (np.nan, np.inf, -np.inf):
        for name, arg in (("move_relative", "delta_m"), ("move_to_pose", "position_m")):
            bad = dict(name=name, arguments={arg: [0, v, 0]})
            ensure(
                validate(name, bad["arguments"]) == "INVALID_ARGUMENTS",
                "nonfinite schema",
            )
            reject(bad, "invalid_argument")
    ensure(
        validate("move_relative", dict(delta_m=[0, 0, 0], frame="tool"))
        == "INVALID_ARGUMENTS",
        "frame",
    )
    reject(
        dict(
            name="move_to_pose",
            arguments=dict(position_m=p.tolist(), quaternion_wxyz=[0, 1, 0, 0]),
        ),
        "tilt_limit",
    )
    q = c.planner.q[0]
    scratch = c.planner.scratch
    import mujoco as mj

    mj.mj_copyData(scratch, c.m, c.d)
    scratch.qpos[q] = c.planner.limits[1, 0] + 0.01
    try:
        c.guard.ensure_safe(scratch)
    except Rejected as ex:
        ensure(ex.code == "joint_limit", "joint")
    else:
        raise AssertionError("joint")
    old = c.guard.ensure_safe
    count = 0

    def middle(d):
        nonlocal count
        if d is scratch:
            count += 1
            if count == 3:
                raise Rejected("collision", collision=True)
        return old(d)

    with patch.object(c.guard, "ensure_safe", middle):
        mid = reject(
            dict(name="move_relative", arguments=dict(delta_m=[-0.01, 0, 0])),
            "collision",
        )
    ensure(mid["failure_stage"] == "preflight" and count == 3, "waypoint")
    t0 = c.d.time

    def step(d):
        if d is c.d and d.time >= t0 + 2 * c.dt - 1e-10:
            raise Rejected("clearance_limit")
        return old(d)

    c.set_suction(True)
    with patch.object(c.guard, "ensure_safe", step):
        stop = c.wait(0.04)
    monitor = SafetyMonitor(c, None)
    ensure(
        monitor.after("wait", stop) == "safety_stop"
        and not c.scene.pump
        and abs(c.d.time - t0 - c.dt) < 1e-9
        and abs(c.scene.film.time - c.d.time) < 1e-9
        and not c.check_collision()["unsafe"],
        "rollback",
    )
    return dict(
        extreme=result,
        absolute=absolute,
        nonfinite_cases=6,
        wrong_frame=True,
        joint=True,
        tilt=True,
        injected_preflight=mid,
        injected_step=stop,
        watchdog_stop=monitor.stopped,
    )


def frames(c):
    net = BloodSegmenter(CHECKPOINT, "cuda")
    data = []
    with film_camera(c.scene) as camera:
        h = SurgicalRUAHarness(camera.capture, net, controller=c)
        ex = ToolExecutor(lambda n, a, d: getattr(h, n)(**a))

        def call(name, **args):
            cmd = dict(name=name, arguments=args)
            before = ex.observation.frame
            res, image, sent = ex.execute(cmd, len(data) + 1)
            live = h.manager.perception_state
            after = live.frame_id if live else None
            ensure(after == ex.observation.frame, "frame drift")
            data.append(
                dict(
                    command=cmd,
                    feedback=res,
                    sent=sent,
                    before=before,
                    after=after,
                    sim_s=c.d.time,
                    new_rgb=image is not None,
                )
            )
            return res

        call("observe_scene")
        target = call("detect_blood", frame_id=1)["regions"][0]["id"]
        call("detect_blood", frame_id=99)
        call("localize_blood", frame_id=1, target_id=target)
        call("wait", duration_s=0.04)
        call("detect_blood", frame_id=1)
        call("wait", duration_s=0.02)
        call("localize_blood", frame_id=1, target_id=target)
        call("observe_scene")
        call("detect_blood", frame_id=1)
        call("detect_blood", frame_id=2)
        call("observe_scene")
        call("set_suction", enabled=True)
        call("set_suction", enabled=False)
        ensure(
            [r["after"] for r in data]
            == [1, 1, 1, 1, None, None, None, None, 2, 2, 2, 3, None, None],
            "frame lifetime",
        )
        ensure(
            [
                i
                for i, r in enumerate(data)
                if r["feedback"].get("error") == "STALE_OBSERVATION"
            ]
            == [2, 5, 7, 9],
            "stale",
        )
    return data


def run():
    risk = trace()
    c = robot()
    cfg = scene(c, 12444000, "single")
    reset(c, cfg)
    risk["guard"] = guard_probe(c, risk["extreme"]["cmd"])
    # Restore the recorded validation joints in a throwaway state. No policy
    # receives a recorded command, pose or observation during rollouts.
    rec = list(rows(EX / "accepted/episode_310003/trajectory.jsonl"))[86]
    original = rec["observation"]["robot_state"]
    import mujoco as mj

    for side, (q, v, _, _) in zip(("left", "right"), c.scene.piper.arms, strict=True):
        c.d.qpos[q] = original["arms"][side]["position_rad"]
        c.d.qvel[v] = original["arms"][side]["velocity_rad_s"]
    mj.mj_forward(c.m, c.d)
    before = tcp(c.d)[0]
    ensure(
        np.allclose(before, risk["extreme"]["tcp"]["position_m"], rtol=0, atol=1e-10),
        "fixture TCP",
    )
    snap = (c.d.time, c.d.qpos.tobytes(), c.d.qvel.tobytes(), c.revision)
    with patch.object(c, "_step", side_effect=AssertionError("unsafe integration")):
        result = c.move_relative(**risk["extreme"]["cmd"]["arguments"])
    ensure(
        result["code"] == "workspace_limit"
        and np.array_equal(
            result["target"]["position_m"], risk["extreme"]["world_goal"]
        ),
        "original state",
    )
    ensure(
        snap == (c.d.time, c.d.qpos.tobytes(), c.d.qvel.tobytes(), c.revision),
        "fixture changed",
    )
    risk["original_pose_probe"] = result
    reset(c, cfg)
    risk["fault_copy"] = frames(c)
    sealed(OUT / "risk.json", risk)
    print("risk checks passed", risk["outlier"]["id"], risk["recovery"], flush=True)


if __name__ == "__main__":
    run()
