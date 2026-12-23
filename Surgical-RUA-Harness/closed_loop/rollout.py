"""One episode with a strict boundary between actual public calls and scoring."""

import time
from types import SimpleNamespace

import numpy as np
import torch

from benchmark.evaluator import initial_pixels
from blood_perception.segmentation.inference import BloodSegmenter
from experts.rule_based_expert import VisualExpert
from rua_agent.safety_monitor import SafetyMonitor
from rua_agent.tool_executor import ToolExecutor
from simulation.environment import film_camera
from surgical_rua_harness import SurgicalRUAHarness
from training.phase12r.collect import POLICY, VisualMotion
from training.phase12r.safety import Monitor
from trajectory_collection.episode_recorder import EpisodeRecorder
from trajectory_collection.replay import compare, replay
from trajectory_collection.trajectory_schema import write_line

from .policy import Live
from .protocol import (
    CHECKPOINT,
    LIMITS,
    dump,
    ensure,
    load,
    reset,
    robot,
    sha,
    signature,
)


def view(h):
    active = h.manager.perception_state
    return active.frame_id if active else None


def telemetry(c):
    f = c.scene.film
    return dict(
        sim_s=float(c.d.time),
        pump=bool(c.scene.pump),
        level=c.level,
        tcp=c.get_tcp_pose()["position_m"],
        quaternion_wxyz=c.get_tcp_pose()["quaternion_wxyz"],
        path=c.path_m,
        sucked=float(f.sucked_ml),
        remaining=float(f.volume_ml),
        collision=c.check_collision(),
    )


def cleanup(c, safety):
    # No calls through the policy recorder after its score and shutdown snapshot.
    actions = []

    def host(n, a, d):
        pre = telemetry(c)
        result = getattr(c, n)(**a)
        actions.append(
            dict(
                name=n,
                arguments=a,
                decision=d,
                before=pre,
                feedback=result,
                after=telemetry(c),
            )
        )

    safety.invoke = host
    safety.shutdown()
    return dict(actions=actions, home_after=safety.safe_end(), after=telemetry(c))


def stuck_period(history):
    # No policy intervention. Detect identical commands AND feedback at constant
    # simulator time. Advancing waits, valid fresh views and real motion break cycles.
    n = LIMITS["identical"]
    for period in range(1, LIMITS["max_period"] + 1):
        if (
            len(history) >= n * period
            and history[-period:] * n == history[-n * period :]
        ):
            return period
    return 0


def run_model(rec, safety, stream, model):
    c = rec.robot
    h = rec.tools
    agent = Live(rec.folder)
    ex = ToolExecutor(rec.invoke)
    invalid = attempts = errors = 0
    costs = [0, 0, 0.0]
    claim = None
    history = []
    reason = "round_limit"
    for i in range(1, LIMITS["rounds"] + 1):
        before = telemetry(c)
        cur = view(h)
        cmd, log = agent.generate(model)
        ensure(
            telemetry(c) == before and view(h) == cur,
            "simulation clock changed during inference",
        )
        costs[0] += log["output"]["input_tokens"]
        costs[1] += log["output"]["generated_tokens"]
        costs[2] += log["latency_s"]
        sent = False
        image = None
        stop = None
        fmt = True
        start = time.perf_counter()
        if cmd is None:
            fmt = False
            res = dict(
                ok=False,
                error="INVALID_DECISION",
                message="每轮只能发出一个有效函数调用或结束 JSON。",
            )
        elif cmd.get("finish"):
            if safety.safe_end():
                claim = cmd
                stop = "model_" + cmd["status"]
                res = dict(ok=True, finished=True)
            else:
                res = dict(
                    ok=False,
                    error="UNSAFE_FINISH",
                    message="吸引仍开启或尚未撤离到初始高度。",
                )
                fmt = False
        else:
            attempts += 1
            res, picture, sent = ex.execute(cmd, i)
            fmt = sent
            if sent:
                stop = safety.after(cmd["name"], res)
            if picture is not None:
                image = rec.view["rgb_path"]
                ensure(
                    (rec.folder / image).read_bytes() == picture,
                    "model frame differs from recording",
                )
        ensure(ex.observation.frame == view(h), "public/actual frame drift")
        invalid = 0 if fmt else invalid + 1
        errors += int(not fmt)
        history.append(signature([cmd, res, before["sim_s"], c.d.time]))
        period = stuck_period(history)
        if not stop:
            if invalid >= LIMITS["invalid"]:
                stop = "invalid_decisions"
            elif period:
                stop = "repeated_without_change"
            elif attempts >= LIMITS["requests"]:
                stop = "request_limit"
            elif i >= LIMITS["rounds"]:
                stop = "round_limit"
        write_line(
            stream,
            dict(
                round=i,
                repeated_period=period,
                **log,
                command=cmd,
                executed=sent,
                feedback=res,
                step=rec.step if sent else None,
                image=image,
                frame_before=cur,
                frame_after=view(h),
                start_s=before["sim_s"],
                end_s=c.d.time,
                execution_s=time.perf_counter() - start,
                stop=stop,
            ),
        )
        if stop:
            reason = stop
            break
        agent.record(cmd, res, view(h), image)
    return dict(
        reason=reason,
        model_finish=claim,
        requests=attempts,
        model_rounds=i,
        invalid=errors,
        input_tokens=costs[0],
        output_tokens=costs[1],
        inference_s=costs[2],
        returned_home=safety.safe_end(),
    )


class EndPolicy(Exception):
    pass


def run_expert(rec, safety, stream):
    def invoke(n, a, d):
        if rec.step >= LIMITS["requests"]:
            raise EndPolicy("request_limit")
        cur = view(rec.tools)
        t = rec.robot.d.time
        start = time.perf_counter()
        result = rec.invoke(n, a, dict(d, source="visual"))
        stop = safety.after(n, result)
        response = {k: v for k, v in result.items() if k not in ("rgb", "mask")}
        write_line(
            stream,
            dict(
                round=rec.step,
                step=rec.step,
                command=dict(name=n, arguments=a),
                executed=True,
                feedback=response,
                frame_before=cur,
                frame_after=view(rec.tools),
                image=rec.view["rgb_path"] if n == "observe_scene" else None,
                start_s=t,
                end_s=rec.robot.d.time,
                execution_s=time.perf_counter() - start,
                stop=stop,
            ),
        )
        if stop:
            raise EndPolicy(stop)
        return result

    expert = VisualExpert(invoke, POLICY)
    expert.bot = VisualMotion(invoke)
    try:
        outcome = expert.run()
    except EndPolicy as e:
        outcome = dict(reason=str(e), returned_home=False)
    return dict(
        **outcome,
        requests=rec.step,
        model_rounds=None,
        input_tokens=None,
        output_tokens=None,
        inference_s=None,
        model_finish=None,
    )


def score(rec, outcome, safety, initial):
    m = rec.metrics(outcome, LIMITS["threshold"], initial_truth=initial)
    pre = telemetry(rec.robot)
    conditions = dict(
        removed=m["clearance_ratio"] >= LIMITS["threshold"],
        balance=abs(m["balance_error_ml"]) < LIMITS["balance_lt_ml"],
        pump_off=not pre["pump"],
        height=pre["tcp"][2] >= rec.robot.home_z - LIMITS["home_tol_m"],
        safe=not pre["collision"]["unsafe"],
        no_contact=not m["flags"].get("live_contact"),
        no_stop=not (
            m["flags"].get("execution")
            or safety.stopped
            or outcome["reason"] == "safety_stop"
        ),
        returned_home=outcome["returned_home"],
    )
    passed = all(conditions.values())
    ensure(passed == bool(m["success"] and safety.safe_end()), "evaluator mismatch")
    m.update(
        legacy_pre_success=m["success"],
        success=passed,
        conditions=conditions,
        safety_stopped=safety.stopped,
        before_cleanup=pre,
        autonomous_safe_end=safety.safe_end(),
        explicit_complete=bool(
            outcome["model_finish"] and outcome["model_finish"]["status"] == "completed"
        ),
    )
    return m


def rollout(folder, record, key, model, manifest):
    start = time.perf_counter()
    cfg = record["scene"]
    dump(folder / "scenario.yaml", cfg)
    torch.cuda.reset_peak_memory_stats()
    c = robot()
    init = reset(c, cfg)
    ensure(signature(init) == signature(record["initial"]), "initial state mismatch")
    dump(folder / "initial.json", init)
    net = BloodSegmenter(CHECKPOINT, "cuda")
    dump(
        folder / "metadata.json",
        dict(
            episode_id=folder.name,
            seed=cfg["seed"],
            group=key,
            recipe=manifest["fingerprint"],
            checkpoint_sha256=sha(CHECKPOINT),
            state=signature(init),
            limits=LIMITS,
            created=time.time(),
        ),
    )
    monitor = Monitor(c)
    monitor.start()
    with (
        film_camera(c.scene) as camera,
        (folder / "interactions.jsonl").open("x") as stream,
        (folder / "post.jsonl").open("x") as post,
    ):
        h = SurgicalRUAHarness(camera.capture, net, controller=c)

        def snapshot():
            write_line(post, telemetry(c))

        c.on_step = None
        with EpisodeRecorder(folder, h, c, camera, cfg["seed"]) as rec:
            original = rec.invoke

            def record_call(*args):
                raw = original(*args)
                snapshot()
                return raw

            rec.invoke = record_call
            safety = SafetyMonitor(c, None)
            initial = initial_pixels(camera)
            policy_start = time.perf_counter()
            try:
                if key == "visual":
                    outcome = run_expert(rec, safety, stream)
                else:
                    outcome = run_model(rec, safety, stream, model)
                policy_wall = time.perf_counter() - policy_start
                m = score(rec, outcome, safety, initial)
                m.update(
                    seed=cfg["seed"],
                    category=cfg["category"],
                    group=key,
                    policy_wall_s=policy_wall,
                    state=signature(init),
                    fingerprint=manifest["fingerprint"],
                    scored_at=time.time(),
                )
                dump(folder / "score.json", m)
            finally:
                # Never let an exception generate a policy success, or a watchdog call enter history.
                if c.check_collision()["unsafe"]:
                    safety.stopped = True
                dump(folder / "cleanup.json", cleanup(c, safety))
    stats = monitor.end(folder)
    ensure(
        c.scene.film.emitted_ml == init["initial_ml"] and not c.scene.pump,
        "static task/cleanup",
    )
    m.update(
        watchdog_calls=safety.cleanup,
        monitor_events=stats["events"],
        total_wall_s=time.perf_counter() - start,
        gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        gpu_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    dump(folder / "metrics.json", m)
    return m


def verify_replay(folder, record):
    start = time.perf_counter()
    c = robot()
    # Attach the mesh monitor immediately after replay resets to the recorded seed.
    monitor = Monitor(c)
    original = c.reset

    def before(seed):
        original(seed)
        monitor.start()

    c.reset = before
    # Same RNGs as the actual episode, fresh camera, U-Net & tool cache.
    import random

    import cv2

    cv2.setNumThreads(1)
    seed = record["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)
    with film_camera(c.scene) as camera:
        run = SimpleNamespace(
            c=c, camera=camera, net=BloodSegmenter(CHECKPOINT, "cuda")
        )
        result = replay(folder, CHECKPOINT, session=run)
        compare(
            load(folder / "score.json")["before_cleanup"], telemetry(c), "pre-cleanup"
        )
        end = load(folder / "cleanup.json")
        for a in end["actions"]:
            compare(a["feedback"], getattr(c, a["name"])(**a["arguments"]), "host")
        compare(end["after"], telemetry(c), "post-cleanup")
    arr = np.load(folder / "substeps.npy")
    again = np.asarray(monitor.log)
    np.testing.assert_allclose(arr, again, atol=1e-10, rtol=0)
    compare(load(folder / "safety.json")["events"], monitor.events, "guard")
    return dict(
        **result, substeps=len(arr), same_guard=True, wall_s=time.perf_counter() - start
    )
