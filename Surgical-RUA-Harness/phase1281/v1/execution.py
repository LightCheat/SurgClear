"""One greedy decision, zero or more sent atomic calls. No scoring context in Policy."""

import time
from unittest.mock import patch

from closed_loop import rollout as base
from closed_loop.protocol import LIMITS, signature
from rua_agent.tool_executor import ToolExecutor
from trajectory_collection.trajectory_schema import public, write_line

from . import fork
from .common import save, require
from .policy import make
from phase128.v1.state import pump_reply


def budget(i, requests, t):
    return dict(
        remaining_rounds=LIMITS["rounds"] - i,
        remaining_requests=LIMITS["requests"] - requests,
        remaining_sim_s=round(max(0, LIMITS["sim_s"] - t), 7),
    )


def halt(stop, invalid, period, remaining):
    if stop:
        return stop
    if invalid >= LIMITS["invalid"]:
        return "invalid_decisions"
    if period:
        return "repeated_without_change"
    if not remaining["remaining_requests"]:
        return "request_limit"
    if not remaining["remaining_rounds"]:
        return "round_limit"
    return None


def stalled(cmd, reply, t0, t1):
    # Use only command, public return and clock. Neither injected notes nor
    # accounting identifiers can reset the existing repeated-period detector.
    return signature([cmd, reply, t0, t1])


def run(rec, safety, stream, model, group, seed, tick, k, check_d):
    h, c = rec.tools, rec.robot
    policy = make(rec.folder, group)
    prefix = fork.Prefix(seed, k) if k else None
    started = time.perf_counter()
    prefix_wall = 0.0
    current_source = None
    atoms = []

    def invoke(n, args, meta):
        return rec.invoke(
            n,
            args,
            dict(
                meta, source=current_source, decision_id=i, substep_index=len(atoms) + 1
            ),
        )

    executor = ToolExecutor(invoke)
    requests = invalid = errors = 0
    costs = [0, 0, 0.0]
    history = []
    pump = False
    claim = None
    with (rec.folder / "decisions.jsonl").open("x") as dst:
        for i in range(1, LIMITS["rounds"] + 1):
            pre = base.telemetry(c)
            frame = base.view(h)
            before = requests
            if i <= k:
                cmd, log = prefix.reuse(i, policy)
            else:
                cmd, log = policy.generate(model)
                if check_d:
                    result = fork.probe(seed, k, cmd, log)
                    save(
                        rec.folder / "probe.json", dict(result=result, cmd=cmd, log=log)
                    )
                    raise ProbeDone

            require(
                base.telemetry(c) == pre and base.view(h) == frame,
                "physics advanced during inference",
            )
            require(
                log["context_audit"]["final_tokens"]
                == log["output"]["input_tokens"]
                <= 3876,
                "tokens",
            )
            if i > k:
                costs[0] += log["output"]["input_tokens"]
            if i > k:
                costs[1] += log["output"]["generated_tokens"]
            if i > k:
                costs[2] += log["latency_s"]
            t = time.perf_counter()
            stop = image = combo = None
            atoms = []

            def atom(action, source="model", virtual=None, charged=1):
                nonlocal requests, image, pump, current_source
                current_source = source
                begin = time.perf_counter()
                prior_frame = base.view(h)
                start = c.d.time
                require(requests + charged <= LIMITS["requests"], "request overflow")
                requests += charged
                sent = False
                end = None
                pic = None
                if virtual is not None:
                    reply = virtual
                else:
                    reply, png, sent = executor.execute(action, i)
                    if sent:
                        end = safety.after(action["name"], reply)
                        enabled, _ = pump_reply(action["name"], reply)
                        if isinstance(enabled, bool):
                            pump = enabled
                        if (
                            action["name"]
                            in (
                                "set_suction",
                                "set_suction_level",
                                "move_to_pose",
                                "move_relative",
                                "retreat",
                                "wait",
                            )
                            and enabled is None
                        ):
                            pump = None
                    if png is not None:
                        pic = rec.view["rgb_path"]
                        require(
                            (rec.folder / pic).read_bytes() == png, "image integrity"
                        )
                        image = pic
                require(
                    executor.observation.frame == base.view(h),
                    "frame changed outside observation contract",
                )
                require(public(reply) == reply, "private feedback")
                step = rec.step if sent else None
                item = dict(
                    round=i,
                    decision_id=i,
                    substep_index=len(atoms) + 1,
                    step=step,
                    step_id=step,
                    source=source,
                    command=action,
                    feedback=reply,
                    executed=sent,
                    charged=charged,
                    requests_before=requests - charged,
                    requests_after=requests,
                    image=pic,
                    frame_before=prior_frame,
                    frame_after=base.view(h),
                    start_s=start,
                    end_s=c.d.time,
                    execution_s=time.perf_counter() - begin,
                    stop=end,
                )
                atoms.append(item)
                return reply, end

            if cmd is None:
                fmt = False
                res = dict(
                    ok=False,
                    error="INVALID_DECISION",
                    message="每轮只能发出一个有效函数调用或结束 JSON。",
                )
                atom(None, virtual=res, charged=0)
            elif cmd.get("finish"):
                fmt = safety.safe_end()
                if fmt:
                    claim = cmd
                    stop = "model_" + cmd["status"]
                    res = dict(ok=True, finished=True)
                else:
                    res = dict(
                        ok=False,
                        error="UNSAFE_FINISH",
                        message="吸引仍开启或尚未撤离到初始高度。",
                    )
                atom(cmd, virtual=res, charged=0)
            else:
                res, stop = atom(cmd)
                fmt = atoms[0]["executed"]
            invalid = 0 if fmt else invalid + 1
            errors += int(not fmt)
            history.append(stalled(cmd, res, pre["sim_s"], c.d.time))
            period = base.stuck_period(history)
            stop = halt(stop, invalid, period, budget(i, requests, c.d.time))
            atoms[-1]["stop"] = stop
            steps = [x["step"] for x in atoms if x["executed"]]
            decision = dict(
                group=group,
                seed=seed,
                decision_id=i,
                round=i,
                repeated_period=period,
                **log,
                command=cmd,
                executed=bool(steps),
                feedback=res,
                step=steps[-1] if steps else None,
                step_ids=steps,
                requests_before=before,
                requests_after=requests,
                composite=combo,
                valid=bool(fmt),
                image=image,
                frame_before=frame,
                frame_after=base.view(h),
                start_s=pre["sim_s"],
                end_s=c.d.time,
                execution_s=time.perf_counter() - t,
                stop=stop,
            )
            require(len(atoms) == 1, "atomic protocol")
            if i <= k:
                prefix.check(i, decision, atoms[0], rec)
                require(not stop, "premature prefix termination")
            if hasattr(policy, "update"):
                policy.update(atoms[0], budget(i, requests, c.d.time))
            write_line(dst, decision)
            for j, x in enumerate(atoms):
                usage = (
                    log
                    if j == 0
                    else dict(
                        messages=log["messages"],
                        latency_s=0.0,
                        output=dict(input_tokens=0, generated_tokens=0),
                    )
                )
                write_line(stream, dict(x, repeated_period=period, **usage))
            if i == 1 or i % 8 == 0 or stop:
                tick(i, requests)
            if stop:
                break
            policy.record(cmd, res, base.view(h), image)
            if i == k:
                snap = prefix.snapshot(
                    rec, executor, policy, history, invalid, requests, pump
                )
                save(rec.folder / "snapshot.json", snap)
                if not check_d:
                    require(policy.tracker.k == k, "takeover drift")
                prefix_wall = time.perf_counter() - started
    return dict(
        reason=stop,
        prefix_wall_s=prefix_wall,
        prefix_k=k,
        generated_rounds=i - k,
        model_finish=claim,
        requests=requests,
        model_rounds=i,
        invalid=errors,
        input_tokens=costs[0],
        output_tokens=costs[1],
        inference_s=costs[2],
        returned_home=safety.safe_end(),
    )


class ProbeDone(Exception):
    pass


def execute(folder, record, group, model, key, tick, k=0, check_d=False):
    # Single-threaded scope only. Reuse original static scene, monitor, score
    # serialization and finally block. There is no callback from score to policy.
    def dispatch(*args):
        return run(*args, group, record["seed"], tick, k, check_d)

    with patch.object(base, "run_model", dispatch):
        try:
            return base.rollout(folder, record, group, model, key)
        except ProbeDone:
            require(check_d, "probe mode only")
            return None
