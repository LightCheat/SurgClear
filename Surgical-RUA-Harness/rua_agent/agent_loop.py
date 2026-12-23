"""One model generation per decision. No scripted sequence or privileged optimization."""

import time
from collections import Counter

from trajectory_collection.trajectory_schema import write_line

from .backends.base import BackendError, parse
from .context_manager import Context, compact
from .tool_executor import ToolExecutor
from .tool_schema import schemas


def run_loop(backend, invoke, safety, log, instruction, *, max_rounds=32):
    context = Context(instruction)
    executor = ToolExecutor(invoke)
    tools = schemas()
    errors = Counter()
    generated = invalid = attempts = executed = bad = 0
    tokens_in = tokens_out = cached = 0
    metered = 0
    inference = execution = 0.0
    previous = None
    repeated = 0
    reason = "round_limit"
    claim = None
    try:
        for turn in range(1, max_rounds + 1):
            messages, images = context.inputs()
            row = dict(round=turn, messages=messages, images=list(images))
            t = time.perf_counter()
            generated += 1
            try:
                reply = backend.generate(messages, tools, images)
            except BackendError as exc:
                dt = time.perf_counter() - t
                inference += dt
                write_line(log, dict(**row, latency_s=dt, backend_error=str(exc)))
                reason = "backend_error"
                break
            dt = time.perf_counter() - t
            inference += dt
            row.update(
                latency_s=dt,
                output=reply.message,
                model=reply.model,
                stop=reply.stop,
                usage=reply.usage,
            )
            if "prompt_tokens" in reply.usage and "completion_tokens" in reply.usage:
                tokens_in += reply.usage["prompt_tokens"]
                tokens_out += reply.usage["completion_tokens"]
                cached += (reply.usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                metered += 1
            try:
                cmd = parse(reply)
            except (TypeError, ValueError, KeyError, IndexError, AttributeError, RecursionError):
                cmd = None
            image = None
            stop = None
            if cmd is None:
                result = dict(
                    ok=False,
                    error="INVALID_DECISION",
                    message="每轮只能发出一个有效函数调用或结束 JSON。",
                )
            elif cmd.get("finish"):
                if safety.safe_end():
                    claim = cmd
                    reason = "model_" + cmd["status"]
                    write_line(log, dict(**row, finish=cmd))
                    break
                result = dict(
                    ok=False, error="UNSAFE_FINISH", message="吸引仍开启或尚未撤离到初始高度。"
                )
                cmd = None
            else:
                attempts += 1
                begin = time.perf_counter()
                result, image, sent = executor.execute(cmd, turn)
                elapsed = time.perf_counter() - begin
                execution += elapsed
                row.update(tool_call=cmd, executed=sent, execution_s=elapsed)
                if sent:
                    executed += 1
                    stop = safety.after(cmd["name"], result)
                else:
                    invalid += 1
                    cmd = None
            row["feedback"] = result
            write_line(log, row)
            if result.get("error"):
                errors[result["error"]] += 1
            bad = bad + 1 if cmd is None else 0
            fingerprint = compact([cmd, result])
            repeated = repeated + 1 if fingerprint == previous else 1
            previous = fingerprint
            if stop or bad >= 3 or repeated >= 4:
                reason = stop or ("invalid_decisions" if bad >= 3 else "repeated_without_change")
                break
            context.append(turn, cmd, result, image)
    finally:
        before_cleanup = safety.safe_end()
        safety.shutdown()
    return dict(
        reason=reason,
        model_finish=claim,
        autonomous_safe_end=before_cleanup,
        watchdog_calls=safety.cleanup,
        returned_home=safety.safe_end(),
        operations=attempts,
        model_rounds=generated,
        model_tool_calls=executed,
        invalid_calls=invalid,
        invalid_rate=invalid / attempts if attempts else None,
        error_counts=dict(errors),
        inference_s=inference,
        tool_wall_s=execution,
        metered_rounds=metered,
        input_tokens=tokens_in if metered else None,
        output_tokens=tokens_out if metered else None,
        cached_tokens=cached if metered else None,
    )
