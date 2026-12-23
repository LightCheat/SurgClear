"""Independent CPU checks on immutable logs. No simulator, model, or mutable policy."""

import hashlib
import json
from pathlib import Path

import numpy as np

from rua_agent.backends.base import Reply, parse
from rua_agent.context_manager import compact
from rua_agent.tool_executor import ToolExecutor
from training.sft.trajectory_converter import START, select, short
from trajectory_collection.trajectory_schema import PRIVATE, public

from .baseline import signature
from .common import ROOT, SWITCH, lines, load, record, require
from .memory import Progress
from .metrics import derive, streams
from .schema import NAMES, validate
from .state import State, pump_reply

TASK = (ROOT / "phase125/task.txt").read_text().strip()
BLOCKED = PRIVATE | {
    "clearance_ratio",
    "real_clearance",
    "actual_ml",
    "initial_ml",
    "oracle",
    "scenario_seed",
    "sucked",
    "episode_id",
    "scene_id",
    "before_cleanup",
    "/home/",
    "depth/",
    "outputs/",
    "rgb/",
}


def clean_text(messages, seed):
    """Paths in multimodal transport metadata are not rendered text."""
    refs = []
    texts = []
    for item in messages:
        content = item["content"]
        if isinstance(content, list):
            for part in content:
                if part["type"] == "image":
                    refs.append(part["image"])
                else:
                    require(part["type"] == "text", "unknown multimodal block")
                    texts.append(part["text"])
        else:
            texts.append(content)
        texts.append(compact(item.get("tool_calls", [])))
    text = "\n".join(texts)
    require(
        not any(x in text for x in BLOCKED) and str(seed) not in text, "private input"
    )
    return refs


def decode(out):
    """Use the original strict wire format. Check command/output alignment."""
    require(
        0 < out["input_tokens"] <= 3876 and 0 < out["generated_tokens"] <= 220,
        "context / generation bounds",
    )
    require(
        len(out["token_ids"]) == out["generated_tokens"]
        and hashlib.sha256(
            np.asarray(out["token_ids"], dtype=np.int64).tobytes()
        ).hexdigest()
        == out["token_hash"],
        "token audit",
    )
    if out["generated_tokens"] >= 220 and not out["raw_text"].endswith("<|im_end|>"):
        return None
    raw = out["text"].strip()
    if raw.startswith("<tool_call>") and raw.endswith("</tool_call>"):
        raw = raw.removeprefix("<tool_call>").removesuffix("</tool_call>").strip()
    try:
        return parse(Reply({"content": raw}, {}, "local"))
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        return None


def _pair(d, combo):
    cmd = d["command"]
    value = d["feedback"]
    if (
        not cmd
        or cmd.get("finish")
        or validate(cmd["name"], cmd["arguments"], enabled=combo)
    ):
        return [{"role": "user", "content": "调用未执行。" + compact(value)}]
    name = cmd["name"]
    value = value if name in NAMES else short(name, value)
    body = compact(value)
    if d["image"]:
        body = [{"type": "text", "text": body}, {"type": "image", "image": d["image"]}]
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": cmd}],
        },
        {"role": "tool", "name": name, "content": body},
    ]


def _bundles(messages):
    i = 3
    while i < len(messages):
        width = 2 if messages[i]["role"] == "assistant" else 1
        require(
            i + width <= len(messages)
            and messages[i + width - 1]["role"] == ("tool" if width == 2 else "user"),
            "orphaned turn",
        )
        yield messages[i : i + width]
        i += width


def _matches(actual, expected):
    if actual == expected:
        return True
    # Live reduces sample lists to one previously measured point. No next-action labels.
    if (
        len(actual) != 2
        or len(expected) != 2
        or actual[0] != expected[0]
        or expected[1]["name"] != "localize_blood"
    ):
        return False
    resp = json.loads(expected[1]["content"])
    for s in resp.get("samples") or []:
        sample = select(s, "position_world surface_normal_world nearby_top_m")
        if actual[1] == dict(
            expected[1], content=compact(dict(resp, samples=[sample]))
        ):
            return True
    return False


def check_prompt(d, seed, group, history, frames, state, progress):
    msgs = d["messages"]
    require(
        msgs[0] == dict(START[0], content=START[0]["content"] + "\n" + TASK),
        "system/T prompt drift",
    )
    refs = clean_text(msgs, seed)
    require(all(x in frames for x in refs), "future or missing image")
    audit = d["context_audit"]
    require(
        audit["final_tokens"] == d["output"]["input_tokens"], "rendered token mismatch"
    )
    if group == "A":
        require(audit["arm"] == "T" and not audit["feedback"], "not baseline T")
        notes = []
    else:
        brief = audit["compact"]
        notes = [
            state.render_state(compact=brief) if state else "",
            progress.render_progress(with_state=bool(state), compact=brief)
            if progress
            else "",
        ]
        require(audit["notes"] == notes, "public note drift")
        for k, src in (("state", state), ("progress", progress)):
            require(audit.get(k) == (src.snapshot() if src else None), "noncausal " + k)
            require(bool(audit[k + "_tokens"]) == bool(src), "note token mismatch")
        require(audit["history_turns"] == len(history), "history crossed episodes")
    lines_ = [t for t in notes if t]
    if not history:
        require(
            msgs[1:]
            == [dict(START[1], content="\n".join([START[1]["content"], *lines_]))],
            "initial context",
        )
        return
    require(msgs[1] == START[1] and msgs[2]["role"] == "user", "user message drift")
    title, *notes_in_prompt = msgs[2]["content"].split("\n")
    require(notes_in_prompt == lines_, "missing or unexpected note")
    preamble, sep, body = title.partition("{")
    require(
        preamble
        in (
            "公开历史节选。按调用顺序列出，旧图仅供对比。",
            "公开历史节选。旧图仅供对比。",
        ),
        "bad summary",
    )
    note = json.loads(sep + body)
    require(
        note.keys() <= {"valid_frame", "pump", "home_tcp", "patches"}
        and note["valid_frame"] == d["frame_before"],
        "public frame drift",
    )
    if "pump" in note:
        require(type(note["pump"]) is bool, "non-boolean pump summary")
    if "home_tcp" in note:
        require(
            len(history[0]) == 2
            and note["home_tcp"] == json.loads(history[0][-1]["content"])["tcp"],
            "source of home",
        )
    if "patches" in note:
        known = []
        for pair in history:
            if pair[-1].get("name") == "localize_blood":
                fb = json.loads(pair[-1]["content"])
                known.extend(
                    [
                        fb["target_id"],
                        s["position_world"],
                        s["surface_normal_world"],
                        s["nearby_top_m"],
                    ]
                    for s in fb.get("samples") or []
                )
        require(
            all(item in known for item in note["patches"]), "unknown localized patch"
        )
    bundles = list(_bundles(msgs))
    require(bundles and _matches(bundles[-1], history[-1]), "latest feedback missing")
    # Reverse subsequence: each rendered pair must have an earlier public producer.
    index = len(history) - 1
    for pair in reversed(bundles):
        while index >= 0 and not _matches(pair, history[index]):
            index -= 1
        require(index >= 0, "invented, reordered, or future tool feedback")
        index -= 1
    if group != "A" and d["frame_before"] is not None:
        require(frames and frames[-1] in refs, "current frame missing")


def check_plan(cmd, combo, steps, requests, pump=None):
    """Check expansion independently of the composite implementation."""
    require(
        not any(
            s["command"] and s["command"].get("name") in NAMES
            for s in steps
            if s["executed"]
        ),
        "nested combination",
    )
    if not combo["legal"]:
        require(
            len(steps) == 1
            and not steps[0]["executed"]
            and steps[0]["command"] == cmd
            and not combo["actual"]
            and not combo["feedback"]["ok"]
            and combo["skipped"] == combo["plan"],
            "invalid preflight charged or sent incorrectly",
        )
        return
    name, args = cmd["name"], cmd["arguments"]
    require(not validate(name, args), "invalid legal composite")
    if name == "observe_and_detect":
        frame = (
            steps[0]["feedback"]["frame_id"]
            if len(steps) > 1
            else "$observe_scene.frame_id"
        )
        seq = [("observe_scene", {}), ("detect_blood", {"frame_id": frame})]
    elif name == "move_and_report":
        motion = "move_relative" if args.get("mode") == "relative" else "move_to_pose"
        seq = [
            (motion, {k: v for k, v in args.items() if k != "mode"}),
            ("check_motion_status", {}),
            ("check_collision", {}),
        ]
    elif name == "suction_for_duration":
        require(
            pump is False and steps[0]["start_s"] + args["duration_s"] <= 75.0000001,
            "unreserved pump or time",
        )
        seq = [
            ("set_suction", {"enabled": True}),
            ("wait", args),
            ("set_suction", {"enabled": False}),
        ]
    else:
        seq = [("retreat", args), ("get_suction_state", {}), ("check_collision", {})]
    plan = [{"name": n, "arguments": a} for n, a in seq]
    require(
        requests + len(plan) <= 240 and len(steps) <= len(plan), "unreserved expansion"
    )
    actual = [x["command"] for x in steps]
    require(
        combo["actual"] == actual and combo["plan"] == plan, "composite expansion drift"
    )
    for child, value in zip(steps, combo["feedback"]["results"], strict=True):
        tool = child["command"]["name"]
        reply = child["feedback"]
        require(value["name"] == tool, "composite child")
        brief = reply if tool == "check_motion_status" else short(tool, reply)
        for k, v in value.items():
            if k not in ("name", "source"):
                require(k in brief and v == brief[k], "fabricated composite feedback")
    normal = [x for x in steps if x["source"] != "emergency"]
    k = len(normal)
    require(
        k and actual[:k] == plan[:k] and plan[k:] == combo["skipped"],
        "partial expansion",
    )
    require(
        all(x["feedback"].get("ok") and not x["stop"] for x in normal[:-1]),
        "continued after failure",
    )
    if combo["emergency"]:
        require(
            name == "suction_for_duration" and bool(combo["stop"]),
            "timed pump emergency",
        )
    if len(steps) > k:
        require(
            combo["emergency"]
            and len(steps) == k + 1
            and steps[-1]["source"] == "emergency"
            and actual[-1] == plan[-1],
            "invalid disarm",
        )
    if combo["feedback"].get("ok"):
        require(
            k == len(plan)
            and not combo["emergency"]
            and all(x["feedback"].get("ok") for x in steps),
            "false complete",
        )
    else:
        require(combo["feedback"]["failed_substep"] == k, "wrong failure position")


def check(folder: Path, group: str, seed: int):
    folder = Path(folder)
    f = SWITCH[group]
    ref = record(seed)
    m = load(folder / "metrics.json")
    legacy = m["group"] == "R1" and group == "A"
    require(legacy or m["group"] == group, "group mismatch")
    require(
        m["seed"] == seed
        and ref["initial"] == load(folder / "initial.json")
        and ref["scene"] == load(folder / "scenario.yaml"),
        "reset mismatch",
    )
    score = load(folder / "score.json")
    require(all(m[k] == v for k, v in score.items()), "score changed after cleanup")
    cleanup = load(folder / "cleanup.json")
    require(
        not cleanup["after"]["pump"]
        and m["watchdog_calls"] == [x["name"] for x in cleanup["actions"]],
        "cleanup drift",
    )
    replay = load(folder / "replay.json")
    safety = load(folder / "safety.json")
    require(
        replay["verified"]
        and replay["same_guard"]
        and safety["clock_ok"]
        and replay["calls"] == m["tool_calls"]
        and replay["substeps"]
        == safety["states"]
        == safety["expected"] + sum(e["kind"] == "rollback" for e in safety["events"]),
        "unverified replay",
    )
    require(
        not m["flags"].get("live_contact") and not m["hidden_oracle_target"],
        "accepted contact or oracle",
    )
    atoms, decisions, post = streams(folder)
    trace = list(lines(folder / "trajectory.jsonl"))
    ev = list(lines(folder / "evaluation.jsonl"))
    require(len(trace) == len(post) == len(ev) == m["tool_calls"], "telemetry length")
    require(
        1 <= len(decisions) == m["model_rounds"] <= 256
        and atoms
        and decisions[-1]["stop"] == m["reason"],
        "round budget",
    )
    n = charged = pos = errors = invalid = 0
    time = 0.0
    pump = False
    frames = []
    history = []
    cycles = []
    progress = Progress() if f["progress"] else None
    state = State() if f["state"] else None

    def invoke(name, args, _):
        nonlocal n
        line = trace[n]
        require(
            line["step_id"] == n + 1
            and line["scenario_seed"] == seed
            and line["tool_call"] == {"name": name, "arguments": args},
            "step identity",
        )
        raw = {
            k: v
            for k, v in line["tool_response"].items()
            if k not in ("rgb_path", "depth_path", "mask_path")
        }
        require(public(raw) == raw, "privileged recorder return")
        return raw

    ex = ToolExecutor(invoke)
    for i, d in enumerate(decisions, 1):
        cmd = d["command"]
        combo = d.get("composite")
        first = pos
        while pos < len(atoms) and atoms[pos]["round"] == i:
            pos += 1
        chunk = atoms[first:pos]
        require(
            chunk
            and d["round"] == i
            and d["start_s"] == time
            and d["frame_before"] == ex.observation.frame,
            "decision boundary",
        )
        require(not d["stop"] or i == len(decisions), "continued after stop")
        require(
            all(x["stop"] is None for x in chunk[:-1])
            or bool(combo and combo["emergency"]),
            "continued after atomic safety stop",
        )
        require(decode(d["output"]) == cmd, "raw decision mismatch")
        check_prompt(d, seed, group, history, frames, state, progress)
        require(public(d["feedback"]) == d["feedback"], "private reply")
        if not legacy:
            require(
                d["group"] == group
                and d["seed"] == seed
                and d["decision_id"] == i
                and d["requests_before"] == charged,
                "decision identity",
            )
            require(
                bool(combo)
                == bool(f["composite"] and (cmd or {}).get("name") in NAMES),
                "switch isolation",
            )
        if combo:
            check_plan(cmd, combo, chunk, charged, pump)
            require(d["feedback"] == combo["feedback"], "composite feedback drift")
        else:
            require(
                len(chunk) == 1
                and chunk[0]["command"] == cmd
                and chunk[0]["feedback"] == d["feedback"],
                "atom drift",
            )
        costs = int(bool(cmd and not cmd.get("finish")))
        for j, x in enumerate(chunk, 1):
            start_charge = charged
            charged += costs
            if not legacy:
                src = x["source"]
                require(
                    src in (("composite", "emergency") if combo else ("model",)),
                    "feedback origin",
                )
                require(
                    x["decision_id"] == i
                    and x["substep_index"] == j
                    and x["step_id"] == x["step"],
                    "atom identity",
                )
                require(
                    x["charged"] == costs
                    and x["requests_before"] == start_charge
                    and x["requests_after"] == charged,
                    "incorrect billing",
                )
                require(
                    x["messages"] == d["messages"]
                    and x["latency_s"] == (d["latency_s"] if j == 1 else 0)
                    and x["output"]
                    == (
                        d["output"]
                        if j == 1
                        else {"input_tokens": 0, "generated_tokens": 0}
                    ),
                    "duplicate generation",
                )
            require(
                charged <= 240
                and x["frame_before"] == ex.observation.frame
                and x["start_s"] == time
                and time <= x["end_s"] <= 75.0000001,
                "clock or frame bounds",
            )
            if costs and (not combo or combo["legal"]):
                reply, _, sent = ex.execute(x["command"], i)
                require(
                    sent == x["executed"] and reply == x["feedback"],
                    "atom public reply mismatch",
                )
            else:
                require(not x["executed"], "sent non-tool")
            if x["executed"]:
                line = trace[n]
                t = post[n]
                e = ev[n]
                n += 1
                require(
                    x["step"] == n == e["step_id"]
                    and x["start_s"] == line["sim_time"]
                    and x["end_s"] == line["end_time"] == e["sim_time"] == t["sim_s"],
                    "sent time/step mismatch",
                )
                require(
                    e["suction_ml"] == t["sucked"]
                    and e["remaining_ml"] == t["remaining"]
                    and not e["oracle_decision"]
                    and not t["collision"]["collision"],
                    "telemetry drift",
                )
                require(
                    x["image"] == line["tool_response"].get("rgb_path"),
                    "frame mismatch",
                )
                tool = x["command"]["name"]
                enabled, _ = pump_reply(tool, x["feedback"])
                if isinstance(enabled, bool):
                    pump = enabled
                elif tool in (
                    "set_suction",
                    "set_suction_level",
                    "move_to_pose",
                    "move_relative",
                    "retreat",
                    "wait",
                ):
                    pump = None
                if not legacy:
                    meta = line["decision"]
                    require(
                        meta["source"] == x["source"]
                        and meta["decision_id"] == i
                        and meta["substep_index"] == j,
                        "recorder key",
                    )
            else:
                require(
                    x["step"] is None and x["end_s"] == time and not x["image"],
                    "unsent state change",
                )
            if x["image"]:
                require(
                    x["image"] == f"rgb/{len(frames) + 1:06d}.png"
                    and (folder / x["image"]).is_file(),
                    "bad image reference",
                )
                frames.append(x["image"])
            time = x["end_s"]
            require(ex.observation.frame == x["frame_after"], "observed frame expiry")
            if progress or state:
                pub = {
                    k: x[k]
                    for k in (
                        "decision_id",
                        "substep_index",
                        "step_id",
                        "command",
                        "feedback",
                        "executed",
                        "frame_before",
                        "frame_after",
                        "start_s",
                        "end_s",
                    )
                }
                if state:
                    state.update_state(pub)
                if progress:
                    progress.update_progress(
                        pub,
                        {
                            "remaining_rounds": 256 - i,
                            "remaining_requests": 240 - charged,
                            "remaining_sim_s": round(max(75.0 - time, 0), 7),
                        },
                    )
        require(
            d["frame_after"] == ex.observation.frame
            and time == d["end_s"]
            and d["stop"] == chunk[-1]["stop"],
            "decision mismatch",
        )
        if not legacy:
            ids = [x["step"] for x in chunk if x["executed"]]
            require(
                d["step_ids"] == ids
                and d["executed"] == bool(ids)
                and d["requests_after"] == charged,
                "decision execution/charge drift",
            )
        ok = bool(
            (d["feedback"].get("finished") and not costs)
            or (all(x["executed"] for x in chunk) and (not combo or combo["legal"]))
        )
        require(legacy or ok == d["valid"], "validity drift")
        errors += int(not ok)
        invalid = 0 if ok else invalid + 1
        cycles.append(signature([cmd, d["feedback"], d["start_s"], time]))
        period = next(
            (
                k
                for k in range(1, 9)
                if len(cycles) >= 4 * k and cycles[-k:] * 4 == cycles[-4 * k :]
            ),
            0,
        )
        require(d["repeated_period"] == period, "period mismatch")
        if d["stop"] not in (
            "model_completed",
            "model_unable",
            "time_limit",
            "safety_stop",
        ):
            expected = (
                "invalid_decisions"
                if invalid >= 3
                else "repeated_without_change"
                if period
                else "request_limit"
                if charged >= 240
                else "round_limit"
                if i >= 256
                else None
            )
            require(expected == d["stop"], "missing stop or premature cutoff")
        history.append(_pair(d, f["composite"]))
    require(
        charged == m["requests"]
        and n == len(trace)
        and pos == len(atoms)
        and errors == m["invalid"],
        "budget reconciliation",
    )
    for k, k2 in (
        ("input_tokens", "input_tokens"),
        ("output_tokens", "generated_tokens"),
    ):
        require(sum(d["output"][k2] for d in decisions) == m[k], "token count")
    require(
        abs(sum(d["latency_s"] for d in decisions) - m["inference_s"]) < 1e-7,
        "decision latency",
    )
    stats = derive(atoms, decisions, post, ref["initial"], m)
    r = m["before_cleanup"]
    ok = not r["collision"]["unsafe"]
    ratio = stats["clearance"]
    balance = (
        ref["initial"]["initial_ml"] - r["sucked"] - r["remaining"] - m["overflow_ml"]
    )
    require(
        abs(balance - m["balance_error_ml"]) < 1e-10
        and abs(r["sucked"] - m["removed_ml"]) < 1e-10,
        "volume mismatch",
    )
    require(
        m["conditions"]
        == {
            "removed": ratio >= 0.9,
            "balance": abs(balance) < 1e-8,
            "pump_off": stats["off"],
            "height": stats["home"],
            "safe": ok,
            "no_contact": stats["collision"] == 0,
            "no_stop": not (stats["safety_stop"] or m["reason"] == "safety_stop"),
            "returned_home": stats["off"] and stats["home"] and ok,
        },
        "physical subconditions",
    )
    require(
        m["reason"]
        == (
            "model_" + m["model_finish"]["status"] if m["model_finish"] else m["reason"]
        )
        and m["model_finish"]
        == (
            decisions[-1]["command"]
            if decisions[-1]["feedback"].get("finished")
            else None
        ),
        "termination report",
    )
    return {
        "ok": True,
        "group": group,
        "seed": seed,
        "rounds": len(decisions),
        "requests": charged,
        "executed": n,
        "frames": len(frames),
        "max_input": max(d["output"]["input_tokens"] for d in decisions),
        "strict": stats["strict"],
        "active_off": stats["active_off"],
        "review": stats["review"],
        "retreat": stats["retreat"],
        "same_guard": True,
        "verified": True,
    }
