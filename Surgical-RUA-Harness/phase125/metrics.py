"""Rebuild decision and motion diagnostics from executed calls, before watchdog cleanup."""

import json
from collections import Counter
from unittest.mock import patch

from closed_loop import review
from rua_agent.tool_executor import PROTECTION

from .common import LIMITS, ROOT, RULES, ensure, load, raw, rows
from .geometry import MOVES, Memory, distance, endpoint, rejected, same


def calls(messages):
    for i, m in enumerate(messages[:-1]):
        if m.get("tool_calls") and messages[i + 1]["role"] == "tool":
            v = messages[i + 1]["content"]
            value = json.loads(v if type(v) == str else v[0]["text"])
            yield m["tool_calls"][0]["function"], value


def rejection_visible(messages, prior):
    matched = []
    for c, v in calls(messages):
        if c == prior["cmd"] and not v.get("ok", True):
            matched.append(v)
    return dict(
        pair=bool(matched),
        cause=any(v.get("error") == prior["cause"] for v in matched),
        tcp=any(
            v.get("tcp") is not None and v["tcp"] == prior["feedback"].get("tcp")
            for v in matched
        ),
        current_query=any(c["name"] == "check_collision" for c, v in calls(messages)),
        scope="当前" in str(messages[0]) and "碰撞检查" in str(messages[0]),
        record=any(
            "拒绝记录" in str(m.get("content")) for m in messages if m["role"] == "user"
        ),
    )


def timeline(folder):
    decisions = raw(folder)
    steps = iter(
        zip(rows(folder / "trajectory.jsonl"), rows(folder / "post.jsonl"), strict=True)
    )
    initial = load(folder / "initial.json")
    mem = Memory()
    results = []
    prev = {
        "sucked": 0.0,
        "path": 0.0,
        "pump": False,
        "sim_s": 0.0,
        "tcp": initial["state"]["tcp"]["position_m"],
        "quaternion_wxyz": initial["state"]["tcp"]["quaternion_wxyz"],
    }
    seen = None
    for d in decisions:
        cmd = d["command"] or {}
        n = cmd.get("name", cmd.get("status", "invalid"))
        actual = None
        before = dict(
            frame="world",
            position_m=prev["tcp"],
            quaternion_wxyz=prev["quaternion_wxyz"],
        )
        if d["executed"]:
            line, now = next(steps)
            actual = line["tool_response"]
            ensure(
                line["step_id"] == d["step"]
                and line["tool_call"] == cmd
                and abs(now["sim_s"] - d["end_s"]) < 1e-8,
                "log mismatch",
            )
            before = line["observation"]["robot_state"]["tcp"]
        else:
            now = prev
        r = d["feedback"]
        pos = d["round"]
        if d["image"]:
            seen = d["image"]
        prior = mem.active
        delta = now["sucked"] - prev["sucked"]
        movement = distance(now["tcp"], prev["tcp"]) > 1000 * RULES["progress_m"]
        action_ok = d["executed"] and r.get("ok", True)
        entry = dict(
            round=pos,
            step=d["step"],
            tool=n,
            cmd=cmd,
            feedback=r,
            executed=d["executed"],
            ok=action_ok,
            frame_before=d["frame_before"],
            frame_after=d["frame_after"],
            latest_rgb=seen,
            new_image=d["image"],
            tcp=before,
            actual=now["tcp"],
            pump_before=prev["pump"],
            pump=now["pump"],
            gain_ml=delta,
            sim_s=now["sim_s"],
            removed_ml=now["sucked"],
            ratio=now["sucked"] / initial["initial_ml"],
            end=d["stop"],
            moved=bool(action_ok and n in MOVES and movement),
            protected=bool(
                actual
                and n != "check_motion_status"
                and (
                    actual.get("code") in PROTECTION
                    or actual.get("failure_stage") == "execution"
                )
            ),
            onboard=bool(now["tcp"][2] >= initial["home_z"] - LIMITS["home_tol_m"]),
            eligible=d["executed"] and n in MOVES,
            progress=bool(
                delta > RULES["gain_ml"]
                or movement
                or d["image"]
                or now["pump"] != prev["pump"]
            ),
        )
        if entry["eligible"]:
            end = endpoint(cmd, before)
            entry.update(
                goal=end, dz_mm=1000 * (end["position_m"][2] - before["position_m"][2])
            )
            if actual.get("target"):
                ensure(
                    distance(end["position_m"], actual["target"]["position_m"]) < 1e-6,
                    "unexplained transform",
                )
            locs = []
            for c, v in calls(d["messages"]):
                if c["name"] != "localize_blood" or not v.get("ok", True):
                    continue
                for s in v.get("samples") or [v]:
                    if s.get("position_world") is not None:
                        locs.append(
                            dict(
                                target_id=v["target_id"],
                                frame=v.get("frame_id"),
                                point=s["position_world"],
                                nearby_top=s.get("nearby_top_m"),
                                normal=s.get("surface_normal_world"),
                                xy_mm=distance(
                                    end["position_m"][:2], s["position_world"][:2]
                                ),
                                pre_height_mm=(
                                    before["position_m"][2] - s["position_world"][2]
                                )
                                * 1000,
                                requested_height_mm=(
                                    end["position_m"][2] - s["position_world"][2]
                                )
                                * 1000,
                            )
                        )
            entry["target_proxy"] = min(locs, key=lambda x: x["xy_mm"], default=None)
            if prior:
                entry.update(
                    prior_rejection=prior["round"],
                    same_request=same(end, prior["goal"]),
                    visible=rejection_visible(d["messages"], prior),
                )
        entry["memory"] = mem.update(cmd, r, pos, before)
        if d["executed"] and rejected(cmd, r):
            mem.active["feedback"] = r
            entry.update(
                reject=True,
                exact=mem.active["exact_count"] > 1,
                repeat=mem.active["geom_count"] > 1,
                sequence=mem.chain,
                geom_epoch=mem.epoch,
            )
        results.append(entry)
        prev = now
    ensure(next(steps, None) is None, "excess tools")
    return results


def observe(folder):
    # Only change the relative reporting root of the former pure reader.
    with patch.object(review, "OUT", ROOT):
        prior = review.measure(folder)
    m = prior["metrics"]
    steps = timeline(folder)
    events = [s for s in steps if s["protected"]]
    rejects = [s for s in steps if s.get("reject")]
    first = events[0]["round"] if events else None
    threshold = next(
        (s["round"] for s in steps if s["ratio"] >= LIMITS["threshold"]), None
    )
    after = [s for s in steps if threshold is not None and s["round"] > threshold]
    gains = [s["round"] for s in steps if s["gain_ml"] > RULES["gain_ml"]]
    final = steps[-1]
    safe = (
        final["onboard"]
        and not final["pump"]
        and not m["before_cleanup"]["collision"]["unsafe"]
    )
    delta = m["initial_ml"] - final["removed_ml"] - m["remaining_ml"] - m["overflow_ml"]
    legacy = bool(
        threshold
        and abs(delta) < LIMITS["balance_lt_ml"]
        and safe
        and not m["safety_stopped"]
        and not m["contacts"]
        and not m["flags"].get("execution")
    )
    ensure(
        legacy == m["success"]
        and abs(final["ratio"] - m["clearance_ratio"]) < 1e-10
        and m["protected"] == bool(events)
        and bool(m["model_finish"]) == bool(final["feedback"].get("finished")),
        "independent score mismatch",
    )
    unable = bool(
        final["feedback"].get("finished") and final["cmd"].get("status") == "unable"
    )
    strict = bool(m["closed_cycle"] and m["explicit_complete"] and legacy)
    ret = [s for s in steps if s["tool"] == "retreat"]
    trip = [s["round"] for s in ret if s["ok"]]
    desc = [s for s in steps if s.get("dz_mm", 0) < -1 and s["moved"]]
    tail = [s for s in steps if first and s["round"] > first]
    repeat = [s for s in rejects if s["repeat"]]
    result = dict(
        model=m["group"],
        seed=m["seed"],
        path=str(folder.relative_to(ROOT)),
        reached=threshold is not None,
        threshold_round=threshold,
        legacy=legacy,
        success=legacy and not unable,
        strict=strict,
        unable=unable,
        wrong=m["wrong_claim"],
        claim=m["explicit_complete"],
        forced=bool(m["watchdog_calls"]),
        end=m["reason"],
        clearance=m["clearance_ratio"],
        zero=m["exact_zero"],
        review=m["reviewed"],
        off=not final["pump"],
        retreat_attempts=len(ret),
        retreat_ok=len(trip),
        home=final["onboard"],
        last_retreat=trip[-1] if trip else None,
        reentered=bool(trip and any(s["round"] > trip[-1] for s in desc)),
        calls=m["tool_calls"],
        rounds=m["model_rounds"],
        sim_s=m["sim_seconds"],
        wall_s=m["total_wall_s"],
        tcp_m=m["tcp_path_m"],
        tokens=m["input_tokens"],
        generated=m["output_tokens"],
        inference_s=m["inference_s"],
        peak_gib=m["gpu_allocated_gib"],
        first=first,
        protected=first is not None,
        rejects=len(rejects),
        absolute=sum(s["tool"] == "move_to_pose" for s in rejects),
        relative=sum(s["tool"] == "move_relative" for s in rejects),
        exact=sum(s["exact"] for s in rejects),
        repeats=len(repeat),
        longest=max([s["sequence"] for s in rejects], default=0),
        restored_move=any(s["moved"] for s in tail),
        restored_gain=any(s["gain_ml"] > RULES["gain_ml"] for s in tail),
        post_retreat=any(s["tool"] == "retreat" and s["ok"] for s in tail),
        last_gain=gains[-1] if gains else None,
        last_progress=next((s["round"] for s in steps[::-1] if s["progress"]), None),
        post_down_requests=sum(s.get("dz_mm", 0) < -1 for s in after),
        post_down=sum(s.get("dz_mm", 0) < -1 and s["moved"] for s in after),
        post_rejected=sum(bool(s.get("reject")) for s in after),
        post_gains=sum(s["gain_ml"] > RULES["gain_ml"] for s in after),
        post_ml=sum(s["gain_ml"] for s in after),
        safety_stop=m["controller_stop"],
        collision=m["contacts"],
        stalled=m["reason"] == "repeated_without_change",
        stale=m["stales"],
        watchdog=m["watchdog_calls"],
        last_live_pixels=m["last_view"].get("predicted_pixels"),
        protected_success=bool(first and legacy and not unable),
    )
    return result, steps


def totals(records):
    bools = [
        "reached",
        "legacy",
        "strict",
        "success",
        "unable",
        "wrong",
        "claim",
        "forced",
        "protected",
        "protected_success",
        "zero",
        "review",
        "off",
        "home",
        "reentered",
        "stalled",
        "safety_stop",
        "collision",
        "restored_move",
        "restored_gain",
        "post_retreat",
    ]
    counts = {k: sum(bool(x[k]) for x in records) for k in bools}
    counts.update(
        {
            k: sum(x[k] for x in records)
            for k in [
                "repeats",
                "exact",
                "rejects",
                "absolute",
                "relative",
                "post_down",
                "post_down_requests",
                "post_rejected",
                "post_gains",
                "post_ml",
                "retreat_attempts",
                "retreat_ok",
                "calls",
                "rounds",
                "tokens",
                "generated",
                "wall_s",
                "inference_s",
            ]
        }
    )
    counts.update(
        n=len(records),
        unprotected_success=sum(not x["protected"] and x["success"] for x in records),
        threshold_no_home=sum(x["reached"] and not x["home"] for x in records),
        low_stalled=sum(not x["reached"] and x["stalled"] for x in records),
        low_wrong=sum(not x["reached"] and x["wrong"] for x in records),
        reasons=Counter(x["end"] for x in records),
    )
    return counts
