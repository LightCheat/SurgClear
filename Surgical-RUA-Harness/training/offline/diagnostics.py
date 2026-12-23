"""Decision taxonomy, legal-tool PRF, recovery, reinspection and termination."""

import json
from collections import Counter

from rua_agent.backends.base import strict_json
from rua_agent.tool_schema import schemas

from .geometry import trace
from .metrics import dist
from .protocol import expert, target

SCHEMAS = {f["function"]["name"]: f["function"]["parameters"] for f in schemas()}
TOOLS = [*SCHEMAS, "finish"]
STATES = ["continue", "completed", "unable"]
CODES = [
    "IK_FAILED",
    "UNREACHABLE_TARGET",
    "INSUFFICIENT_CLEARANCE",
    "COLLISION_RISK",
    "MOTION_REJECTED",
    "TARGET_LOST",
    "STALE_OBSERVATION",
    "NO_SUCTION_PROGRESS",
]


def ratio(a, b):
    return a / b if b else None


def typematch(v, spec):
    t = spec["type"]
    if t == "array":
        return type(v) is list and all(typematch(w, spec["items"]) for w in v)
    return (
        type(v)
        in {"integer": (int,), "number": (int, float), "boolean": (bool,), "string": (str,)}[t]
    )


def classify(r, o):
    s = o["text"].strip()
    if s.startswith("<tool_call>") and s.endswith("</tool_call>"):
        s = s[len("<tool_call>") : -len("</tool_call>")].strip()
    try:
        obj = strict_json(s)
    except (ValueError, TypeError):
        obj = None
    if not isinstance(obj, dict):
        obj = {}
    name = obj.get("name") if isinstance(obj.get("name"), str) else None
    args = obj.get("arguments")
    finish = obj.get("finish") is True
    parsed = o["parsed"]
    gold = expert(r)
    ref = target(r)
    actual = "invalid"
    if parsed:
        actual = parsed.get("status", "continue")
    name = "finish" if finish else name
    shape = (
        finish
        and set(obj) == {"finish", "reason", "status"}
        and isinstance(obj["reason"], str)
        and obj["status"] in STATES[1:]
    ) or (set(obj) == {"name", "arguments"} and isinstance(name, str) and isinstance(args, dict))
    call_spec = SCHEMAS.get(name)
    required_missing = type_error = False
    if call_spec:
        props = call_spec["properties"]
        required_missing = "arguments" not in obj or (
            isinstance(args, dict) and not set(call_spec["required"]) <= args.keys()
        )
        type_error = ("arguments" in obj and not isinstance(args, dict)) or (
            isinstance(args, dict)
            and any(not typematch(v, props[k]) for k, v in args.items() if k in props)
        )
    same = name == ref
    refargs = gold.get("arguments", {})
    absent = bool(same and refargs and (not isinstance(args, dict) or refargs.keys() - args.keys()))
    return dict(
        syntax=bool(shape),
        declared=name if name in TOOLS else "invalid",
        declared_hit=same,
        has_params=bool(refargs),
        missing=required_missing,
        type_error=type_error,
        ref_missing=absent,
        ref_status=gold.get("status", "continue"),
        action_status=actual,
        serialized=o["text"],
    )


def matrix(items, field, pred, categories):
    return {
        a: {
            b: sum(1 for x in items if x[field] == a and x[pred] == b)
            for b in [*categories, "invalid"]
        }
        for a in categories
    }


def prf(mat):
    stats = {}
    for name, row in mat.items():
        n = sum(row.values())
        predicted = sum(x[name] for x in mat.values())
        tp = row[name]
        stats[name] = dict(
            n=n,
            predicted=predicted,
            hits=tp,
            precision=ratio(tp, predicted),
            recall=ratio(tp, n),
            f1=ratio(2 * tp, n + predicted) if n else None,
        )
    return stats


def rates(g):
    keys = (
        "syntax",
        "valid",
        "declared_hit",
        "tool",
        "exact",
        "close",
        "missing",
        "type_error",
        "ref_missing",
    )
    return dict(
        n=len(g),
        **{key: sum(x[key] for x in g) for key in keys},
        **{key + "_rate": ratio(sum(x[key] for x in g), len(g)) for key in keys},
    )


def terminal(g):
    mat = matrix(g, "ref_status", "action_status", STATES)
    declared = sum(x["action_status"] == "completed" for x in g)
    false = declared - mat["completed"]["completed"]
    continuing = sum(mat["continue"].values())
    expected = len(g) - continuing
    premature = mat["continue"]["completed"] + mat["continue"]["unable"]
    missed = sum(mat[k]["continue"] for k in STATES[1:])
    return dict(
        matrix=mat,
        n=len(g),
        accuracy=ratio(sum(mat[k][k] for k in STATES), len(g)),
        declared=declared,
        false=false,
        false_rate=ratio(false, declared),
        early=premature,
        early_rate=ratio(premature, continuing),
        not_ended=missed,
        not_ended_rate=ratio(missed, expected),
        continued=continuing,
        expected_stop=expected,
        invalid=sum(x["action_status"] == "invalid" for x in g),
    )


def feedback_categories(r):
    history = r["messages"][:-1]
    matches = []
    for i, m in enumerate(history):
        if m["role"] != "tool" or not isinstance(m["content"], str):
            continue
        data = json.loads(m["content"])
        flags = [data[k] for k in ("error", "warning") if data.get(k) in CODES]
        if m["name"] in ("move_to_pose", "move_relative", "retreat") and data.get("ok") is False:
            flags.append("MOTION_REJECTED")
        matches.extend([(v, i == len(history) - 1) for v in flags])
    return list(dict.fromkeys(v for v, _ in matches)), [v for v, now in matches if now]


def after_intake(r):
    if r["branch"]:
        return None
    if r["origin"] == "verified_finish":
        return "finish"
    if r["origin"] != "visual":
        return None
    t = trace(r["episode"])
    i = r["step"] - 1
    if not any(x["decision"]["reason_code"] == "stop_intake" for x in t[:i]):
        return None
    return {
        "fresh_view": "observe_scene",
        "measure_residual": "detect_blood",
        "measure_region": "localize_blood",
        "rank_from_tcp": "rank_again",
        "traverse_above_rim": "continue_cleaning",
        "start_intake": "pump_again",
    }.get(t[i]["decision"]["reason_code"])


def extended(g, records):
    named = matrix(g, "gold", "declared", TOOLS)
    legal = matrix(g, "gold", "pred", TOOLS)
    correct = [x for x in g if x["declared_hit"]]
    params = [x for x in g if x["has_params"]]
    cohorts = {
        "all": g,
        "with_parameters": params,
        "right_name": correct,
        "legal_right_name": [x for x in g if x["tool"]],
        "with_parameters_right_name": [x for x in params if x["declared_hit"]],
        "no_parameters": [x for x in g if not x["has_params"] and x["gold"] != "finish"],
        "without_explicit_conversion": [x for x in g if x["kind"] != "spatial"],
        "non_motion": [x for x in g if not x["motion"]],
    }
    recovery = {}
    for k in CODES:
        group = [x for x in g if k in x["signals"]]
        direct = [x for x in group if k in x["immediate"]]
        recovery[k] = dict(
            **rates(group),
            direct=rates(direct),
            scenes=len({x["seed"] for x in group}),
            moves=rates([x for x in group if x["motion"]]),
        )
    review = {
        k: rates([x for x in g if x["review_stage"] == k])
        for k in (
            "observe_scene",
            "detect_blood",
            "localize_blood",
            "rank_again",
            "continue_cleaning",
            "pump_again",
            "finish",
        )
    }
    perf = dict(
        input_tokens=dist([r["output"]["input_tokens"] for r in records]),
        output_tokens=dist([r["output"]["generated_tokens"] for r in records]),
        latency=dist([r["seconds"] for r in records]),
        peak_gib=max(r["peak_gib"] for r in records),
        reserved_gib=max(r["reserved_gib"] for r in records),
        total_s=sum(r["seconds"] for r in records),
    )
    return dict(
        named=named,
        legal=legal,
        prf=prf(named),
        legal_prf=prf(legal),
        cohorts={k: rates(v) for k, v in cohorts.items()},
        recovery=recovery,
        review=review,
        terminal=terminal(g),
        efficiency=perf,
        illegal_rate=1 - rates(g)["valid_rate"],
        errors=Counter(x["err"] for x in g),
    )
