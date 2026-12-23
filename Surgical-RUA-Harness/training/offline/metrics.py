"""Compare one decision with its expert. No tool execution, IK or simulator access."""

import json
import math
import re
from collections import Counter, defaultdict

import numpy as np

from rua_agent.backends.base import Reply, parse
from rua_agent.tool_schema import validate

from .protocol import MOVES, SEED, ensure, expert, target


def difference(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def quat_deg(a, b):
    dot = sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))
    return 2 * math.degrees(math.acos(min(1, abs(dot))))


def tcp(r):
    """Use only public, pre-action measurements. Prefer the explicit full-precision TCP."""
    measured = None
    for m in r["messages"][:-1]:
        if m["role"] == "tool" and isinstance(m["content"], str):
            value = json.loads(m["content"])
            t = value.get("tcp") or value
            if "position_m" in t and "quaternion_wxyz" in t:
                ensure(t["frame"] == "world", "non-world TCP")
                measured = t
    ensure(measured is not None, "missing motion reference")
    p = measured["position_m"]
    if r["kind"] == "spatial":
        txt = r["messages"][-2]["content"]
        full = json.loads(re.search(r"实测 TCP 世界系位置 (\[[^\]]+\])", txt)[1])
        ensure(math.dist(p, full) < 1e-6, "mismatched TCP")
        p = full
    return p, measured["quaternion_wxyz"]


def endpoint(cmd, pos):
    a = cmd["arguments"]
    if cmd["name"] == "move_to_pose":
        return a["position_m"]
    return [x + y for x, y in zip(pos, a["delta_m"], strict=True)]


def movement(r, pred):
    ref = expert(r)
    name = target(r)
    p, q = tcp(r)
    goal = endpoint(ref, p)
    a = ref["arguments"]
    explicit = "quaternion_wxyz" in a
    gq = a.get("quaternion_wxyz", q)
    result = dict(
        distance_mm=1000 * math.dist(goal, p),
        explicit=explicit,
        other_representation=False,
        error_mm=None,
        rotation_deg=None,
        components_mm=None,
        vector_swap=False,
        pose_pass=False,
        position_pass=False,
        same_position_pass=False,
    )
    if not pred or pred.get("name") not in MOVES:
        return result
    pa = pred["arguments"]
    out = endpoint(pred, p)
    err = [1000 * x for x in difference(out, goal)]
    angle = quat_deg(gq, pa.get("quaternion_wxyz", q))
    e = math.hypot(*err)
    other = pred["name"] != name
    # Signature only. Distinguish emitting the opposite vector from choosing a different tool.
    if pred["name"] == "move_relative":
        alt = math.dist(pa["delta_m"], goal)
    else:
        alt = math.dist(pa["position_m"], difference(goal, p))
    result.update(
        error_mm=e,
        rotation_deg=angle,
        components_mm=err,
        other_representation=other,
        vector_swap=alt <= 0.001 and e > 1,
        position_pass=e <= 1,
        same_position_pass=not other and e <= 1,
        pose_pass=e <= 1 and angle <= 1,
    )
    return result


def raw_parse(text):
    text = text.strip()
    if text.startswith("<tool_call>") and text.endswith("</tool_call>"):
        text = text.removeprefix("<tool_call>").removesuffix("</tool_call>").strip()
    try:
        obj = parse(Reply({"content": text}, {}, "local"))
        if obj.get("finish"):
            return "finish", None
        return obj["name"], validate(obj["name"], obj["arguments"])
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return None, "invalid_format"


def decision(r, o):
    from training.sft.v0_model import compare_action

    ref = expert(r)
    name = target(r)
    out = compare_action(r, o["text"])
    ensure(out["gold"] == ref and all(o[k] == val for k, val in out.items()), "grading consistency")
    pred = out["parsed"]
    actual = pred.get("name", "finish") if pred else "invalid"
    raw, bad = raw_parse(o["text"])
    correct = out["tool_correct"]
    close = out["arguments_close"]
    err = bad or ("wrong_tool" if not correct else "wrong_arguments" if not close else "ok")
    motion = movement(r, pred) if name in MOVES else None
    if correct and not close and motion:
        a, b = ref["arguments"], pred["arguments"]
        if motion["error_mm"] > 1:
            err = "position"
        elif ("quaternion_wxyz" in a) != ("quaternion_wxyz" in b):
            err = "orientation_key"
        elif (
            "quaternion_wxyz" in a
            and min(
                math.dist(a["quaternion_wxyz"], b["quaternion_wxyz"]),
                math.dist(a["quaternion_wxyz"], [-v for v in b["quaternion_wxyz"]]),
            )
            > 0.01
        ):
            err = "orientation"
        else:
            err = "other_arguments"
    return dict(
        id=r["id"],
        seed=r["seed"],
        step=r["step"],
        kind=r["kind"],
        origin=r["origin"],
        images=r["layout"]["images"],
        gold=name,
        pred=actual,
        valid=out["valid"],
        raw_name=raw == name,
        tool=correct,
        exact=out["arguments_exact"],
        close=close,
        err=err,
        motion=motion,
        gen_tokens=o["generated_tokens"],
        limit=o["generated_tokens"] == 220,
        premature=actual == "finish" and pred["status"] == "completed" and name != "finish",
    )


def dist(values):
    if not values:
        return dict(n=0, mean=None, median=None, p90=None, p95=None, max=None, rmse=None)
    x = np.asarray(values, dtype=float)
    return dict(
        n=len(x),
        mean=float(x.mean()),
        median=float(np.median(x)),
        p90=float(np.quantile(x, 0.9)),
        p95=float(np.quantile(x, 0.95)),
        max=float(x.max()),
        rmse=float(np.sqrt(np.mean(x * x))),
    )


def rates(group):
    return dict(
        n=len(group),
        **{
            k: sum(x[k] for x in group)
            for k in ["valid", "raw_name", "tool", "exact", "close", "limit", "premature"]
        },
    )


def spatial(group):
    group = [x for x in group if x["motion"]]
    m = [x["motion"] for x in group if x["motion"]["error_mm"] is not None]
    same = [x for x in m if not x["other_representation"]]
    return dict(
        **rates(group),
        emitted=len(m),
        other=len(m) - len(same),
        swap=sum(x["vector_swap"] for x in m),
        **{f"within_{t}mm": sum(x["error_mm"] <= t for x in m) for t in (1, 2, 5, 10)},
        pose_pass=sum(x["pose_pass"] for x in m),
        same_pass=sum(x["same_position_pass"] for x in same),
        same_error=dist([x["error_mm"] for x in same]),
        error=dist([x["error_mm"] for x in m]),
        angle=dist([x["rotation_deg"] for x in m]),
        explicit_angle=dist([x["rotation_deg"] for x in m if x["explicit"]]),
        axis_mae=[dist([abs(x["components_mm"][i]) for x in m])["mean"] for i in range(3)],
        axis_bias=[dist([x["components_mm"][i] for x in m])["mean"] for i in range(3)],
    )


def summarize(group):
    by_tool = defaultdict(list)
    matrix = defaultdict(Counter)
    counts = Counter(x["pred"] for x in group)
    for x in group:
        by_tool[x["gold"]].append(x)
        matrix[x["gold"]][x["pred"]] += 1
    tools = {}
    for tool, g in by_tool.items():
        stats = rates(g)
        n = counts[tool]
        tp = stats["tool"]
        tools[tool] = dict(
            **stats,
            predictions=n,
            precision=tp / n if n else None,
            recall=tp / len(g),
            f1=2 * tp / (len(g) + n),
        )
    return dict(
        **rates(group),
        macro_f1=sum(s["f1"] for s in tools.values()) / len(tools),
        tools=tools,
        confusion=matrix,
        errors=Counter(x["err"] for x in group),
        **{
            field: {
                key: rates([x for x in group if x[field] == key])
                for key in sorted({x[field] for x in group})
            }
            for field in ("kind", "origin", "images", "seed")
        },
        motion=motion_groups(group),
    )


def motion_groups(group):
    m = [x for x in group if x["motion"]]
    sets = {"all": m}
    for k in ("normal", "spatial", "recovery"):
        sets[k] = [x for x in m if x["kind"] == k]
    for name in MOVES:
        sets[name] = [x for x in m if x["gold"] == name]
        for k in ("normal", "spatial", "recovery"):
            g = [x for x in sets[name] if x["kind"] == k]
            if g:
                sets[k + "_" + name] = g
    for flag in (True, False):
        sets["explicit" if flag else "hold"] = [x for x in m if x["motion"]["explicit"] == flag]
    return {k: spatial(v) for k, v in sets.items() if v}


def paired(a, b, field, iterations=10000):
    """Paired difference b-a. Bootstrap entire validation scenes, never individual turns."""
    ensure([x["id"] for x in a] == [x["id"] for x in b], "pair order")
    table = defaultdict(lambda: [0, 0, 0])
    for left, right in zip(a, b, strict=True):

        def hit(r):
            return r[field] if field in r else r["motion"][field]

        row = table[left["seed"]]
        delta = int(hit(right)) - int(hit(left))
        row[0] += 1
        row[1] += int(delta > 0)
        row[2] += int(delta < 0)
    arr = np.array(list(table.values()))
    n, win, loss = arr.sum(axis=0).tolist()
    rng = np.random.default_rng(SEED)
    draws = arr[rng.integers(len(arr), size=(iterations, len(arr)))].sum(axis=1)
    delta = (draws[:, 1] - draws[:, 2]) / draws[:, 0]
    return dict(
        n=n,
        scenes=len(table),
        better=win,
        worse=loss,
        delta=(win - loss) / n,
        ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
    )
