"""Post-generation geometry from logged visual localizations, never passed to a model."""

import math
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from experts.pose_generator import waypoints

from .metrics import dist, endpoint, tcp
from .protocol import DATA, MOVES, digest, ensure, expert, load, rows, target

EX = DATA.parents[1] / "expert_dataset/expert_v2"
CASES = (
    "c700b3d9a1e764068cd4c2d906459b48d1b259f0dd1fdd05c5536869134367c9",
    "c5753f7499835c3562236a101c21e115e66a0c17c78c9e28fca011d370386ffb",
)
PHASES = ("traverse_above_rim", "preapproach", "align_intake", "restore_observation_pose")


@lru_cache(None)
def trace(episode):
    entries = {x["episode"]: x for x in load(DATA / "split_manifest.json")["episodes"]}
    entry = entries[episode]
    path = EX / "accepted" / episode / "trajectory.jsonl"
    ensure(
        entry["split"] == "validation" and entry["trajectory"] == digest(path),
        "wrong visual source",
    )
    return list(rows(path))


def source(r):
    t = trace(r["episode"])
    i = r["step"] - 1
    if r["branch"]:
        record = load(EX / "branches" / r["episode"] / r["branch"] / "verified.json")
        ensure(record["source"] == r["episode"] and record["verified"], "branch source")
        # Rejected preflight attempts did not advance the simulator. The fork is
        # immediately before the expert's corrected motion.
        i = record["prefix"]
        ensure(record["transcript"][r["step"] - 1 - i]["cmd"] == expert(r), "branch target")
    return t, i


def point_plan(p, limits, home, retry):
    path = waypoints(p, limits, retry)
    top = path["approach"]
    end = np.array(path["suction"])
    axis = top - end
    return dict(
        traverse_above_rim=[*top[:2], home[2]],
        preapproach=top,
        align_intake=(end + 0.0015 * axis / np.linalg.norm(axis)).tolist(),
        restore_observation_pose=home,
    )


def describe(r):
    ensure(target(r) in MOVES, "motion only")
    t, i = source(r)
    move = t[i]
    d = move["decision"]
    frame = d["source_frame_id"]
    phase = d["reason_code"]
    candidates = [
        a["tool_response"]
        for a in t[:i]
        if a["tool_call"]["name"] == "localize_blood"
        and a["frame_id"] == frame
        and a["tool_response"].get("samples")
    ]
    loc = next(a for a in candidates if a["target_id"] == d["target_id"])
    pt = loc["samples"][d["sample_index"]]
    n = pt["surface_normal_world"]
    if n is not None:
        ensure(np.linalg.norm(n) > 1e-6, "normal")
        n = (np.asarray(n) / np.linalg.norm(n)).tolist()
    pose = move["observation"]["robot_state"]["tcp"]
    p, q = tcp(r)
    ensure(math.dist(pose["position_m"], p) < 1e-6, "stale TCP")
    ensure(
        min(
            math.dist(q, pose["quaternion_wxyz"]),
            math.dist(q, -np.asarray(pose["quaternion_wxyz"])),
        )
        < 1e-6,
        "stale orientation",
    )
    goal = endpoint(expert(r), p)
    ensure(math.dist(move["tool_response"]["target"]["position_m"], goal) < 1e-6, "expert endpoint")
    init = t[0]["tool_response"]

    def plan(sample):
        return point_plan(sample, init["limits"], init["tcp"]["position_m"], d["retry"])

    route = plan(pt)
    ensure(math.dist(route[phase], goal) < 1e-6, "phase mismatch")
    alternatives = []
    if phase != "restore_observation_pose":
        for c in candidates:
            if c["target_id"] == d["target_id"]:
                continue
            for a in c["samples"]:
                alternatives.append([c["target_id"], plan(a)[phase]])
    return dict(
        phase=phase,
        target_id=d["target_id"],
        source_frame=frame,
        sample_index=d["sample_index"],
        source_step=i + 1,
        source_decision=move["tool_call"],
        position_world=pt["position_world"],
        normal=n,
        target_uv=pt["target_uv"],
        measured_tcp=pose,
        public_tcp=p,
        quaternion=q,
        goal=goal,
        route=route,
        alternatives=alternatives,
        localization_in_prefix=any(
            m.get("name") == "localize_blood" and d["target_id"] in m["content"]
            for m in r["messages"][:-1]
        ),
    )


def project(e, n):
    if n is None:
        return None, None
    axis = np.asarray(n) / np.linalg.norm(n)
    signed = float(np.dot(e, axis))
    tangent = float(np.linalg.norm(e - signed * axis))
    ensure(math.isclose(math.hypot(signed, tangent), math.hypot(*e), abs_tol=1e-8), "projection")
    return signed, tangent


def bounds_check(r, output):
    """A post-hoc box test. Does not invoke the controller or project into bounds."""
    pred = output["parsed"]
    if not pred or pred.get("name") not in MOVES:
        return None
    t = trace(r["episode"])
    limits = t[0]["tool_response"]["limits"]["workspace_m"]
    base = None
    if pred["name"] == "move_relative":
        if target(r) in MOVES:
            base = tcp(r)[0]
        elif not r["branch"]:
            # A final decision can follow a read-only collision check.
            base = t[min(r["step"] - 1, len(t) - 1)]["observation"]["robot_state"]["tcp"][
                "position_m"
            ]
        else:
            prior = load(EX / "branches" / r["episode"] / r["branch"] / "verified.json")
            first = prior["prefix"]
            base = t[first]["observation"]["robot_state"]["tcp"]["position_m"]
            for entry in prior["transcript"][: r["step"] - first - 1]:
                fb = entry["feedback"]
                pose = fb.get("tcp", fb)
                if "position_m" in pose:
                    base = pose["position_m"]
    point = endpoint(pred, base)
    below = np.subtract(limits[0], point)
    above = np.subtract(point, limits[1])
    excess = 1000 * np.maximum(np.maximum(below, above), 0.0)
    return dict(
        id=r["id"],
        seed=r["seed"],
        step=r["step"],
        kind=r["kind"],
        expected=target(r),
        emitted=pred["name"],
        position_m=point,
        outside=bool(max(excess) > 1e-4),
        excess_mm=excess.tolist(),
        max_excess_mm=float(max(excess)),
    )


def diagnose(ref, pred, m):
    result = dict(
        normal_mm=None,
        tangent_mm=None,
        abs_normal_mm=None,
        unit_flag=False,
        frame_flag=False,
        copy_tcp=False,
        alternate_phase=None,
        alternate_target=None,
        endpoint=None,
        large_axis=None,
        one_axis=False,
        xy_swap=False,
        classification="no_motion",
        delta_height_mm=None,
    )
    e = m["components_mm"]
    if e is None:
        return result
    pos = ref["public_tcp"]
    out = endpoint(pred, pos)
    err = m["error_mm"]
    a, b = project(e, ref["normal"])
    result.update(
        endpoint=out,
        normal_mm=a,
        tangent_mm=b,
        abs_normal_mm=abs(a) if a is not None else None,
        large_axis="xyz"[int(np.argmax(np.abs(e)))],
        delta_height_mm=e[2],
    )
    if err <= 1:
        result["classification"] = "within_1mm"
        return result
    # Test signatures only. No result is corrected or re-executed.
    is_delta = pred["name"] == "move_relative"
    raw = np.asarray(pred["arguments"]["delta_m" if is_delta else "position_m"])
    goal = np.asarray(ref["goal"])
    expected = goal - np.asarray(pos) if is_delta else goal
    other = goal if is_delta else goal - np.asarray(pos)
    result["xy_swap"] = (
        math.dist(raw[:2], other[:2]) <= 1e-5 and math.dist(raw[:2], expected[:2]) > 0.001
    )
    result["unit_flag"] = (
        any(math.dist(raw * factor, expected) <= 0.001 for factor in (0.001, 1000.0))
        and np.linalg.norm(expected) > 0.002
    )
    if is_delta:
        rotation = Rotation.from_quat(np.roll(ref["quaternion"], -1))
        result["frame_flag"] = (
            math.dist(rotation.apply(raw), expected) <= 0.001
            and math.dist(rotation.apply(raw), raw) > 0.001
        )
    result["copy_tcp"] = math.dist(pos, out) <= 0.0001
    result["one_axis"] = sum(abs(v) > 0.01 for v in e) == 1
    for phase, other in ref["route"].items():
        if phase != ref["phase"] and math.dist(out, other) <= 0.001:
            result["alternate_phase"] = phase
    for name, other in ref["alternatives"]:
        if math.dist(out, other) <= 0.001:
            result["alternate_target"] = name
            break
    for condition, label in [
        (m["vector_swap"], "absolute_delta"),
        (result["xy_swap"], "absolute_delta_xy"),
        (result["unit_flag"], "scale_1000"),
        (result["frame_flag"], "tool_frame"),
        (result["copy_tcp"], "near_tcp"),
        (result["alternate_phase"], "other_waypoint"),
        (result["alternate_target"], "other_target"),
        (result["one_axis"], "single_axis"),
        (True, "undetermined"),
    ]:
        if condition:
            result["classification"] = label
            break
    return result


def stats(entries):
    normal = [v for v in entries if v["normal_mm"] is not None]
    return dict(
        n=len(entries),
        projectable=len(normal),
        signed_normal=dist([v["normal_mm"] for v in normal]),
        abs_normal=dist([v["abs_normal_mm"] for v in normal]),
        tangent=dist([v["tangent_mm"] for v in normal]),
        classes=Counter(v["classification"] for v in entries),
        flags={
            k: sum(bool(v[k]) for v in entries)
            for k in (
                "unit_flag",
                "frame_flag",
                "copy_tcp",
                "one_axis",
                "alternate_phase",
                "alternate_target",
                "xy_swap",
            )
        },
    )
