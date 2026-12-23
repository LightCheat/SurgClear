"""Read-only checks on decision context, association and history before first intervention."""

from collections import Counter

import numpy as np

from .common import (
    ARMS,
    MODELS,
    OUT,
    ROOT,
    csvout,
    ensure,
    load,
    raw,
    rows,
    scenarios,
    sealed,
    table,
)
from .geometry import MOVES, angular, distance
from .metrics import calls
from .runner import path_for


def location(seed):
    record = next(x for x in load(OUT / "audit/forks.json") if x["seed"] == seed)
    x = record["first"]
    archive = raw(path_for("main", "epoch_2", "A", seed))
    loc = {}
    last_view = None
    for a in archive[: record["fork"]]:
        r = a["feedback"]
        n = (a["command"] or {}).get("name")
        if n == "observe_scene" and a["executed"]:
            last_view = a["frame_after"]
            loc = {}
        if n == "localize_blood" and r.get("position_world"):
            loc[r["target_id"]] = r["position_world"]
    end = x["goal"]["position_m"]
    nearest = sorted([(distance(p[:2], end[:2]), k) for k, p in loc.items()])
    public = x["target_proxy"] or {}
    visible_cmds = [
        (c, v)
        for c, v in calls(archive[record["fork"] - 1]["messages"])
        if c["name"] == "localize_blood" and v.get("ok")
    ]
    prompt_ids = [v["target_id"] for c, v in visible_cmds]
    prev = next(
        v
        for v in table(OUT / "audit/candidate_poses.csv")
        if v["model"] == "epoch_2" and int(v["seed"]) == seed and v["first"] == "True"
    )
    return dict(
        seed=seed,
        round=x["round"],
        phase="相对下降" if x["tool"] == "move_relative" else "绝对定位",
        frame=last_view,
        active_frame=x["frame_before"],
        prompt_ids=prompt_ids,
        nearest_history=nearest[0][1] if nearest else None,
        nearest_xy_mm=nearest[0][0] if nearest else None,
        absent_from_prompt=bool(nearest and nearest[0][1] not in prompt_ids),
        prompt_xy_mm=public.get("xy_mm"),
        pre_height_mm=public.get("pre_height_mm"),
        goal_height_mm=public.get("requested_height_mm"),
        recent_positive_dz=prev["recent_positive_dz"],
        dz_mm=x["dz_mm"],
        cmd=x["cmd"],
        endpoint=x["goal"],
        previous_tcp=x["tcp"],
    )


def evidence():
    prior = {}
    for split in ("train", "validation"):
        delta = []
        for x in rows(ROOT / f"sft_dataset/sft_v2/{split}.jsonl"):
            if x["origin"] != "visual":
                continue
            a = x["messages"][-1].get("tool_calls", [{}])[0].get("function", {})
            if a.get("name") == "move_relative":
                delta.append(-1000 * a["arguments"]["delta_m"][2])
        prior[split] = dict(
            n=len(delta),
            median_mm=float(np.median(delta)),
            in_band=sum(12.5 <= x <= 13.5 for x in delta),
        )
    geometry = {}
    for g in MODELS:
        movement = [
            x
            for x in table(OUT / "audit/candidate_poses.csv")
            if x["model"] == g and x["tool"] == "move_relative"
        ]
        repeats = [
            x
            for x in table(OUT / "audit/exposure.csv")
            if x["model"] == g and x["another_move"] == "True" and x["same"] == "True"
        ]
        geometry[g] = dict(
            same_next=len(repeats),
            visibility={
                k: sum(row[k] == "True" for row in repeats)
                for k in ("pair", "cause", "tcp", "current_query", "scope")
            },
        )
        for k, val in [("accepted", "True"), ("rejected", "False")]:
            v = [-float(x["dz_mm"]) for x in movement if x["ok"] == val]
            geometry[g][k] = dict(
                n=len(v),
                in_band=sum(12.5 <= z <= 13.5 for z in v),
                median=float(np.median(v)),
                low=min(v),
                high=max(v),
            )
    exposure = [location(x["seed"]) for x in load(OUT / "audit/forks.json")]
    contrasts = []
    for n in (12444201, 12444212):
        d = load(OUT / f"audit/contrast_{n}.json")
        k = d["split"]["key"]
        a, b = (d[g][k - 1] for g in MODELS)
        contrasts.append(
            dict(
                seed=n,
                **d["split"],
                distance_mm=distance(a["goal"]["position_m"], b["goal"]["position_m"]),
                angle_deg=angular(
                    a["goal"]["quaternion_wxyz"], b["goal"]["quaternion_wxyz"]
                ),
                first_name_or_status=next(
                    (
                        x["round"]
                        for x, y in zip(d["epoch_2"], d["epoch_3"])
                        if x["tool"] != y["tool"] or x["ok"] != y["ok"]
                    ),
                    None,
                ),
            )
        )
    contexts = []
    for g in MODELS:
        for seed in scenarios():
            base = raw(path_for("main", g, "A", seed))
            first = next(
                (
                    x["round"]
                    for x in base
                    if (x["command"] or {}).get("name") in MOVES
                    and x["feedback"].get("failure_stage") == "preflight"
                ),
                len(base),
            )
            for arm in ARMS[1:]:
                new = raw(path_for("main", g, arm, seed))
                sent = [x["context_audit"] for x in new]
                tokens = [x["feedback_tokens"] for x in sent if x["feedback"]]

                def same(x, y):
                    return (
                        x["messages"] == y["messages"]
                        and x["output"]["token_hash"] == y["output"]["token_hash"]
                        and x["feedback"] == y["feedback"]
                    )

                contexts.append(
                    dict(
                        model=g,
                        seed=seed,
                        arm=arm,
                        rounds=len(new),
                        F_rounds=len(tokens),
                        F_tokens=sum(tokens),
                        T_tokens=sum(t["task_tokens"] for t in sent),
                        net_tokens=sum(t["net_tokens"] for t in sent),
                        F_token_max=max(tokens, default=0),
                        extra_clipped=sum(bool(t["removed_turns"]) for t in sent),
                        removed=Counter(k for t in sent for k in t["removed_turns"]),
                        max_tokens=max(x["output"]["input_tokens"] for x in new),
                        before_F_identical=(
                            len(new) >= first
                            and all(
                                same(x, y)
                                for x, y in zip(base[:first], new[:first], strict=True)
                            )
                        )
                        if arm == "F"
                        else None,
                    )
                )
    # Detailed review for non-effective intakes. Projection on the actual local -Z axis.
    dry = []
    for d in load(OUT / "probes/summary.json"):
        if d["kind"] != "dry":
            continue
        seed = d["seed"]
        probe = load(OUT / f"probes/dry_{seed}.json")
        first = probe["at_start"]
        x = np.asarray(first["world_tip_m"])
        pts = []
        visible = []
        items = raw(path_for("main", "epoch_2", "A", seed))
        for r in items[: d["start"]]:
            n = (r["command"] or {}).get("name")
            if n == "observe_scene":
                pts = []
            if n == "localize_blood" and r["feedback"].get("position_world"):
                q = r["feedback"]
                pts.extend(
                    (q["target_id"], p["position_world"])
                    for p in [q, *q.get("samples", [])]
                )
        for c, v in calls(items[d["start"] - 1]["messages"]):
            if c["name"] == "localize_blood" and v["ok"]:
                visible.extend(
                    (v["target_id"], p["position_world"])
                    for p in (v.get("samples") or [v])
                    if p.get("position_world")
                )
        target, point = min(pts, key=lambda p: distance(x, p[1]))
        delta = np.array(point) - x
        mm = distance(x, point)
        ensure(
            abs(mm - probe["nearest_visible"]["distance_mm"]) < 0.001,
            "point discrepancy",
        )
        dry.append(
            dict(
                seed=seed,
                start=d["start"],
                duration_s=d["seconds"],
                tip_m=x.tolist(),
                axis=first["axis"],
                history_id=target,
                history_point=point,
                distance_mm=mm,
                angle_deg=float(
                    np.degrees(
                        np.arccos(
                            np.clip(
                                np.dot(delta, first["axis"]) / np.linalg.norm(delta),
                                -1,
                                1,
                            )
                        )
                    )
                ),
                nearest_in_prompt_mm=min(
                    (distance(x, p) for _, p in visible), default=None
                ),
                minimum_liquid_mm=d["min_true_mm"],
                in_radius_max=d["maxima"]["within"],
                occlusion="none to test within radius",
            )
        )
    csvout(OUT / "audit/first_rejections.csv", exposure)
    csvout(OUT / "audit/ineffective.csv", dry)
    csvout(OUT / "context_cost.csv", contexts)
    sealed(
        OUT / "evidence.json",
        dict(
            training_motion=prior,
            geometry=geometry,
            first_rejections=exposure,
            contrasts=contrasts,
            ineffective=dry,
            f_prefix_matches=sum(bool(c["before_F_identical"]) for c in contexts),
        ),
    )
    return load(OUT / "evidence.json")


if __name__ == "__main__":
    print(evidence()["f_prefix_matches"])
