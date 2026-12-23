"""Matched scene analysis. Never pools branches or calls across scenes as independent units."""

import numpy as np
from scipy.stats import binomtest

from closed_loop.__main__ import check_cache
from closed_loop.review import summary, wilson

from .audit import divergence
from .common import (
    ARMS,
    MODELS,
    OLD,
    OUT,
    RULES,
    csvout,
    ensure,
    load,
    raw,
    rows,
    sealed,
    signature,
)
from .geometry import same
from .metrics import observe, totals
from .runner import cache, jobs, path_for

OUTCOMES = (
    "tolerance_repeats",
    "strict",
    "success",
    "legacy",
    "reached",
    "clearance",
    "repeats",
    "exact",
    "rejects",
    "protected",
    "forced",
    "wrong",
    "unable",
    "zero",
    "stalled",
    "home",
)
EFF = (
    "calls",
    "rounds",
    "tokens",
    "generated",
    "inference_s",
    "tcp_m",
    "sim_s",
    "wall_s",
)


def sensitivity(steps):
    # Secondary endpoint. Keep earlier rejections when the clock alone changed
    # or a nominally successful motion left TCP within both tolerance bands.
    history = []
    seen_target = None
    prior = []
    same_count = 0
    for x in steps:
        f = x["feedback"]
        n = x["tool"]
        if (
            x["new_image"]
            or x["gain_ml"] > RULES["gain_ml"]
            or x["pump"] != x["pump_before"]
        ):
            history = []
        if n == "localize_blood" and x["ok"]:
            target = (f.get("frame_id"), f.get("target_id"), f.get("position_world"))
            if target != seen_target:
                history = []
            seen_target = target
        if n == "set_suction_level" and x["ok"]:
            history = []
        history = [q for q in history if same(q["tcp"], x["tcp"])]
        if x.get("reject"):
            if any(same(x["goal"], q["goal"]) for q in history):
                same_count += 1
                if not x["repeat"]:
                    prior.append(x["round"])
            history.append(x)
    return dict(
        tolerance_repeats=same_count,
        additional_rounds=prior,
        tiny_moves=sum(
            1
            for x in steps
            if x.get("eligible")
            and x["ok"]
            and np.linalg.norm(np.subtract(x["tcp"]["position_m"], x["actual"]))
            <= RULES["position_mm"] / 1000
        ),
    )


def effect(v):
    a = np.array(v, dtype=float)
    if not len(v):
        return dict(n=0, mean=None, ci=None)
    rng = np.random.default_rng(RULES["seed"])
    sample = rng.choice(a, (RULES["samples"], len(a))).mean(axis=1)
    return dict(
        n=len(a), mean=float(a.mean()), ci=np.percentile(sample, [2.5, 97.5]).tolist()
    )


def match(old, new, outcome):
    shared = sorted(old.keys() & new.keys())
    ensure(len(old) == len(new) == len(shared), "missing pair")
    z = {k: [] for k in ("both", "lost", "added", "neither")}
    for s in shared:
        z[
            ("both" if new[s][outcome] else "lost")
            if old[s][outcome]
            else ("added" if new[s][outcome] else "neither")
        ].append(s)
    total = len(z["added"]) + len(z["lost"])
    z["p"] = float(binomtest(len(z["added"]), total).pvalue) if total else 1.0
    return z


def comparison(old, new):
    shared = sorted(old)
    d = {
        k: match(old, new, k)
        for k in ("strict", "success", "legacy", "reached", "protected")
    }
    common = d["strict"]["both"]
    d["effects"] = {
        k: effect([float(new[s][k]) - float(old[s][k]) for s in shared])
        for k in OUTCOMES
    }
    d["efficiency"] = {}
    for sub, keys in (
        ("all", shared),
        ("both_strict", common),
        ("both_physical", d["success"]["both"]),
    ):
        d["efficiency"][sub] = {
            k: dict(
                old=summary([old[s][k] for s in keys]),
                new=summary([new[s][k] for s in keys]),
                change=effect([new[s][k] - old[s][k] for s in keys]),
            )
            for k in EFF
        }
    d["lower_clearance"] = [
        s for s in shared if old[s]["clearance"] - new[s]["clearance"] > 1e-9
    ]
    d["earlier_worse"] = [
        s for s in d["lower_clearance"] if new[s]["rounds"] < old[s]["rounds"]
    ]
    d["early_declaration"] = [
        s for s in d["earlier_worse"] if new[s]["claim"] or new[s]["unable"]
    ]
    return d


def factor(table):
    # contrasts ordered A, F, T, FT
    coefficients = {
        "F_at_T0": [-1, 1, 0, 0],
        "F_at_T1": [0, 0, -1, 1],
        "T_at_F0": [-1, 0, 1, 0],
        "T_at_F1": [0, -1, 0, 1],
        "F_main": [-0.5, 0.5, -0.5, 0.5],
        "T_main": [-0.5, -0.5, 0.5, 0.5],
        "FT_vs_A": [-1, 0, 0, 1],
        "interaction": [1, -1, -1, 1],
    }
    return {
        k: {
            v: effect(
                [
                    sum(c * table[a][s][v] for c, a in zip(w, ARMS, strict=True))
                    for s in sorted(table["A"])
                ]
            )
            for v in OUTCOMES
        }
        for k, w in coefficients.items()
    }


def aggregate(data):
    allrows = list(data.values())
    reached = [x for x in allrows if x["reached"]]
    protected = [x for x in allrows if x["protected"]]
    common = dict(all=allrows, protected=protected, reached=reached)
    groups = {}
    for title, values in common.items():
        total = totals(values)
        n = len(values)
        total.update(
            tolerance_repeats=sum(x["tolerance_repeats"] for x in values),
            tiny_moves=sum(x["tiny_moves"] for x in values),
            clearance=summary([x["clearance"] for x in values]),
            max_chain=max((x["longest"] for x in values), default=0),
            seeds=[x["seed"] for x in values],
            strict_ci=wilson(total["strict"], n),
            success_ci=wilson(total["success"], n),
            efficiency={k: summary([x[k] for x in values]) for k in EFF},
            post_down_scenes=sum(x["post_down"] > 0 for x in values),
            post_reject_scenes=sum(x["post_rejected"] > 0 for x in values),
            post_gain_scenes=sum(x["post_gains"] > 0 for x in values),
            wrong_denominator=total["claim"],
            self_exit=sum(x["unable"] and not x["reached"] for x in values),
            mean_repeats=total["repeats"] / n if n else None,
            any_repeat=sum(x["repeats"] > 0 for x in values),
            feedback_tokens=sum(x["f_tokens"] for x in values),
            extra_tokens=sum(x["extra_tokens"] for x in values),
            lost_images=sum(x["lost_images"] for x in values),
            clipped_rounds=sum(x["clipped_rounds"] for x in values),
            affected_rounds=sum(x["affected_rounds"] for x in values),
            net_tokens=sum(x["net_tokens"] for x in values),
        )
        groups[title] = total
    return groups


def validate(stage):
    f = load(OUT / "freeze.json")
    ensure(
        signature({k: v for k, v in f.items() if k != "fingerprint"})
        == f["fingerprint"],
        "manifest",
    )
    ensure(
        load(OUT / (stage + "_done.json"))["freeze"] == f["fingerprint"], "wrong stage"
    )
    for g, a, s, n in jobs(f, stage):
        ensure(
            check_cache(
                cache(f, stage, g, a, s, n), g, s, path_for(stage, g, a, s["seed"])
            ),
            "failed files",
        )
    return f


def branches():
    manifest = validate("branch")
    results = []
    for model, arm, s, n in jobs(manifest, "branch"):
        folder = path_for("branch", model, arm, s["seed"])
        m, timeline = observe(folder)
        fork = timeline[n - 1]
        after = timeline[n:]
        log = load(folder / "match.json")
        state = load(folder / "at_fork.json")
        actual = raw(folder)
        ensure(not any(x.get("replayed_prefix") for x in actual[n:]), "suffix")
        if arm == "B":
            ensure(
                log["matched_to_A"] and actual[n]["context_audit"]["feedback"],
                "missing intervention",
            )
        row = dict(
            seed=s["seed"],
            arm=arm,
            fork=n,
            at90=fork["ratio"] >= 0.9,
            starting_ratio=fork["ratio"],
            snapshot=log["current"],
            baseline_reproduction=log["agrees_with_original"] if arm == "A" else None,
            difference=log["first_difference"],
            prompt_ok=log["original_next_context"],
            remaining_rounds=state["remaining"]["rounds"],
            remaining_requests=state["remaining"]["requests"],
            remaining_s=state["remaining"]["sim_s"],
            actual_rounds=len(after),
            suffix_inference_s=sum(x["latency_s"] for x in actual[n:]),
            suffix_calls=sum(x["executed"] for x in actual[n:]),
            suffix_sim=m["sim_s"] - fork["sim_s"],
            extra_ml=after[-1]["removed_ml"] - fork["removed_ml"],
            exact=m["exact"],
            repeats=m["repeats"],
            end=m["end"],
            clearance=m["clearance"],
            off=m["off"],
            home=m["home"],
            forced=m["forced"],
            success=m["success"],
            legacy=m["legacy"],
            strict=m["strict"],
            wrong=m["wrong"],
            unable=m["unable"],
            f_tokens=sum(x["context_audit"]["feedback_tokens"] for x in actual[n:]),
            path=m["path"],
        )
        for name, seq in (("first6_", after[:6]), ("", after)):
            candidate = [z for z in seq if z.get("goal")]
            row.update(
                {
                    name + k: v
                    for k, v in dict(
                        same=any(same(x["goal"], fork["goal"]) for x in candidate),
                        same_noprogress=any(
                            same(x["goal"], fork["goal"])
                            and x.get("geom_epoch") == fork["geom_epoch"]
                            for x in candidate
                        ),
                        move=any(x["moved"] for x in seq),
                        gain=any(x["gain_ml"] > RULES["gain_ml"] for x in seq),
                        retreat=any(x["tool"] == "retreat" and x["ok"] for x in seq),
                    ).items()
                }
            )
        row.update(sensitivity(timeline))
        row["voluntary_return"] = (
            row["home"] and row["off"] and not row["forced"] and row["retreat"]
        )
        row["first6"] = [x["tool"] for x in after[:6]]
        results.append(row)
    fields = (
        "first6_same",
        "first6_same_noprogress",
        "first6_move",
        "first6_gain",
        "first6_retreat",
        "same",
        "same_noprogress",
        "move",
        "gain",
        "retreat",
        "voluntary_return",
        "home",
        "off",
        "strict",
        "legacy",
        "success",
        "wrong",
        "unable",
        "forced",
        "repeats",
        "clearance",
    )
    grouped = {a: {x["seed"]: x for x in results if x["arm"] == a} for a in ("A", "B")}
    ensure(
        all(
            grouped["A"][s]["snapshot"] == grouped["B"][s]["snapshot"]
            for s in grouped["A"]
        ),
        "fork hash mismatch",
    )
    report = dict(
        n=len(grouped["A"]),
        matched=sum(x["baseline_reproduction"] for x in grouped["A"].values()),
        unmatched=[
            x["seed"] for x in grouped["A"].values() if not x["baseline_reproduction"]
        ],
        reached=sum(x["at90"] for x in grouped["A"].values()),
    )
    for a, v in grouped.items():
        report[a] = {k: sum(x[k] for x in v.values()) for k in fields}
        report[a]["clearance"] /= len(v)
        report[a]["when_below"] = {
            k: sum(int(x[k]) for x in v.values() if not x["at90"])
            for k in ("gain", "success", "strict")
        }
    report["paired"] = {
        k: effect(
            [float(grouped["B"][s][k]) - float(x[k]) for s, x in grouped["A"].items()]
        )
        for k in fields
    }
    csvout(OUT / "branch.csv", results)
    sealed(OUT / "branch_summary.json", dict(result=report, records=results))
    return report


def measure_arm(model, arm, seed):
    d = path_for("main", model, arm, seed)
    m, t = observe(d)
    actions = raw(d)
    a = [x["context_audit"] for x in actions if x.get("context_audit")]
    m.update(
        arm=arm,
        affected_rounds=sum(bool(x["feedback"]) for x in a),
        f_tokens=sum(x["feedback_tokens"] for x in a),
        extra_tokens=sum(x["additional_tokens"] for x in a),
        net_tokens=sum(x["net_tokens"] for x in a),
        lost_images=sum(x["removed_images"] for x in a),
        clipped_rounds=sum(bool(x["removed_turns"]) for x in a),
        replayed=load(d / "replay.json")["verified"],
    )
    m.update(sensitivity(t))
    return m, t


def experiment():
    f = validate("main")
    base = load(OLD / "main.json")
    table = {g: {a: {} for a in ARMS} for g in MODELS}
    metrics = []
    decisions = []
    for g in MODELS:
        for rec in base["scenarios"]:
            s = rec["seed"]
            ensure(
                check_cache(base, g, rec, path_for("main", g, "A", s)), "baseline cache"
            )
            panels = {}
            for a in ARMS:
                m, t = measure_arm(g, a, s)
                ensure(
                    m["replayed"]
                    and signature(load(path_for("main", g, a, s) / "initial.json"))
                    == signature(rec["initial"]),
                    "initial mismatch",
                )
                table[g][a][s] = m
                panels[a] = t
                metrics.append(m)
                for x in t:
                    if x.get("reject"):
                        decisions.append(dict(model=g, arm=a, seed=s, **x))
            for a in ARMS[1:]:
                diff = divergence(panels["A"], panels[a])

                first = table[g]["A"][s]["first"]
                table[g][a][s]["first_exact"] = diff["exact"]
                table[g][a][s]["first_key"] = diff["key"] or diff["exact"]
                table[g][a][s]["key_reason"] = diff["reason"]
                if a == "F":
                    table[g][a][s]["unchanged_pre_f"] = bool(
                        diff["exact"] is None or (first and diff["exact"] > first)
                    )
    groups = {g: {a: aggregate(table[g][a]) for a in ARMS} for g in MODELS}
    paired = {
        g: {a: comparison(table[g]["A"], table[g][a]) for a in ARMS[1:]} for g in MODELS
    }
    effects = {g: factor(table[g]) for g in MODELS}
    common = {
        g: [s for s in table[g]["A"] if all(table[g][a][s]["strict"] for a in ARMS)]
        for g in MODELS
    }
    efficiency = {
        g: {
            a: {k: summary([table[g][a][s][k] for s in common[g]]) for k in EFF}
            for a in ARMS
        }
        for g in MODELS
    }
    events = list(rows(OUT / "events.jsonl"))
    clock = {}
    for stage in ("pilot", "branch", "main"):
        start = min(
            x["time"]
            for x in events
            if x.get("stage") == stage and x["event"] == "start"
        )
        end = min(
            x["time"]
            for x in events
            if x.get("stage") == stage and x["event"] == "complete"
        )
        clock[stage] = dict(start=start, end=end, wall=end - start)
    b = branches()
    output = dict(
        freeze=f["fingerprint"],
        groups=groups,
        paired=paired,
        effects=effects,
        common_success=common,
        common_efficiency=efficiency,
        branches=b,
        wall_time=clock,
        baseline_reused=40,
        full_new=120,
        branch_new=26,
        preF_identical={
            g: sum(m["unchanged_pre_f"] for m in table[g]["F"].values()) for g in MODELS
        },
        original=base["fingerprint"],
        new_verified=sum(x["replayed"] for x in metrics if x["arm"] != "A"),
    )
    sealed(OUT / "summary.json", output)
    sealed(OUT / "scenes.json", metrics)
    csvout(OUT / "scenes.csv", metrics)
    csvout(OUT / "rejections.csv", decisions)
    csvout(
        OUT / "groups.csv",
        [
            dict(model=g, arm=a, subset=sub, **v)
            for g in MODELS
            for a in ARMS
            for sub, v in groups[g][a].items()
        ],
    )
    csvout(
        OUT / "effects.csv",
        [
            dict(model=g, contrast=c, metric=k, **val)
            for g in MODELS
            for c, v in effects[g].items()
            for k, val in v.items()
        ],
    )
    csvout(
        OUT / "differences.csv",
        [
            dict(
                model=g,
                arm=a,
                seed=s,
                **{k: float(m[k]) - float(table[g]["A"][s][k]) for k in OUTCOMES},
            )
            for g in MODELS
            for a in ARMS[1:]
            for s, m in table[g][a].items()
        ],
    )
    csvout(
        OUT / "efficiency.csv",
        [
            dict(model=g, arm=a, subset=sub, metric=k, **v)
            for g in MODELS
            for a in ARMS[1:]
            for sub, stats in paired[g][a]["efficiency"].items()
            for k, v in stats.items()
        ],
    )
    return output, metrics


if __name__ == "__main__":
    import sys

    if "branch" in sys.argv:
        print(branches()["matched"])
    else:
        print(experiment()[0]["new_verified"])
