"""Derive all endpoint, capability and perturbation diagnostics from cached outputs."""

import json
from collections import Counter

from training.sft.v0_data import KINDS, dump
from training.sft.v0_model import compare_action

from . import diagnostics as diag
from . import geometry as geo
from .ablation import CONDITIONS, prepare
from .analyze import analyze, checked, write_csv
from .metrics import decision
from .probes import prompts, response_ok
from .protocol import DATA, MODELS, MOVES, OUT, ensure, load, rows, target
from .run import signature


def metricrow(r, record):
    o = record["output"]
    item = decision(r, o)
    signals, immediate = diag.feedback_categories(r)
    item.update(
        **diag.classify(r, o),
        review_stage=diag.after_intake(r),
        signals=signals,
        immediate=immediate,
    )
    return item


def geometry(panel, results, case_list):
    details = {x["id"]: geo.describe(x) for x in panel if target(x) in MOVES}
    records = []
    for c in case_list:
        key = c["id"]
        if key not in details:
            continue
        ref = details[key]
        c["reference"] = ref
        for m in MODELS:
            x = c["predictions"][m]
            pred = results[m][key]["output"]["parsed"]
            motion = dict(
                error_mm=x["error_mm"],
                components_mm=None
                if x["error_mm"] is None
                else [x["dx_mm"], x["dy_mm"], x["dz_mm"]],
                vector_swap=x["vector_swap"],
            )
            d = geo.diagnose(ref, pred, motion)
            x.update(d)
            records.append(
                dict(
                    model=m,
                    id=key,
                    seed=c["seed"],
                    kind=c["kind"],
                    phase=ref["phase"],
                    prediction=x["pred"],
                    tool=x["gold"],
                    error_mm=x["error_mm"],
                    dx_mm=x["dx_mm"],
                    dy_mm=x["dy_mm"],
                    dz_mm=x["dz_mm"],
                    angle_deg=x["rotation_deg"],
                    target=ref["target_id"],
                    normal=ref["normal"],
                    frame=ref["source_frame"],
                    **d,
                )
            )
    ensure(len(records) == 2040, "geometry count")
    write_csv(OUT / "geometry.csv", records)
    dump(OUT / "references.json", details)
    return {
        m: {
            k: geo.stats(
                [
                    x
                    for x in records
                    if x["model"] == m and (k == "all" or k in (x["tool"], x["kind"], x["phase"]))
                ]
            )
            for k in ("all", *MOVES, "normal", "spatial", "recovery", *geo.PHASES)
        }
        for m in MODELS
    }


def canonical(o):
    action = o["parsed"]
    if action is None:
        return ("invalid", o["text"])
    return ("finish", action["status"]) if action.get("finish") else ("tool", action)


def changed(old, new):
    if not old["parsed"] or not new["parsed"]:
        return canonical(old) != canonical(new)
    base = old["parsed"]
    msg = (
        dict(content=json.dumps(base))
        if base.get("finish")
        else dict(tool_calls=[dict(function=base)])
    )
    return not compare_action(dict(messages=[msg]), new["text"])["arguments_close"]


def vision(panel, results):
    variants, spec = prepare(panel)
    info = load(OUT / "vision_manifest.json")
    ensure(all(info[k] == v for k, v in spec.items()), "vision provenance")
    selected = [r for r in panel if r["id"] in variants]
    donor = {q["id"]: q for q in info["selected"]}
    history = {}
    summary = {}
    cases = []
    tab = []
    for m in MODELS[:2]:
        history[m] = {}
        summary[m] = {}
        for cond in CONDITIONS:
            rec = list(rows(OUT / m / f"vision_{cond}.jsonl"))
            ensure(len(rec) == len(selected) == 200, "vision count")
            g = []
            for i, (e, r) in enumerate(zip(rec, selected, strict=True)):
                rid = r["id"]
                ensure(
                    e["id"] == rid
                    and e["model"] == m
                    and e["index"] == i
                    and e["cache_key"]
                    == signature([signature(info), m, "vision", cond, rid, variants[rid][cond]]),
                    "vision cache",
                )
                o = e["output"]
                if cond == "A":
                    ensure(results[m][rid]["output"]["token_hash"] == o["token_hash"], "A mismatch")
                    history[m][rid] = o
                b = history[m][rid]
                old = decision(r, b)
                x = decision(r, o)
                x.update(
                    **diag.classify(r, o),
                    intervention=cond in donor[rid]["changed"],
                    action_change=canonical(b) != canonical(o),
                    tool_change=x["pred"] != old["pred"],
                    semantic_change=changed(b, o),
                    gained=x["close"] and not old["close"],
                    lost=old["close"] and not x["close"],
                    move=x["motion"] is not None,
                )
                g.append(x)
                cases.append(
                    dict(
                        model=m,
                        condition=cond,
                        id=rid,
                        seed=r["seed"],
                        kind=r["kind"],
                        tool=target(r),
                        donor_seed=donor[rid]["donor_seed"],
                        **{
                            key: x[key]
                            for key in (
                                "valid",
                                "tool_change",
                                "action_change",
                                "semantic_change",
                                "close",
                                "exact",
                                "intervention",
                                "gained",
                                "lost",
                                "pred",
                            )
                        },
                    )
                )
            summary[m][cond] = {}
            for k in ("all", "changed_inputs", "with_parameters", "motion", *KINDS):
                subset = [
                    x
                    for x in g
                    if k == "all"
                    or x["kind"] == k
                    or (k == "with_parameters" and x["has_params"])
                    or (k == "changed_inputs" and x["intervention"])
                    or (k == "motion" and x["move"])
                ]
                stats = diag.rates(subset)
                stats.update(
                    {
                        t: sum(x[t] for x in subset)
                        for t in (
                            "action_change",
                            "tool_change",
                            "semantic_change",
                            "gained",
                            "lost",
                        )
                    }
                )
                summary[m][cond][k] = stats
                tab.append(dict(model=m, condition=cond, subset=k, **stats))
    write_csv(OUT / "vision.csv", tab)
    write_csv(OUT / "vision_changes.csv", cases)
    return summary


def probes(panel):
    plan = load(OUT / "probes_manifest.json")
    samples = prompts(panel)
    ensure(plan["tests"] == samples, "probe source")
    ans = {}
    for m in MODELS:
        rec = list(rows(OUT / m / "probes.jsonl"))
        ensure(len(rec) == 60, "probe count")
        for x, test in zip(rec, samples, strict=True):
            ensure(
                x["id"] == test["id"]
                and x["model"] == m
                and x["allowed"] == response_ok(test, x["parsed"])
                and x["cache_key"] == signature([signature(plan), m, x["id"]]),
                "probe integrity",
            )
        ans[m] = {}
        for k in plan["policy"]:
            group = [x for x in rec if x["code"] == k]
            ans[m][k] = dict(
                n=len(group),
                allowed=sum(x["allowed"] for x in group),
                tools=Counter((x["parsed"] or {}).get("name", "other") for x in group),
            )
    return ans


def extend():
    data = analyze()
    val = list(rows(DATA / "validation.jsonl"))
    raw = {}
    case_list = load(OUT / "cases.json")
    tables = []
    prf = []
    matrix = []
    groups = []
    perf = []
    detail = []
    workspace = []
    for m in MODELS:
        rec = checked(m, "generate", "validation", val)
        raw[m] = {r["id"]: r for r in rec}
        all_rows = [metricrow(x, r) for x, r in zip(val, rec, strict=True)]
        for c, x in zip(case_list, all_rows, strict=True):
            ensure(c["id"] == x["id"], "case order")
            c["predictions"][m].update(
                status=x["action_status"],
                declared=x["declared"],
                missing=x["missing"],
                type_error=x["type_error"],
            )
            detail.append(
                dict(model=m, **{k: v for k, v in x.items() if k not in ("motion", "serialized")})
            )
        diag_m = diag.extended(all_rows, rec)
        observed = [geo.bounds_check(x, r["output"]) for x, r in zip(val, rec, strict=True)]
        for case, bounds in zip(case_list, observed, strict=True):
            case["predictions"][m]["outside"] = bounds["outside"] if bounds else None
            if bounds:
                workspace.append(dict(model=m, **bounds))
        moves = [p for p in observed if p]
        outside = [p for p in moves if p["outside"]]
        diag_m["workspace"] = dict(
            emitted=len(moves),
            outside=len(outside),
            max_excess_mm=max(p["max_excess_mm"] for p in moves),
            reference_outside=sum(p["expected"] in MOVES for p in outside),
        )
        s = data["models"][m]
        s["diagnostics"] = diag_m
        for cohort, obj in diag_m["cohorts"].items():
            groups.append(dict(model=m, cohort=cohort, **obj))
        for mode in ("named", "legal"):
            for tool, row in diag_m[mode].items():
                matrix.append(dict(model=m, mode=mode, gold=tool, **row))
            for tool, p in diag_m["prf" if mode == "named" else "legal_prf"].items():
                prf.append(dict(model=m, mode=mode, tool=tool, **p))
        for name in ["all", *KINDS]:
            sub = all_rows if name == "all" else [x for x in all_rows if x["kind"] == name]
            tables.append(
                dict(
                    model=m,
                    kind=name,
                    **diag.rates(sub),
                    loss=s["validation_loss"][name]["loss"],
                    matched_train_loss=s["matched_train_loss"][name]["loss"],
                )
            )
        perf.append(
            dict(
                model=m,
                **{key: v for key, v in diag_m["efficiency"].items() if not isinstance(v, dict)},
                **{
                    k + "_" + z: b
                    for k, v in diag_m["efficiency"].items()
                    if isinstance(v, dict)
                    for z, b in v.items()
                },
            )
        )
    for path, items in [
        ("overall_and_kinds", tables),
        ("parameters", groups),
        ("precision_recall", prf),
        ("confusion", matrix),
        ("efficiency", perf),
        ("decision_checks", detail),
        ("workspace", workspace),
    ]:
        write_csv(OUT / (path + ".csv"), items)
    write_csv(
        OUT / "termination.csv",
        [
            dict(
                model=m, **{k: v for k, v in s["diagnostics"]["terminal"].items() if k != "matrix"}
            )
            for m, s in data["models"].items()
        ],
    )
    write_csv(
        OUT / "termination_matrix.csv",
        [
            dict(model=m, gold=k, **v)
            for m, s in data["models"].items()
            for k, v in s["diagnostics"]["terminal"]["matrix"].items()
        ],
    )
    for kind in ["recovery", "review"]:
        values = []
        for m, s in data["models"].items():
            for key, t in s["diagnostics"][kind].items():
                for part in ["all", "direct", "moves"] if kind == "recovery" else ["all"]:
                    values.append(
                        dict(
                            model=m,
                            group=key,
                            part=part,
                            **{
                                k: v
                                for k, v in (t if part == "all" else t[part]).items()
                                if not isinstance(v, dict) and k != "scenes"
                            },
                        )
                    )
        write_csv(OUT / (kind + ".csv"), values)
    data["geometry"] = geometry(val, raw, case_list)
    data["vision"] = vision(val, raw)
    data["probes"] = probes(val)
    dump(OUT / "all_results.json", data)
    dump(OUT / "inspected_cases.json", case_list)
    return data


if __name__ == "__main__":
    print({k: (s["tool"], s["close"]) for k, s in extend()["models"].items()})
