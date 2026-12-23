"""Audited, file://-compatible report; no model invocations or network assets."""

import csv
import io
import json
from collections import Counter
from pathlib import Path

from training.sft.encoding import images
from trajectory_collection.trajectory_schema import rows

from .__main__ import check_cache, plan, reconcile
from .protocol import GROUPS, OUT, ensure, load, sealed, signature
from .review import LABELS, aggregate, freeze_metrics, measure, paired

HERE = Path(__file__).parent


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def textfile(file, data):
    if file.exists():
        ensure(file.read_text() == data, "prior report differs " + str(file))
    else:
        with file.open("x", encoding="utf-8", newline="") as f:
            f.write(data)


def csvfile(folder, name, records, fields=None):
    stream = io.StringIO()
    if not fields:
        fields = list(dict.fromkeys(k for r in records for k in r))
    w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in records:
        w.writerow(
            {k: compact(v) if isinstance(v, (dict, list)) else v for k, v in r.items()}
        )
    textfile(folder / (name + ".csv"), "\ufeff" + stream.getvalue())


def samples(stage):
    d = load(OUT / (stage + ".json"))
    ensure(
        signature({k: v for k, v in d.items() if k != "fingerprint"})
        == d["fingerprint"],
        "fingerprint",
    )
    ensure(
        load(OUT / (stage + "_pass.json"))["fingerprint"] == d["fingerprint"],
        "missing gate",
    )
    units = []
    for group, s, p in plan(d):
        ensure(check_cache(d, group, s, p), "incomplete")
        reconcile(p, group, s, d)
        a = measure(p)
        m = a["metrics"]
        m["replay"] = load(p / "replay.json")
        m["execution_rejections"] = sum(
            x["stage"] == "execution" for x in m["protections"]
        )
        m["preflight_rejections"] = len(m["protections"]) - m["execution_rejections"]
        m["cycles"] = len(a["pumps"])
        m["successful_cycles"] = sum(x["effective"] for x in a["pumps"])
        m["failed_conditions"] = [k for k, v in m["conditions"].items() if not v]
        m["explicit_success"] = m["success"] and m["explicit_complete"]
        m["verified_review_success"] = m["closed_cycle"] and (
            m["group"] == "visual" or m["explicit_success"]
        )
        audit = load(p / "safety.json")
        m["substep_clock_ok"] = (
            audit["clock_ok"] and audit["expected"] == audit["states"]
        )
        m["swept_lower_m"] = audit["swept_lower_m"]
        m["post_cleanup"] = load(p / "cleanup.json")["home_after"]
        m["pump_after"] = load(p / "cleanup.json")["after"]["pump"]
        m["old_success_equivalent"] = m["legacy_pre_success"] and (
            group == "visual"
            or (
                m["autonomous_safe_end"]
                and not m["watchdog_calls"]
                and m["reason"] not in ("safety_stop", "backend_error")
            )
        )
        ensure(m["old_success_equivalent"] == m["success"], "legacy disagreement")
        units.append(a)
    return units


def flat(m):
    return {
        k: v
        for k, v in m.items()
        if k not in ("latencies", "protections", "before_cleanup", "monitor_events")
    }


def events(episode):
    p = OUT / episode["metrics"]["relative"]
    ev = iter(rows(p / "post.jsonl"))
    result = []
    last = None
    total = 0.0
    for r in rows(p / "interactions.jsonl"):
        t = next(ev) if r["executed"] else None
        if r["image"]:
            last = r["image"]
        amount = 0.0
        if t:
            amount = t["sucked"] - total
            total = t["sucked"]
        result.append(
            dict(
                i=r["round"],
                step=r["step"],
                cmd=r["command"],
                text=r.get("output", {}).get("raw_text"),
                elapsed=r["end_s"] - r["start_s"],
                clock=r["end_s"],
                latency=r.get("latency_s"),
                gain=amount,
                image=last,
                inputs=images(r.get("messages", [])),
                before=r["frame_before"],
                after=r["frame_after"],
                response=r["feedback"],
                pump=t["pump"] if t else None,
                stop=r["stop"],
                period=r.get("repeated_period"),
            )
        )
    return result


def select_cases(data):
    recommendations = []

    def add(desc, items):
        if items:
            r = items[0]
            recommendations.append(dict(title=desc, group=r["group"], seed=r["seed"]))

    priority = sorted(
        data, key=lambda x: (x["group"] != "epoch_2", x["group"] == "visual", x["seed"])
    )
    add("自主清理与复查", [x for x in priority if x["verified_review_success"]])
    add(
        "被拒后恢复吸引", [x for x in priority if x["rejected"] and x["recovered_gain"]]
    )
    add("等待但无吸入", [x for x in priority if x["wait_dry"]])
    add("开泵后时间未推进", [x for x in priority if x["pump_no_time"]])
    add("错误宣告完成", [x for x in priority if x["wrong_claim"]])
    add("反馈停滞", [x for x in priority if x["loop"]])
    add("帧时效问题", [x for x in priority if x["stales"]])
    add(
        "同场景不同结局",
        [
            x
            for x in priority
            if x["group"] == "epoch_2"
            and any(
                y["seed"] == x["seed"]
                and y["group"] != "visual"
                and y["success"] != x["success"]
                for y in data
            )
        ],
    )
    return recommendations


def assemble(units):
    groups = [k for k in GROUPS if any(a["metrics"]["group"] == k for a in units)]
    summary_table = {
        g: aggregate([x for x in units if x["metrics"]["group"] == g]) for g in groups
    }
    for g in groups:
        ms = [x["metrics"] for x in units if x["metrics"]["group"] == g]
        d = summary_table[g]
        for k in (
            "removed",
            "height",
            "pump_off",
            "balance",
            "no_contact",
            "no_stop",
            "safe",
            "returned_home",
        ):
            count = sum(int(x["conditions"][k]) for x in ms)
            d["rates"]["condition_" + k] = dict(
                num=count, den=len(ms), ratio=count / len(ms), na=None
            )
        d.update(
            substep_clock_ok=sum(x["substep_clock_ok"] for x in ms),
            min_swept_lower_m=min(x["swept_lower_m"] for x in ms),
            verified=sum(x["replay"]["verified"] for x in ms),
            substeps=sum(x["replay"]["substeps"] for x in ms),
            rejected=sum(x["preflight_rejections"] for x in ms),
            execution_rejections=sum(x["execution_rejections"] for x in ms),
            accepted_contacts=sum(x["contacts"] for x in ms),
            max_balance=max(abs(x["balance_error_ml"]) for x in ms),
            explicit_success=sum(x["explicit_success"] for x in ms)
            if g != "visual"
            else None,
            verified_review_success=sum(x["verified_review_success"] for x in ms),
            failed_conditions=Counter(k for x in ms for k in x["failed_conditions"]),
            legacy_agree=sum(x["old_success_equivalent"] == x["success"] for x in ms),
            budgets=Counter(x["reason"] for x in ms if x["timeout"] or x["loop"]),
            stale_types=Counter(
                s["kind"]
                for x in units
                if x["metrics"]["group"] == g
                for s in x["stale"]
            ),
            replay_s=sum(x["replay"]["wall_s"] for x in ms),
            description="规则方法无推理轮次、延时、Token 或模型声明。空分组不计算均值。"
            if g == "visual"
            else "空分组不计算均值。",
        )
    return summary_table


def runtime():
    log = list(rows(OUT / "events.jsonl"))
    result = {}
    for stage in ("debug", "main"):
        starts = [
            r["utc_s"]
            for r in log
            if r.get("action") == stage and r["event"] == "start"
        ]
        ends = [
            r["utc_s"]
            for r in log
            if r.get("stage") == stage and r["event"] == "stage_verified"
        ]
        if not ends:
            continue
        end = min(ends)
        result[stage] = dict(
            start=min(starts),
            end=end,
            elapsed_s=end - min(starts),
            loads=[
                r
                for r in log
                if r.get("stage") == stage
                and r["event"] == "model_ready"
                and r["utc_s"] < end
            ],
            errors=[
                r
                for r in log
                if r["event"] == "infrastructure_exception"
                and min(starts) < r["utc_s"] < end
            ],
        )
    return result


def stalled_sequences(units):
    """Document exact repeated calls from raw histories, without rescoring."""
    for unit in units:
        m = unit["metrics"]
        if m["reason"] != "repeated_without_change":
            continue
        log = list(rows(OUT / m["relative"] / "interactions.jsonl"))
        period = log[-1]["repeated_period"]
        repeats = load(OUT / "main.json")["recipe"]["limits"]["identical"]
        block = log[-period * repeats :]
        series = [
            (r["command"], r["feedback"], r["start_s"], r["end_s"]) for r in block
        ]
        ensure(series[-period:] * repeats == series, "nonidentical cycle")
        detections = [
            x for x in log if x["executed"] and x["command"]["name"] == "detect_blood"
        ]
        last = detections[-1]["feedback"] if detections else {}
        relative = [
            x
            for x in block
            if x["executed"]
            and x["command"]["name"] == "move_relative"
            and x["feedback"].get("error") == "INSUFFICIENT_CLEARANCE"
        ]
        yield dict(
            group=m["group"],
            seed=m["seed"],
            success=m["success"],
            clearance=m["clearance_ratio"],
            last_detection_frame=last.get("frame_id"),
            visible_pixels=last.get("visible_pixels"),
            start_round=block[0]["round"],
            last_round=block[-1]["round"],
            time=block[-1]["end_s"],
            period=period,
            repeats=repeats,
            rejected_relative=len(relative),
            last_dz_mm=1000 * relative[-1]["command"]["arguments"]["delta_m"][2]
            if relative
            else None,
            commands=[x["command"] for x in block[-period:]],
            feedback=[x["feedback"].get("error") for x in block[-period:]],
        )


def exports(dest, units, stats, compare):
    csvfile(dest, "stalled_sequences", list(stalled_sequences(units)))
    data = [x["metrics"] for x in units]
    sealed(dest / "scenes.json", data)
    csvfile(dest, "scenes", [flat(m) for m in data])
    csvfile(
        dest,
        "overview",
        [
            dict(
                group=g,
                n=s["rates"]["success"]["den"],
                **{k: v["num"] for k, v in s["rates"].items()},
                mean_clearance=s["clearance"]["mean"],
                median_clearance=s["clearance"]["median"],
                total_ml=s["initial_ml"],
                removed_ml=s["removed_ml"],
                first_mean_s=s["first_s"]["mean"],
                gpu_peak_gib=s["gpu_peak"],
                verified=s["verified"],
                **{k + "_mean": v["mean"] for k, v in s["performance"]["all"].items()},
            )
            for g, s in stats.items()
        ],
    )
    csvfile(
        dest,
        "rates",
        [
            dict(group=g, metric=k, **d)
            for g, s in stats.items()
            for k, d in s["rates"].items()
        ],
    )
    csvfile(
        dest,
        "efficiency",
        [
            dict(
                group=g,
                subset=p,
                metric=k,
                **v,
                na=""
                if v["n"]
                else "专家无模型推理"
                if g == "visual"
                and k
                in (
                    "model_rounds",
                    "input_tokens",
                    "output_tokens",
                    "inference_s",
                    "latency_s",
                )
                else "无成功场景",
            )
            for g, s in stats.items()
            for p, d in s["performance"].items()
            for k, v in d.items()
        ],
    )
    csvfile(dest, "paired", [p for c in compare.values() for p in c["pairs"]])
    for key in ("pumps", "stale", "protections"):
        items = [
            dict(group=x["metrics"]["group"], seed=x["metrics"]["seed"], **p)
            for x in units
            for p in (x["metrics"][key] if key == "protections" else x[key])
        ]
        sealed(dest / (key + ".json"), items)
        keep = [
            {k: v for k, v in a.items() if k not in ("steps", "window")} for a in items
        ]
        csvfile(dest, key, keep, None if items else ["group", "seed", "round"])
    csvfile(
        dest,
        "replay",
        [dict(group=x["group"], seed=x["seed"], **x["replay"]) for x in data],
    )
    csvfile(
        dest,
        "waits",
        [
            dict(
                group=x["metrics"]["group"],
                seed=x["metrics"]["seed"],
                cycle=p["start"],
                **s,
            )
            for x in units
            for p in x["pumps"]
            for s in p["steps"]
            if s["tool"] == "wait"
        ],
    )


def page(dest, units, results):
    data = [flat(u["metrics"]) for u in units]
    payload = dict(
        **results,
        labels=LABELS,
        examples=select_cases(data),
        scenes=data,
        cycles=[u["pumps"] for u in units],
        timeline=[events(u) for u in units],
    )
    html = (
        (HERE / "viewer.html")
        .read_text()
        .replace("__RESULTS__", compact(payload).replace("<", "\\u003c"))
    )
    textfile(dest / "report.html", html)


def report():
    freeze_metrics()
    units = samples("main")
    debug = samples("debug")
    ensure(len(units) == 100 and len(debug) == 5, "coverage")
    stats = assemble(units)
    compare = paired(units)
    manifest = load(OUT / "main.json")
    results = dict(
        groups=stats,
        paired=compare,
        runtime=runtime(),
        fingerprint=manifest["fingerprint"],
        environment=manifest["recipe"]["system"],
        debug=assemble(debug),
        stage="main",
        probe=load(OUT / "probe/summary.json"),
    )
    sealed(OUT / "debug_results.json", [a["metrics"] for a in debug])
    sealed(OUT / "summary.json", results)
    exports(OUT, units, stats, compare)
    page(OUT, units, results)
    print("Verified", len(units), "rollouts", OUT / "report.html")
