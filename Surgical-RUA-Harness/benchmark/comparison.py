"""Paired evaluation. Only this module joins public traces and outcome labels across groups."""

import csv
from collections import Counter
from statistics import mean

from trajectory_collection.trajectory_schema import dump, load

from .audit import check
from .failure_analysis import analyze
from .scenes import ORACLE, VISUAL, paired


def group_row(root, name, scenario, group):
    folder = root / name
    if load(folder / "scenario.yaml") != scenario:
        raise ValueError(f"{name} 场景不一致")
    m = load(folder / "metrics.json")
    extra = analyze(folder)
    if not group.startswith("expert"):
        check(folder)
    if not group.startswith("expert") and m["reason"] == "backend_error":
        raise ValueError(f"{name} 后端异常，请重跑")
    return dict(
        episode_id=name,
        group=group,
        seed=scenario["seed"],
        pools=len(scenario["pools"]),
        **{
            k: m.get(k)
            for k in [
                "success",
                "clearance_ratio",
                "visible_reduction",
                "sim_seconds",
                "wall_seconds",
                "suction_count",
                "tcp_path_m",
                "min_clearance_m",
                "reason",
                "model_rounds",
                "inference_s",
                "tool_wall_s",
                "input_tokens",
                "output_tokens",
                "cached_tokens",
                "invalid_rate",
                "autonomous_safe_end",
                "error_counts",
            ]
        },
        tool_calls=m.get("model_tool_calls", m["tool_calls"]),
        invalid_calls=m.get("invalid_calls", 0),
        attempts=m.get("model_tool_calls", m["tool_calls"]) + m.get("invalid_calls", 0),
        safety_stop=m["reason"] == "safety_stop",
        watchdog=bool(m.get("watchdog_calls")),
        protection=bool(extra["protection_incidents"]),
        incidents=extra["protection_incidents"],
        recovered=extra["recovered_incidents"],
        zero_removal=m["removed_ml"] < 1e-8,
        removed_ml=m["removed_ml"],
        claimed_complete=m.get("claimed_complete"),
        false_completion=m.get("false_completion"),
        **{
            k: extra[k]
            for k in (
                "absolute_as_relative",
                "saw_rgb",
                "localized",
                "moved",
                "pump_advanced",
                "reobserved_after_enable",
            )
        },
        failed_tools=extra["execution_errors"],
    )


def summary(group):
    def avg(field):
        vals = [e[field] for e in group if e.get(field) is not None]
        return mean(vals) if vals else None

    def total(field):
        return sum(e[field] for e in group)

    def ratio(x, y):
        return x / y if y else None

    errors = Counter()
    for item in group:
        errors.update(
            item["error_counts"] if item["error_counts"] is not None else item["failed_tools"]
        )
    return dict(
        episodes=len(group),
        successes=total("success"),
        incidents=total("incidents"),
        recovered=total("recovered"),
        claimed_complete=sum(e["claimed_complete"] is True for e in group),
        false_completion=sum(e["false_completion"] is True for e in group),
        after_protection_success=ratio(
            sum(e["protection"] and e["success"] for e in group), total("protection")
        ),
        counts={
            k: total(k)
            for k in (
                "saw_rgb",
                "localized",
                "moved",
                "pump_advanced",
                "reobserved_after_enable",
                "absolute_as_relative",
                "zero_removal",
            )
        },
        total_input_tokens=sum(e["input_tokens"] or 0 for e in group),
        total_output_tokens=sum(e["output_tokens"] or 0 for e in group),
        recovery_rate=ratio(total("recovered"), total("incidents")),
        invalid_rate=ratio(total("invalid_calls"), total("attempts")),
        reasons=dict(Counter(i["reason"] for i in group)),
        error_counts=dict(errors),
        **{
            k: avg(k)
            for k in (
                "success",
                "clearance_ratio",
                "visible_reduction",
                "protection",
                "safety_stop",
                "suction_count",
                "tcp_path_m",
                "tool_calls",
                "model_rounds",
                "sim_seconds",
                "wall_seconds",
                "inference_s",
                "tool_wall_s",
                "input_tokens",
                "output_tokens",
                "cached_tokens",
                "autonomous_safe_end",
                "watchdog",
            )
        },
    )


def report(data, out, count):
    paired_cases = paired(count)
    meta = load(data / "run.json")["recipe"]["config"]
    label = meta["backend"]
    folders = {"expert_visual": VISUAL, "expert_oracle": ORACLE, label: data}
    cohorts = {
        g: [group_row(root, name, scene, g) for name, scene in paired_cases]
        for g, root in folders.items()
    }
    agg = {g: summary(lst) for g, lst in cohorts.items()}
    diff = Counter(
        (int(a["success"]), int(b["success"]))
        for a, b in zip(cohorts["expert_visual"], cohorts[label], strict=True)
    )
    delta = dict(both=diff[1, 1], only_visual=diff[1, 0], only_model=diff[0, 1], neither=diff[0, 0])
    target = out / f"{label}_{count}"
    target.mkdir(exist_ok=True, parents=True)
    dump(target / "summary.json", dict(groups=agg, paired=delta, config=meta))
    with (target / "paired.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(cohorts[label][0]))
        writer.writeheader()
        for cases in zip(*cohorts.values(), strict=True):
            writer.writerows(cases)
    print(label, count, agg[label]["success"], agg[label]["reasons"], flush=True)
    from .report import write_report

    write_report(target, meta, cohorts, agg, delta, data)
