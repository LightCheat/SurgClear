"""Derive all aggregate figures from the versioned on-disk runs."""

import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from trajectory_collection.trajectory_schema import dump, load

from .safety import DATA, EX, OUT, ROOT
from .view import NAMES, TYPES, show


def size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024**2


def summarize():
    accepted = sorted((EX / "accepted").glob("episode_??????"))
    rejected = sorted((EX / "rejected").glob("episode_??????"))
    population = accepted + rejected
    if len(accepted) != 100:
        raise ValueError("quota")
    data = [load(f / "quality.json") for f in accepted]
    metrics = [load(f / "metrics.json") for f in population]
    excluded = [load(f / "quality.json") for f in rejected]
    branches = [load(p) for p in sorted((EX / "branches").glob("*/*/verified.json"))]
    if len(branches) != len(load(EX / "manifests/recovery.json")) or not all(
        b["verified"] for b in branches
    ):
        raise ValueError("branch verification")
    if not all(q["passed"] for q in data) or any(q["passed"] for q in excluded):
        raise ValueError("promotion")
    metrics2 = metrics[:100]

    def summary(values):
        return dict(
            mean=float(np.mean(values)),
            min=float(min(values)),
            p05=float(np.percentile(values, 5)),
            median=float(np.median(values)),
            p95=float(np.percentile(values, 95)),
            max=float(max(values)),
            sum=float(sum(values)),
        )

    pilot = load(EX / "reports/pilot.json")
    jobs = load(EX / "manifests/jobs.json")
    first = [load(p / "replay.json") for p in population if (p / "replay.json").exists()]
    audit = load(EX / "reports/independent.json")
    if not len(audit["episodes"]) == 100 or not all(i["ok"] for i in audit["episodes"]):
        raise ValueError("independent validation")
    dist = [load(p / "safety.json") for p in population]
    routine = Counter()
    incidents = Counter()
    allrisk = load(OUT / "risk_attribution.json")
    for i, events in enumerate(dist):
        for e in events["events"]:
            incidents[e["kind"]] += 1
            if i < 100:
                routine[e["kind"]] += 1
    if routine or any(
        m["protection"] or m["pump_on"] or not m["safe_finish"] or not m["visual_clear"]
        for m in metrics2
    ):
        raise ValueError("unsafe acceptance")
    test_log = (OUT / "tests.log").read_text()
    passed = re.findall(r"Ran (\d+) tests in .*?s\n\nOK(?:\n|$)", test_log)
    if not passed or not all(r["passed"] for r in load(OUT / "fixtures.json")):
        raise ValueError("missing regression results")
    return dict(
        tests=int(passed[-1]),
        geometry_cases=len(load(OUT / "fixtures.json")),
        validation_batches=len(load(OUT / "validation.json")["layout_cases"]),
        predicted=sum(e["phase"] == "preflight" for e in allrisk),
        extra_margin=sum(
            e["phase"] == "preflight" and e["matched"] and e["witness"]["grid_gap_m"] > 0.001
            for e in allrisk
        ),
        attempts=len(population),
        accepted=len(data),
        ratio=len(data) / len(population),
        baseline=sum(m["success"] for m in metrics),
        category=Counter(q["category"] for q in data),
        rejections=Counter(e for q in excluded for e in q["exclusions"]),
        stop=Counter(m["reason"] for m in metrics[100:]),
        rejected_by_category=Counter(q["category"] for q in excluded),
        pilot=dict(
            n=len(pilot["entries"]),
            passed=sum(p["passed"] for p in pilot["entries"]),
            elapsed=pilot["end"] - pilot["start"],
            average_size_mb=float(np.mean([p["bytes"] for p in pilot["entries"]])) / 1024**2,
            average_s=float(np.mean([p["seconds"] for p in pilot["entries"]])),
            verified=sum(p["verification"]["verified"] for p in pilot["entries"]),
        ),
        wall_s=jobs["end"] - pilot["start"],
        collect_s=sum(m["collection_s"] for m in metrics),
        complete_s=audit["completed"] - pilot["start"],
        first_replay=len(first),
        first_verified=sum(e["verified"] for e in first),
        second_replay=len(audit["episodes"]),
        second_s=sum(e["seconds"] for e in audit["episodes"]),
        normal_summary={
            field: summary([q[field] for q in data])
            for field in (
                "ratio",
                "gap",
                "sweep",
                "sim_s",
                "path",
                "calls",
                "collection_s",
                "states",
                "mass_error",
            )
        },
        normal_events=routine,
        all_events=incidents,
        intercepted=len(allrisk),
        attributed=sum(e["matched"] for e in allrisk),
        guard_episodes=sum(m["protection"] for m in metrics),
        sensor_states=sum(e["states"] for e in dist),
        all_first_replay_calls=sum(e["calls"] for e in first),
        branch_types=Counter(b["kind"] for b in branches),
        branch_labels=sum(len(b["labels"]) for b in branches),
        branch_replays=len(branches),
        branch_min=min(b["sweep"] for b in branches),
        branch_states=sum(b["states"] for b in branches),
        available_gib=shutil.disk_usage(ROOT).free / 1024**3,
        storage_mib={
            str(p.relative_to(ROOT)): size(p)
            for p in [EX, EX / "accepted", EX / "rejected", EX / "branches", DATA, OUT]
        },
    )


def table(header, rows):
    lines = [
        "| " + " | ".join(map(str, vals)) + " |" for vals in [header, ["---"] * len(header), *rows]
    ]
    return "\n".join(lines)


def run():
    show()
    s = summarize()
    dump(OUT / "results.json", s)
    pilot = s["pilot"]
    r = load(DATA / "dataset_report.json")
    v = r["verified"]
    b = s["normal_summary"]
    split = load(DATA / "split_manifest.json")
    tests = load(OUT / "fixtures.json")
    branches = s["branch_types"]
    by_kind = table(
        ["场景", "候选", "合格", "训练", "验证"],
        [
            [
                n,
                s["category"][k] + s["rejected_by_category"].get(k, 0),
                s["category"][k],
                *[
                    sum(e["category"] == k and e["split"] == part for e in split["episodes"])
                    for part in ("train", "validation")
                ],
            ]
            for k, n in NAMES.items()
        ],
    )
    reason = dict(
        clearance_below_95="泵吸清除率低于 95%",
        baseline_failed="原成功口径未通过",
        end_declaration="未作出视觉完成判断",
        premature="提前宣告清理完成",
        unsafe_end="终态不安全或未回位",
        protection="保护触发",
        safety_event="监测到保护或接触事件",
        forecast="预检拦截",
        no_recheck="未通过复查或连续清晰要求",
        ineffective_suction="单次吸走量不足或停留过久",
        timeout="操作或时间预算耗尽",
        excess_path="路径过长",
        excess_intakes="吸引次数过多",
        revisit="近距离重复访问",
        oscillation="往复振荡",
        no_progress="多次视觉无改善",
        pool_geometry="初始连通区数量不符",
        home="未达到实际回位精度",
        rollback="执行回滚",
        substep_gap="回滚或时钟不一致",
        replay="重放终态或保护检查不通过",
        distance_unresolved="未取得足够精确的距离区间",
        near_duplicate="相近位置或重复调用轨迹",
    )
    discarded = table(
        ["排除原因", "候选条数"], [[reason.get(k, k), n] for k, n in s["rejections"].items()]
    )
    five = []
    for k, name in TYPES.items():
        t, z = r["counts"]["train"][k], r["counts"]["validation"][k]
        five.append([name, t, z, t + z, f"{(t + z) / r['samples']:.2%}", f"{r['mix'][k]:.0%}"])
    five.append(
        [
            "合计",
            sum(r["counts"]["train"].values()),
            sum(r["counts"]["validation"].values()),
            r["samples"],
            "100%",
            "100%",
        ]
    )
    figures = table(["数据类型", "训练集", "验证集", "合计", "占比", "建议采样"], five)
    fixtures = table(
        ["独立测试", "预期", "实测", "通过"],
        [[t["name"], t["expected"], t["actual"], "是" if t["passed"] else "否"] for t in tests],
    )
    parts = load(OUT / "examples.json")
    examples = []
    for k, name in TYPES.items():
        row = parts[k]
        msg = row["messages"][-1]
        answer = msg["tool_calls"][0]["function"] if "tool_calls" in msg else msg["content"]
        pics = [
            i["image"]
            for m in row["messages"]
            if isinstance(m["content"], list)
            for i in m["content"]
            if i["type"] == "image"
        ]
        previous = [m["name"] for m in row["messages"] if m["role"] == "tool"]
        examples.append(
            f"#### [{name}](outputs/sft_v2/examples.html#{k})\n\n{row['episode']}，步骤 {row['step']}，{row['layout']['tokens']} token。近期工具依次为 {' → '.join(previous)}。\n\n"
            + " ".join(f"[观测图 {i + 1}](sft_dataset/sft_v2/{p})" for i, p in enumerate(pics))
            + "\n\n监督目标为 `"
            + (answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False))
            + "`。"
        )

    report = (Path(__file__).parent / "report_template.md").read_text()
    templates = dict(
        stats=s, pilot=pilot, results=b, data=r, verify=v, split=split, branches=branches
    )
    for tag, text in dict(
        fixtures=fixtures,
        by_kind=by_kind,
        discarded=discarded,
        figures=figures,
        examples="\n\n".join(examples),
    ).items():
        report = report.replace("<<" + tag + ">>", text)

    def replace(match):
        route, _, fmt = match[1].partition(":")
        value = templates
        for field in route.split("."):
            value = value[int(field)] if isinstance(value, list) else value[field]
        return (
            format(value, fmt)
            if not isinstance(value, dict)
            else json.dumps(value, ensure_ascii=False)
        )

    report = re.sub(r"\[\[([^\]]+)\]\]", replace, report)
    (ROOT / "PHASE12_R.md").write_text(report, encoding="utf8")
    print(s["attempts"], s["ratio"], s["normal_summary"]["ratio"], s["available_gib"])


if __name__ == "__main__":
    run()
