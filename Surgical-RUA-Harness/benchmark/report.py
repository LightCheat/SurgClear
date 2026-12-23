"""Portable offline comparison. All simulator-only data here are post-rollout metrics."""

import json
import os
from pathlib import Path
from urllib.parse import quote

from trajectory_collection.trajectory_schema import dump, rows

FIELDS = [
    ("success", "任务成功率", "%"),
    ("clearance_ratio", "实际清除率均值", "%"),
    ("visible_reduction", "固定视角面积减少率", "%"),
    ("protection", "保护触发率", "%"),
    ("recovery_rate", "保护后恢复运动比例", "%"),
    ("after_protection_success", "触发保护后的任务成功率", "%"),
    ("invalid_rate", "无效工具请求率", "%"),
    ("safety_stop", "执行保护停机率", "%"),
    ("tcp_path_m", "TCP 路程", "m"),
    ("suction_count", "开泵次数", ""),
    ("tool_calls", "执行工具次数", ""),
    ("model_rounds", "模型推理轮数", ""),
    ("sim_seconds", "仿真时间", "s"),
    ("wall_seconds", "实际运行时间", "s"),
    ("tool_wall_s", "模型所调工具耗时", "s"),
    ("inference_s", "模型推理耗时", "s"),
    ("input_tokens", "输入 token", ""),
    ("output_tokens", "输出 token", ""),
    ("cached_tokens", "缓存 token", ""),
]


def fmt(value, unit):
    if value is None:
        return "—"
    return f"{value:.2%}" if unit == "%" else f"{value:,.2f} {unit}".strip()


def write_report(target, meta, cohorts, agg, delta, data):
    dump(target / "details.json", cohorts)
    model = meta["backend"]
    res = agg[model]
    n = res["episodes"]
    columns = ["视觉专家", "Oracle 专家", meta["model"]]
    table = [[label, *[fmt(group[k], unit) for group in agg.values()]] for k, label, unit in FIELDS]
    msg = [
        f"# Zero-shot RUA · {n} 个配对场景",
        "",
        f"使用相同组织和静态积血配置，种子 {cohorts[model][0]['seed']} 至 {cohorts[model][-1]['seed']}。每轮生成最多一次调用，上限 {meta['max_rounds']} 轮。独立成功门槛为实际吸走至少 {meta['threshold']:.0%}，液量守恒、安全撤离且关泵。模型还须在宿主兜底前满足安全条件。",
        "",
        "| 指标 | " + " | ".join(columns) + " |",
        "| --- | ---: | ---: | ---: |",
    ]
    msg += ["| " + " | ".join(row) + " |" for row in table]
    c = res["counts"]
    msg += [
        "",
        "## 配对结果",
        "",
        f"模型与视觉专家共同成功 {delta['both']} 次，只有视觉专家成功 {delta['only_visual']} 次，只有模型成功 {delta['only_model']} 次，均未成功 {delta['neither']} 次。",
        f"模型成功 {res['successes']} 次。模型宣称完成 {res['claimed_complete']} 次，其中 {res['false_completion']} 次没有通过独立评价。",
        "",
        "## 失败分析",
        "",
        f"模型主动观察 {c['saw_rgb']} 个场景，定位到血液 {c['localized']} 个，完成至少一次位姿移动 {c['moved']} 个，开泵期间实际推进时间 {c['pump_advanced']} 个。末次开泵后再次检测的有 {c['reobserved_after_enable']} 个。",
        f"共有 {c['zero_removal']} 个场景实际吸走量为零。{c['absolute_as_relative']} 个场景的相对位移参数与最近定位的绝对三维坐标逐轴相差不足 0.1 mm，标记为疑似坐标混用。",
        "",
        "| 模型反馈代码 | 次数 |",
        "| --- | ---: |",
    ]
    msg += [
        f"| `{key}` | {num} |"
        for key, num in sorted(res["error_counts"].items(), key=lambda x: -x[1])
    ]
    msg += [
        "",
        "## 口径与限制",
        "",
        "- 表中时间、次数、距离和 token 为每回合均值。推理耗时含本机服务排队与通信。实际时间含工具执行、记录及推理，不含模型启动和回放。仿真时钟只随运动和等待推进。",
        "- 保护事件从第一次运动保护触发开始计，同一段重复拒绝合并。随后成功执行一次有耗时的普通位姿移动或相对移动视为恢复，不计撤离、专家返回观测位、宿主兜底或状态查询。另列触发保护的场景中最终成功的比例。",
        "- 无效请求指名称、参数、帧号或检测前置条件错误，除以工具请求数。模型格式错误另记。低层的安全拒绝计入已执行工具。宿主保护动作单列，不算模型主动调用。",
        "- 固定视角面积以相同相机和初始机械臂姿态下的可见真值掩码评价。原始血量只用于独立评价。首批场景用于开发和配对验证，不作为独立泛化测试。",
        "- 模型未训练或更新权重。每个回合重新开始，不提供专家示例或 Oracle 状态。并行推理和缓存会影响实际时间以及数值复现。",
    ]
    (target / "report.md").write_text("\n".join(msg) + "\n", encoding="utf8")
    traces = []
    for e in cohorts[model]:
        events = []
        for row in rows(data / e["episode_id"] / "interactions.jsonl"):
            events.append(
                {
                    k: row[k]
                    for k in (
                        "round",
                        "tool_call",
                        "latency_s",
                        "usage",
                        "feedback",
                        "finish",
                        "images",
                        "output",
                        "executed",
                    )
                    if k in row
                }
            )
        traces.append(events)
    payload = dict(
        meta=meta,
        summary=agg,
        delta=delta,
        cohorts=cohorts,
        traces=traces,
        root=quote(os.path.relpath(data, target)),
        columns=columns,
        table=table,
    )
    template = Path(__file__).with_name("comparison.html")
    if template.is_file():
        text = json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c")
        (target / "index.html").write_text(
            template.read_text(encoding="utf8").replace("__DATA__", text), encoding="utf8"
        )
