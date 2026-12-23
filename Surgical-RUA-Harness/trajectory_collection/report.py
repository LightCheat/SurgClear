"""Measured cohort statistics. Keep evaluator-only outcomes outside the training file."""

import csv
from collections import Counter
from statistics import mean

from .audit import audit
from .trajectory_schema import dump, load
from .viewer import build_viewer


def summarize(entries):
    if not entries:
        raise ValueError("没有已完成的回合")

    def average(key):
        values = [e[key] for e in entries if e[key] is not None]
        return mean(values) if values else None

    def flag(name):
        return sum(e["flags"].get(name, 0) > 0 for e in entries)

    def error(*names):
        return sum(any(e["failures"].get(k) for k in names) for e in entries)

    return dict(
        count=len(entries),
        successes=sum(e["success"] for e in entries),
        eligible=sum(e["eligible"] for e in entries),
        safety_stops=sum(e["reason"] == "safety_stop" for e in entries),
        stop_reasons=dict(Counter(e["reason"] for e in entries)),
        exclusion_counts=dict(Counter(r for e in entries for r in e["exclusions"])),
        preflight_episodes=flag("preflight"),
        execution_episodes=flag("execution"),
        clearance_episodes=error("clearance_limit"),
        unreachable_episodes=error(
            "ik_unreachable", "workspace_limit", "joint_limit", "tilt_limit"
        ),
        collision_rejections=error("collision"),
        live_contacts=flag("live_contact"),
        initial_ml=sum(e["initial_ml"] for e in entries),
        removed_ml=sum(e["removed_ml"] for e in entries),
        visible_evaluable=sum(e["visible_reduction"] is not None for e in entries),
        **{
            k: average(k)
            for k in (
                "success",
                "clearance_ratio",
                "visible_reduction",
                "unet_reduction",
                "sim_seconds",
                "wall_seconds",
                "suction_count",
                "tool_calls",
                "tcp_path_m",
                "protection",
                "visual_clear",
                "safe_finish",
            )
        },
        eligible_rate=average("eligible"),
        successful_sim_seconds=mean(e["sim_seconds"] for e in entries if e["success"])
        if any(e["success"] for e in entries)
        else None,
    )


def report(root, output):
    verification = audit(root)
    entries = load(root / "dataset_index.json")["episodes"]
    run = load(root / "run.json")
    if len(entries) != run["count"]:
        raise ValueError("数据集尚未收集完整")
    output.mkdir(parents=True, exist_ok=True)
    cohorts = {}
    for e in entries:
        pool_count = len(load(root / e["episode_id"] / "scenario.yaml")["pools"])
        e["pools"] = pool_count
        cohorts.setdefault(pool_count, []).append(e)
    groups = {k: summarize(items) for k, items in sorted(cohorts.items())}
    result = summarize(entries)
    dump(
        output / "summary.json",
        dict(overall=result, by_pool_count=groups, integrity=verification, run=run),
    )
    columns = [
        "episode_id",
        "seed",
        "expert",
        "pools",
        "reason",
        "success",
        "eligible",
        "initial_ml",
        "removed_ml",
        "remaining_ml",
        "clearance_ratio",
        "visible_reduction",
        "unet_reduction",
        "sim_seconds",
        "wall_seconds",
        "suction_count",
        "tool_calls",
        "tcp_path_m",
        "min_clearance_m",
        "protection",
        "safe_finish",
        "hidden_oracle_target",
    ]
    with (output / "episodes.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)
    r = result

    def pct(x):
        return f"{x:.2%}" if x is not None else "无可评估帧"

    lines = [
        "# 静态积血仿真实验",
        "",
        f"共 {r['count']} 个独立种子，范围 {run['seed']} 至 {run['seed'] + r['count'] - 1}。"
        f"专家为 `{run['expert']}`，目标选择为 `{run['policy']['selector']}`，吸引策略为 `{run['policy']['strategy']}`。",
        "积血按原模型流动，任务期间不新增血液。"
        if run["settings"]["transport"]
        else "积血固定在组织表面，任务期间不再出血或横向流动。",
        "",
        f"独立评价器要求实际吸走初始体积的 {pct(run['settings']['threshold'])} 或更多、液量守恒、泵已关闭、已撤离且无执行保护或实际接触。操作次数耗尽或视觉定位失败单独归类，已达体积与安全门槛的回合仍计入物理成功。",
        "",
        "| 指标 | 结果 |",
        "| --- | --- |",
        f"| 任务成功率 | {r['successes']} / {r['count']}，{pct(r['success'])} |",
        f"| 连续视觉确认 | {r['stop_reasons'].get('visually_clear', 0)} 个回合 |",
        f"| 每回合实际清除率均值 | {pct(r['clearance_ratio'])} |",
        f"| 全批吸走量 / 初始量 | {r['removed_ml']:.4f} / {r['initial_ml']:.4f} mL |",
        f"| 固定视角可见面积平均减少率 | {pct(r['visible_reduction'])}，{r['visible_evaluable']} 个有效场景 |",
        f"| U-Net 可见像素平均减少率 | {pct(r['unet_reduction'])} |",
        f"| 仿真耗时 / 实际耗时均值 | {r['sim_seconds']:.2f} / {r['wall_seconds']:.2f} s |",
        f"| 平均吸引次数 / 工具调用次数 | {r['suction_count']:.2f} / {r['tool_calls']:.2f} |",
        f"| 平均 TCP 累计运动距离 | {r['tcp_path_m']:.3f} m |",
        f"| 保护触发率 | {pct(r['protection'])} |",
        f"| 预检拒绝 / 执行保护 | {r['preflight_episodes']} / {r['execution_episodes']} 个回合 |",
        f"| 碰撞拦截 / 间隙不足 / 工作空间或逆解失败 | {r['collision_rejections']} / {r['clearance_episodes']} / {r['unreachable_episodes']} 个回合 |",
        f"| 已接受状态发生接触 | {r['live_contacts']} 个回合 |",
        f"| 可导出示范 | {r['eligible']} / {r['count']}，{pct(r['eligible_rate'])} |",
        "",
        "固定视角指标取相同机械臂初始姿态下的仿真可见掩码。U-Net 指标取专家首末次观测。两者都按每轮面积变化比例求平均，分母为零的回合单独排除。实际耗时含推理和写盘，按进程内单回合计时，不含模型加载和离线回放。保护分类可重叠。",
        "",
        "## 按初始积血点数分组",
        "",
        "| 点数 | 回合 | 成功率 | 清除率均值 | 可导出 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for k, g in groups.items():
        lines.append(
            f"| {k} | {g['count']} | {pct(g['success'])} | {pct(g['clearance_ratio'])} | {g['eligible']} |"
        )
    lines += ["", "## 终止原因", "", "| 终止代码 | 回合数 |", "| --- | --- |"]
    lines += [f"| `{k}` | {v} |" for k, v in sorted(r["stop_reasons"].items())]
    lines += [
        "",
        f"已检查 {verification['calls']} 次调用，覆盖 {len(verification['tool_counts'])} 种工具。有效示范还要求视觉连续确认、存在可见目标和实际吸引动作、无保护触发，且来自视觉专家。所有失败回合保留在原始数据中。",
        "",
        "本次评估仅适用于当前仿真、组织和相机设置。结果不能用于真实器械安全性判断。",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    build_viewer(root, output, entries, result, run["settings"]["threshold"])
    return r
