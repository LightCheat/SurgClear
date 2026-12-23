"""Evidence-based smoke gate, cost estimate and final local report."""

import argparse
import statistics as st
from pathlib import Path

from .v0_audit import audit, records, require
from .v0_data import HOME, KINDS, ROOT, config, dump, load
from .v0_store import free

TITLES = dict(
    zip(KINDS, ["正常操作", "三维空间推理", "失败恢复", "视觉复查", "任务终止"], strict=True)
)


def projection(dest):
    cfg = config("sft_v0")
    summary = load(dest / "summary.json")
    visits = summary["visits"]
    val = records(dest, "validation")
    saves = records(dest, "checkpoints")
    checks = summary["epochs"][0]["generated"]
    split = load(dest.parent / "preflight.json")["splits"]
    per = -(-split["train"]["n"] // cfg["accumulate"])
    total = per * cfg["epochs"]
    events = range(1, total + 1)
    evaluations = sum(
        split["validation"]["n"] if t % per == 0 else len(KINDS) * cfg["intermediate_per_kind"]
        for t in events
        if t % per == 0 or t % cfg["eval_steps"] == 0
    )
    writes = sum(1 for t in events if t == 1 or t % per == 0 or t % cfg["save_steps"] == 0)
    timing = dict(
        train=summary["train_s"] / visits * split["train"]["n"] * cfg["epochs"],
        validation=summary["eval_s"] / sum(x["scores"]["all"]["n"] for x in val) * evaluations,
        checkpoint=st.mean(x["seconds"] for x in saves) * writes,
        generation=summary["generation_s"]
        / checks
        * len(KINDS)
        * cfg["generation_per_kind"]
        * cfg["epochs"],
    )
    return dict(
        seconds=timing,
        total_h=sum(timing.values()) / 3600,
        steps=total,
        validation_visits=evaluations,
        checkpoint_writes=writes,
    )


def smoke(run):
    dest = run / "sft_smoke"
    result = audit(dest)
    summary = load(dest / "summary.json")
    e = summary["epochs"][0]
    val = records(dest, "validation")
    checkpoints = records(dest, "checkpoints")
    visits = summary["visits"]
    micro = [x for s in records(dest, "steps") for x in s["micro"]]
    estimate = projection(dest)
    cost = estimate["seconds"]
    disk = free(dest)
    largest = max(c["bytes"] for c in checkpoints) / 2**30
    # Four rolling directories including an in-progress save, three epochs,
    # Best, Final and up to two prior Best versions. Full state size is an upper proxy.
    require(disk > config("sft_v0")["disk_reserve_gib"] + largest * 11, "not enough disk for V0")
    restart = next(x for x in result["resume"] if x["step"] == 50)
    text = f"""# Phase 12.4.1 试训练验收

通过自动检查。独立试训练完成 {summary["step"]} 次优化器更新，共 {visits} 个微批次、{summary["labels"]:,} 个有效监督 token。无未解决的训练异常，历史错误日志 {len(result["errors"])} 条。质量检查不设准确率门槛。

## 数据与更新

- 从 sft_v2 训练集无放回抽取，逐条核验实际顺序、图像数、掩码边界和损失分母。各类用量为 {"、".join(f"{v} {e["counts"][k]}" for k, v in TITLES.items())}。
- 上下文长度 {min(x["tokens"] for x in micro)} 至 {max(x["tokens"] for x in micro)}，平均 {summary["tokens"] / visits:.1f}。无图、单图、双图分别 {", ".join(str(sum(x["images"] == n for x in micro)) for n in range(3))} 条。
- 初始单步 Loss {result["first_loss"]:.6f}，最后一步 {result["last_loss"]:.6f}。前十步及后十步按监督 token 加权分别为 {result["first10"]:.6f}、{result["last10"]:.6f}。
- 两次固定 25 条子集验证在第 50、100 步的 Loss 分别为 {val[0]["scores"]["all"]["loss"]:.6f}、{val[1]["scores"]["all"]["loss"]:.6f}。五类共生成 {e["generated"]} 条，{e["valid_generated"]} 条通过格式和参数校验。详见 [实际输出](../examples/epoch_1.json)。
- 裁剪前全局梯度范数在 {result["norm_min"]:.6f} 到 {result["norm_max"]:.6f} 之间，逐步排除非有限值。LoRA 指纹在首次更新后发生变化，视觉、融合及其他基座参数保持冻结。
- 第 50 步保存后退出子进程，在 PID {restart["pid"]} 验证适配器和优化器指纹、调度器、随机数状态和进度。第 51 步继续使用学习率 {restart["lr"]:.9g}，核对全部 800 个样本无遗漏或重复。

## 资源和耗时

| 指标 | 实测值 |
|---|---:|
| 训练更新用时 | {summary["train_s"]:.1f} s |
| 试训练累计时间 | {summary["elapsed_s"]:.1f} s |
| 每微批次均值 | {st.mean(x["duration_s"] for x in micro):.3f} s |
| 每次优化器更新均值 | {summary["train_s"] / summary["step"]:.3f} s |
| 训练吞吐 | {visits / summary["train_s"]:.3f} 条/s，{summary["tokens"] / summary["train_s"]:.1f} 输入 token/s |
| GPU 峰值分配 / 保留 | {summary["peak_allocated"]:.3f} / {summary["peak_reserved"]:.3f} GiB |
| 更新边界平均利用率 / 最高温度 | {result["mean_utilization"]:.1f}% / {result["temp_max"]} ℃ |
| 最大检查点 / 剩余空间 | {largest:.3f} / {disk:.1f} GiB |

按本机试训练吞吐线性外推，正式 3 轮合计约 **{estimate["total_h"]:.2f} 小时**。训练约 {cost["train"] / 3600:.2f} 小时，验证 {estimate["validation_visits"]:,} 条次约 {cost["validation"] / 3600:.2f} 小时，保存 {estimate["checkpoint_writes"]} 次完整检查点约 {cost["checkpoint"]:.1f} 秒，生成 75 条约 {cost["generation"] / 60:.1f} 分钟。未计模型加载、额外适配器副本、独立推理和中断时间。实际速度会随输入长度、生成长度、GPU 负载和温度变化。

[逐步日志](../metrics/steps.jsonl) · [验证统计](../metrics/validation.jsonl) · [恢复证据](../metrics/resume.jsonl) · [掩码抽查](../../mask_examples.json) · [配置](../config.json)

正式阶段将释放试训练进程，使用新进程和原始基座从第 0 步开始，重新初始化适配器、优化器和调度器。两阶段输出分开保存。
"""
    (dest / "reports/smoke.md").write_text(text)
    dump(dest / "reports/estimate.json", estimate)
    dump(dest / "pass.json", dict(passed=True, checks=result, projection=estimate))
    print(text, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("mode", choices=["smoke", "live", "final"])
    args = p.parse_args()
    run = args.run.resolve() if args.run.is_dir() else HOME / args.run
    require(run.parent == HOME and run.is_dir(), "unknown experiment")
    if args.mode == "smoke":
        smoke(run)
    elif args.mode == "live":
        from .v0_plots import plots

        for name in ["sft_smoke", "sft_v0"]:
            if (run / name / "metrics/steps.jsonl").exists():
                plots(run / name)
    else:
        final(run)


def epoch_table(epochs):
    table = ["| 指标 | Epoch 1 | Epoch 2 | Epoch 3 |", "|---|---:|---:|---:|"]

    def row(label, fn):
        table.append("| " + label + " | " + " | ".join(fn(e) for e in epochs) + " |")

    row("训练 Loss", lambda e: f"{e['loss']:.6f}")
    for k, title in {"all": "全量验证", **TITLES}.items():
        row(title + " Loss", lambda e, k=k: f"{e['validation']['scores'][k]['loss']:.6f}")
    row("训练访问次数", lambda e: f"{e['visits']:,}")
    row("有效监督 token", lambda e: f"{e['labels']:,}")
    row("分配峰值 GiB", lambda e: f"{e['peak_allocated']:.3f}")
    row("保留峰值 GiB", lambda e: f"{e['peak_reserved']:.3f}")
    row("更新用时 h", lambda e: f"{e['train_s'] / 3600:.3f}")
    row(
        "含验证、生成和保存适配器 h",
        lambda e: f"{(e['end_elapsed_s'] - e['start_elapsed_s']) / 3600:.3f}",
    )
    row("生成格式与参数合法", lambda e: f"{e['valid_generated']}/{e['generated']}")
    return "\n".join(table)


def generation_table(cases):
    table = [
        "| 抽查类别 | 数量 | 原始格式合法 | Best 格式合法 | 原始选择正确 | Best 选择正确 | 原始参数符合 | Best 参数符合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, title in {**TITLES, "all": "合计"}.items():
        subset = [x for x in cases if x["kind"] == k or k == "all"]
        counts = [
            str(sum(x[m][f] for x in subset))
            for f in ("valid", "tool_correct", "arguments_close")
            for m in ("original", "best")
        ]
        table.append(f"| {title} | {len(subset)} | " + " | ".join(counts) + " |")
    return "\n".join(table)


def final(run):
    from .v0_gallery import gallery
    from .v0_plots import plots

    dest = run / "sft_v0"
    result = audit(dest)
    cfg = load(dest / "config.json")
    m = load(dest / "model.json")
    s = load(dest / "summary.json")
    e = s["epochs"]
    pre = load(run / "preflight.json")
    v = pre["splits"]["validation"]
    smoke_dir = run / "sft_smoke"
    gate = load(smoke_dir / "pass.json")
    checks = gate["checks"]
    trial = load(smoke_dir / "summary.json")
    starts = records(dest, "starts")
    require(
        starts[0]["step"] == starts[0]["optimizer_states"] == starts[0]["scheduler_step"] == 0
        and starts[0]["adapter_initial_sha256"]
        == load(smoke_dir / "model.json")["adapter_initial_sha256"],
        "no clean formal start",
    )
    comparison = load(dest / "examples/comparison.json")
    cases = comparison["cases"]
    fixed = load(dest / "examples/epoch_1.json")
    require(
        comparison["best"] == s["best"]
        and comparison["logits_max_abs_delta"] > 0
        and [x["id"] for x in cases] == [x["id"] for x in fixed]
        and comparison["pid"] not in [x["pid"] for x in starts],
        "paired independent inference",
    )
    gallery(dest, comparison, TITLES)
    for folder in [smoke_dir, dest]:
        plots(folder)
    out = run.relative_to(ROOT).as_posix()
    prefix = out + "/sft_v0"
    figures = "\n\n".join(
        f"![{name}]({prefix}/reports/curves/{f.stem}.png)"
        for f in sorted((dest / "reports/curves").glob("*.png"))
        for name in [f.stem]
    )
    best = s["best"]
    signs = [
        f"{idx}→{idx + 1}"
        for idx, (a, b) in enumerate(zip(e, e[1:], strict=False), 1)
        if b["loss"] < a["loss"]
        and b["validation"]["scores"]["all"]["loss"] > a["validation"]["scores"]["all"]["loss"]
    ]
    trend = (
        "第 " + "、".join(signs) + " 轮间训练损失下降、全量验证损失上升，有过拟合迹象。"
        if signs
        else "三个轮末检查点间未发现训练损失下降同时全量验证损失上升的情况。"
    )
    counts = "\n".join(
        f"| {title} | {e[0]['counts'][k]} | {e[1]['counts'][k]} | {e[2]['counts'][k]} | {v['counts'][k]} | {e[0]['validation']['scores'][k]['labels']:,} |"
        for k, title in TITLES.items()
    )
    run_time = load(dest / "status.json")["time"] - starts[0]["time"]
    saved = records(dest, "checkpoints")
    disk = free(dest)
    dump(
        dest / "reports/verified.json", dict(**result, remaining_gib=disk, training_wall_s=run_time)
    )
    text = f"""# Phase 12.4 · Qwen3-VL-8B-Instruct 监督微调

本次本地实验为 `{run.name}`，完成试训练与正式 SFT-V0，停在 Phase 12.4.2。按全部验证样本的监督 token 加权损失选择 Best，来自第 **{best["epoch"]}** 轮、第 **{best["step"]}** 步，Loss **{best["full_validation"]:.6f}**。未合并适配器。没有进行完整离线决策评估、仿真闭环、独立测试或新一轮采样。

## 训练条件

- {m["gpu"]}，PyTorch {m["torch"]}，CUDA 运行时 {m["cuda"]}，Transformers {m["transformers"]}，PEFT {m["peft"]}，bitsandbytes {m["bitsandbytes"]}。
- 本地基座 `{cfg["model"]}`，版本 `{cfg["revision"]}`。总参数 {m["total"]:,}，参与更新的适配器参数 {m["trainable"]:,}，占 {m["percent"]:.4f}%。
- 仅 36 层语言模型的 {", ".join(cfg["targets"])} 共 252 个线性层注入 LoRA。基座、视觉与融合层冻结，使用 NF4 双重量化、BF16 计算及 FP32 适配器。前向使用 SDPA，梯度检查点开启，训练关闭 KV Cache 和拼接。实际范围见[全部模块清单]({prefix}/modules.json)及[量化和梯度信息]({prefix}/model.json)。
- 秩 {cfg["lora_rank"]}，Alpha {cfg["lora_alpha"]}，Dropout {cfg["lora_dropout"]}，无偏置更新。{cfg["optimizer"]}，学习率 {cfg["learning_rate"]}，余弦衰减，预热 165 步，权重衰减 {cfg["weight_decay"]}，全局范数裁剪 {cfg["max_grad_norm"]}，种子 {cfg["seed"]}。训练及验证微批量均为 1，累积 8。每轮 1,099 个完整组加末组 3 条，按组内有效标签总数归一化。
- [全量核验]({out}/preflight.json)覆盖 sft_v2 的 80 个训练场景与 20 个验证场景、557 张图。最长 {pre["splits"]["train"]["max_length"]} / {cfg["max_length"]} token。仅监督当前 Assistant 决策及结束标记，保留历史但屏蔽其损失，未截断。[每类抽查五条的原始对话与掩码]({out}/mask_examples.json)。
- 每轮独立洗牌，按自然分布取样。每 250 步使用单独固定分层子集，每类 25 条。每轮末完整验证 {v["n"]:,} 条、{v["labels"]:,} 个有效标签。全量和子集分别存储，选择权重时仅使用全量结果。

## 试训练

[独立验收报告]({out}/sft_smoke/reports/smoke.md)记录 {checks["steps"]} 次更新。初末单步 Loss 为 {checks["first_loss"]:.6f}、{checks["last_loss"]:.6f}，实测 {trial["visits"] / trial["train_s"]:.3f} 条/s，峰值分配和保留为 {trial["peak_allocated"]:.3f} / {trial["peak_reserved"]:.3f} GiB。第 50 步退出并在新进程验证优化器、适配器、调度和随机状态后继续，100 步顺序检查通过，LoRA 确实发生变化。试训练外推耗时 {gate["projection"]["total_h"]:.2f} 小时。

正式训练使用另一进程重新加载原始基座、按相同种子初始化 LoRA，初始指纹一致，优化器状态为空，调度器从 0 开始。详见[进程初始化证据]({prefix}/metrics/starts.jsonl)。

## 正式训练

{epoch_table(e)}

| 类别 | 训练第 1 轮 | 第 2 轮 | 第 3 轮 | 每次全量验证 | 验证监督 token |
|---|---:|---:|---:|---:|---:|
{counts}

- 实际更新 {s["step"]:,} 次，访问 {s["visits"]:,} 条，合计 {s["tokens"]:,} 个输入 token，{s["labels"]:,} 个有效监督 token。更新用时 {s["train_s"] / 3600:.3f} 小时，平均 {s["visits"] / s["train_s"]:.3f} 条/s、{s["tokens"] / s["train_s"]:.1f} 输入 token/s。
- 验证 {s["eval_s"] / 3600:.3f} 小时，轮末生成 {s["generation_s"] / 60:.2f} 分钟，完整检查点写入及校验 {sum(r["seconds"] for r in saved):.1f} 秒。训练进程累计 {s["elapsed_s"] / 3600:.3f} 小时，初次初始化结束至训练完成的墙钟时间 {run_time / 3600:.3f} 小时，后者包括中断间隔。独立推理另计。
- GPU 峰值分配 {s["peak_allocated"]:.3f} GiB，峰值保留 {s["peak_reserved"]:.3f} GiB。更新边界温度最高 {result["temp_max"]} ℃，平均利用率 {result["mean_utilization"]:.1f}%。报告生成时剩余磁盘 {disk:.1f} GiB。
- 有效日志未发现非有限损失或梯度，裁剪前范数 {result["norm_min"]:.5f} 至 {result["norm_max"]:.5f}。正式训练恢复 {len(result["resume"])} 次，记录异常 {len(result["errors"])} 条。[恢复与异常明细及核验]({prefix}/reports/verified.json)。
- {trend}三次测量不能证明独立场景泛化能力。

## Best 独立推理

在 PID {comparison["pid"]} 中先用本地原始权重以相同 NF4 配置生成，再加载 Best。逐张量核对 504 个适配器张量。固定图文输入的首个预测位置，logits 最大绝对差 {comparison["logits_max_abs_delta"]:.6f}。25 组输出中 {comparison["changed"]} 组生成 token 发生改变。

{generation_table(cases)}

[打开 25 组完整图文对照]({prefix}/examples/comparison.html) · [原始生成及逐条判定]({prefix}/examples/comparison.json)

每类各 5 组，使用同一批验证前缀、图像与贪心解码。专家答案仅供事后对比。参数符合要求工具一致，位置或相对位移误差不超过 1 mm，四元数允许反号且欧氏距离不超过 0.01，时长误差至多 0.02 秒，速度与强度误差至多 0.001，其他字段精确匹配。结束判断只比较状态。生成结果未在机器人上执行，格式和数值匹配不能证明可达性、安全性或闭环成功率。

## 交付文件与复现

- [试训练配置](training/sft/configs/sft_smoke.yaml) · [正式配置](training/sft/configs/sft_v0.yaml) · [解析后配置]({prefix}/config.json) · [采样顺序]({prefix}/plan.json)
- [启动脚本](training/sft/launch.sh) · [状态查询](training/sft/status.py) · [运行和恢复说明](training/sft/RUN_V0.md)
- [Epoch 1]({prefix}/epoch_1/) · [Epoch 2]({prefix}/epoch_2/) · [Epoch 3]({prefix}/epoch_3/) · [Best]({prefix}/best/) · [Final]({prefix}/final/) · [最新完整状态]({prefix}/latest.json)
- [试训练日志]({out}/sft_smoke.log) · [正式训练日志]({out}/sft_v0.log) · [逐步数据]({prefix}/metrics/steps.jsonl) · [分项验证]({prefix}/metrics/validation.jsonl) · [独立推理日志]({out}/comparison.log)
- 在子工程目录执行 `./training/sft/board.sh {run.name} 6006` 查看本地 TensorBoard。仅未完成的实验可用 `./training/sft/launch.sh {run.name} --resume latest` 恢复。

现已具备 Phase 12.4.3 离线评估的模型、加载方式及数据基础。Phase 12.4.4 有可加载的适配器和既有仿真环境，仍需把适配器接入多轮策略后端，验证工具解析、观测同步及安全退出，再开始闭环评估。

## 训练曲线

{figures}
"""
    document = ROOT / "PHASE12_4.md"
    if document.exists() and f"`{run.name}`" not in document.read_text():
        document = ROOT / f"PHASE12_4_{run.name}.md"
    temp = document.with_suffix(".md.tmp")
    temp.write_text(text)
    temp.replace(document)
    print(document, flush=True)


if __name__ == "__main__":
    main()
