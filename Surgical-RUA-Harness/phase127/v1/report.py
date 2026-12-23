"""Report from first publications. Do not manufacture missing evidence."""
from .contracts import SCHEMA_VERSION
from .offline import copies, read_json, utc


def fmt(n, places=2):
    return "未知" if n is None else f"{n:,.{places}f}"


def pct(n):
    return "未知" if n is None else f"{100*n:.2f}%"


def verdict(value):
    return {True: "通过", False: "未通过", None: "未验证"}[value]


def timing(lines, data):
    n = data["new"]
    span = data["event_span_s"]
    gap = span - n["wall_s"] - n["replay_s"]
    lines += [
        "## 12.5 轨迹计时复核", "",
        f"新运行 {n['count']} 场，历史基线复用 {data['reuse']['count']} 场。"
        f"配对有效 {n['paired_count']} 场。推理 {n['inference_s']/3600:.2f} 小时，"
        f"轨迹墙钟 {n['wall_s']/3600:.2f} 小时。"
        f"轨迹内未拆分部分占 {pct(1-n['inference_ratio'])}。", "",
        "|范围|场|轨迹秒|推理秒|推理占比|未拆分秒|回放秒|中位秒|P95 秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sections = [("全部（含历史）", data["all"]), ("新运行", n), ("复用", data["reuse"])]
    sections += [(k+" 新运行", v) for k, v in data["new_by_model"].items()]
    sections += list(data["by_arm"].items())
    for name, r in sections:
        lines.append(f"|{name}|{r['count']}|{fmt(r['wall_s'])}|{fmt(r['inference_s'])}|"
                     f"{pct(r['inference_ratio'])}|{fmt(r['residual_s'])}|{fmt(r['replay_s'])}|"
                     f"{fmt(r['median_wall_s'])}|{fmt(r['p95_wall_s'])}|")
    lines += [
        "", f"若以主批事件跨度 {fmt(span)} 秒为分母，推理占 {pct(n['inference_s']/span)}，"
        f"轨迹内其余部分占 {pct(n['residual_s']/span)}，回放占 {pct(n['replay_s']/span)}，"
        f"轨迹与回放之外还剩 {fmt(gap)} 秒（{pct(gap/span)}），包括加载、校验、提交等。"
        f"model_ready 报告的加载合计 {fmt(data['model_ready_s'])} 秒。"
        f"仿真时钟另计 {fmt(n['sim_s'])} 秒。", "",
        f"新运行共 {n['rounds']:,} 模型轮、{n['calls']:,} 次工具调用、"
        f"{n['tokens']:,} 个输入 token 和 {n['generated']:,} 个输出 token。"
        "总计、模型、实验组及交叉组的全部指标见 [performance.csv](performance.csv)。",
        "", f"排除场景 {data['excluded']}，非主批事件 {data['ignored_events']}，"
        f"计时异常 {len(data['issues'])}，坏行 {len(data['parse_issues'])}。"
        "以 (model, arm, seed) 对齐路径字符串、上下文、主批事件及计划，核对完成数及冻结指纹。"
        "另以 math.fsum 从副本重算。各项检查与异常见 [performance.json](performance.json)。",
        "", data["quantiles"]+data["missing"], "",
        *["- "+note for note in data["timing_notes"]], "", "### 场景均值与每轮成本", "",
    ]
    r = data["relation"]
    lines += [r["method"], "",
              f"有效样本 {r['n']} 场。输入与推理秒的相关系数为 {fmt(r['input_r'],3)}，"
              f"输出与推理秒为 {fmt(r['output_r'],3)}。{r['limits']}", "",
              "|输入由低到高|场|输入 token/轮|输出 token/轮|推理秒/轮|", "|---|---:|---:|---:|---:|"]
    for i, b in enumerate(r["bands"], 1):
        lines.append(f"|{i}|{b['n']}|{fmt(b['input_per_round'])}|{fmt(b['output_per_round'])}|"
                     f"{fmt(b['inference_s_per_round'],3)}|")
    lines.append("")


def eta(lines, result, snapshots):
    lines += ["## 进度和 ETA", "",
              "固定计划取自 PHASE12_5.md 第 98 行与 phase125/runner.py 第 144–149 行。"
              "两个模型各跑 F、T、FT，每组种子 12444200–12444219。"
              "按时间前缀生成预测，再用 complete 时刻计算实际剩余时间。", "",
              result["method"], "",
              "|进度|截止 Unix 秒|预测秒|实际秒|绝对误差秒|",
              "|---|---:|---:|---:|---:|"]
    for p in result["points"]:
        lines.append(f"|{pct(p['fraction'])}|{fmt(p['as_of_s'],3)}|{fmt(p['predicted_s'])}|"
                     f"{fmt(p['actual_s'])}|{fmt(p['abs_error_s'])}|")
    lines += ["", f"有效预测 {result['valid_predictions']} 个，**MAE {fmt(result['mae_s'])} 秒**。"
              "只有一条主批时间线，四个前缀相互重叠。误差不能外推到新工作负载。", ""]
    usable = [p for p in result["points"] if p["abs_error_s"] is not None]
    if usable:
        worst = max(usable, key=lambda p: p["abs_error_s"])
        direction = "低估" if worst["predicted_s"] < worst["actual_s"] else "高估"
        lines += [f"误差最大的是 {pct(worst['fraction'])} 进度点，{direction} {worst['abs_error_s']/60:.1f} 分钟。"
                  "新组缺少样本时依赖此前组的近期窗口，长短场景分布变化会影响预测。"
                  "适合查看量级，不能承诺交付时刻。", ""]
    for key, item in snapshots.items():
        if item:
            reason = "（" + item["eta_reason"] + "）" if item.get("eta_reason") else ""
            lines.append(f"- {item['origin']}，截止 {item['as_of_s']} 秒。完成 {item['done']}/{item['total']}，"
                         f"其中复用 {item['cached']}，运行 {item['running']}，待处理 {item['pending']}，"
                         f"失败 {item['failed']}，未知 {item['unknown']}。ETA {fmt(item['eta_s'])} 秒{reason}。"
                         f"见 [{key}.json]({key}.json)。")
    lines += ["", "12.6 格式仅依据源码合成。release_after_commit、independent_load、panel_complete "
              "均不能独立证明某场完成。缺少明细时保留未知或下界，只有明确的缓存或提交凭据才补记。"
              "总量未知或有效样本不足时不报 ETA。无尝试号的迟到消息可能无法归属。"
              "本轮没有估算真实 12.6 完成时间。", ""]


def development(lines, timeline, audit):
    if timeline:
        lines += ["## 实际协作时间（UTC）", "",
                  "|子任务|职责|开始|结束|区间秒|", "|---|---|---|---|---:|"]
        for row in timeline["agents"]:
            lines.append(f"|{row['name']}|{row['role']}|{row['start']}|{row['end']}|{row['seconds']:.2f}|")
        lines += ["", f"至少两个子任务重叠 {timeline['overlap_2_s']:.2f} 秒，"
                  f"三个同时重叠 {timeline['overlap_3_s']:.2f} 秒。"
                  f"交接等待 {timeline['wait_s']:.2f} 秒，集成验收 {timeline['integration_s']:.2f} 秒，"
                  f"从首次资源预检到封存验收记录 {timeline['elapsed_s']:.2f} 秒。"
                  "计时包含编写、等待与工具往返，报告命令另计。无同等串行对照，节省时间与加速倍数均未测量。"
                  "详见 [agent_timeline.json](agent_timeline.json)。", "",
                  timeline["handoff"], "", timeline["rework"], ""]
    if audit:
        tests = audit["tests"]
        pre = audit["preflight"]
        lines += ["## 验收与隔离边界", "",
                  f"收尾测试通过 {tests['passed']}，失败 {tests['failed']}，跳过 {tests['skipped']}。"
                  "历次验收命令、耗时、退出码与测试原文见 [commands.log](commands.log) 和 [tests.log](tests.log)。",
                  "", audit["history"], "", "**隔离偏差**　"+audit["deviation"], "",
                  f"集成前可用内存 {pre['mem_available_kib']/1024**2:.2f} GiB，"
                  f"目标盘剩余 {pre['disk_free_bytes']/1024**3:.2f} GiB。"
                  f"验收封存前新增文件 {audit['bytes_at_check']:,} 字节。"
                  "检查范围、输入复核、临时进程与预算见 [isolation.json](isolation.json)。",
                  "", audit["scope"], "",
                  "生成本报告后的输入、目录、哨兵、进程和总量复核见 [delivery.json](delivery.json)。", ""]


def build(run):
    missing = []

    def artifact(name):
        try:
            obj = read_json(run/(name+".json"))
            if obj.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("schema")
            return obj
        except (OSError, ValueError, AttributeError) as exc:
            missing.append(f"{name} 无有效证据（{exc}）")
            return None

    meta = artifact("manifest")
    perf = artifact("performance")
    history_ok = False
    try:
        copies(run)
        history_ok = True
    except (OSError, KeyError, TypeError, ValueError) as exc:
        missing.append(f"副本核对失败（{exc}）")
    test = artifact("eta_backtest")
    queue = artifact("queue_summary")
    snapshots = {k: artifact(k) for k in ("progress_example", "progress_synthetic")}
    timeline = artifact("agent_timeline")
    audit = artifact("isolation")
    statuses = dict(parallel=timeline and timeline["overlap_2_s"] > 0,
                    historical=perf and history_ok and perf["verified"],
                    eta=test and history_ok and not test["parse_issues"] and test["valid_predictions"] == 4,
                    mock_queue=queue and queue["verified"], tests=audit and audit["tests"]["verified"],
                    isolation=audit and audit["compliant"])
    summary = dict(schema_version=SCHEMA_VERSION, run_id=run.name, generated_utc=utc(), statuses=statuses,
                   origin="历史副本、事件前缀预测和模拟分别列出", missing=missing,
                   initial_resources=meta and meta.get("preflight"),
                   historical=perf and perf.get("new"), eta=test, queue=queue,
                   progress={k: v and {i: v.get(i) for i in ("done", "total", "eta_s", "origin")}
                             for k, v in snapshots.items()},
                   tests=audit and audit["tests"], timing=timeline)
    lines = ["# Phase 12.7 离线验收报告", "", f"运行 {run.name} · {summary['generated_utc']}", "",
             "## 结论", "", "|验收项|结果|", "|---|---|"]
    for title, key in [("真实并行开发","parallel"), ("历史计时","historical"),
                       ("ETA 前缀回测","eta"), ("模拟互斥、恢复与缓存","mock_queue"),
                       ("定向测试","tests"), ("全过程隔离","isolation")]:
        lines.append(f"|{title}|{verdict(statuses[key])}|")
    lines.append("")
    if statuses["historical"]:
        n = perf["new"]
        lines += [f"历史新运行的主耗时是模型决策计时段，占轨迹墙钟 **{pct(n['inference_ratio'])}**。"
                  "下一步优先在空闲环境做分段计时对照，确认预填充、解码与其他环节各占多少。", ""]
    if audit and not audit["compliant"]:
        lines += ["首次预检包含了越出白名单的目录遍历，因此隔离项未通过。未启动 GPU 实验，未接入正在运行的流水线。", ""]
    if missing:
        lines.extend(["- "+item for item in missing]+[""])
    if perf and statuses["historical"]:
        timing(lines, perf)
    elif perf:
        lines += ["历史输入或交叉核对有异常。统计未验证，详见 performance.json。", ""]
    if test and history_ok:
        eta(lines, test, snapshots)
    if queue:
        lock = queue["lock"]
        lines += ["## CPU 模拟队列", "",
                  f"真实文件锁仅限 mock_gpu.lock。父进程 {lock['parent_pid']} 持锁时，"
                  f"子进程 {lock['child_pid']} 非阻塞申请被拒 {lock['blocked']}，"
                  f"释放后重新获得 {lock['reacquired']}，子进程退出码 {lock['child_exit']}。"
                  "此证据无法验证生产 GPU 锁或真实吞吐。", "",
                  f"虚拟时钟，按两种可行顺序执行 {queue['order']} 和 {queue['alternate']}。"
                  "比较业务结果，排除顺序、时间和尝试次数。"
                  "写入前和写入中中断恢复时重算，提交后丢失确认则复用。损坏案例有意保留损坏结果。"
                  "详见 [队列摘要](queue_summary.json) 和 [逐次记录](queue_demo/trial/outcomes.json)。", "",
                  "|检查|结果|", "|---|---|"]
        lines.extend(f"|{k}|{verdict(v)}|" for k, v in queue["checks"].items())
        lines.append("")
    development(lines, timeline, audit)
    if statuses["historical"]:
        lines += ["## 空闲环境的候选实验", "",
                  "只做一项时选第 1 项。决策计时覆盖轨迹的大部分成本，场景均值中输出长度与时延高度相关，"
                  "但尚不能确认解码占比。对照应交替运行，保持提示和输入图像一致，"
                  "按输出长度分层报告首 token、每 token、每轮中位与 P95、整场墙钟、动作一致率和任务成功率。"
                  "先量化插桩开销，再决定是否做后两项。", ""] + [
            f"{i}. {item}" for i, item in enumerate(perf["suggestions"], 1)]
    lines += ["", "本次仅做 CPU 离线验证。没有训练、推理、真实回放、生产锁验证或接入。", ""]
    return summary, "\n".join(lines)
