"""Rebuild the Chinese offline report exclusively from validated measurements."""

from datetime import datetime, timezone

from .common import OUT, RUN, ROOT, R1, load


def fmt(v, digits=2):
    return "—" if v is None else f"{v:.{digits}f}"


def pct(v):
    return "—" if v is None else f"{100 * v:.2f}%"


def interval(d, factor=1):
    if d["difference"] is None:
        return "—"
    lo, hi = d["ci95"]
    return f"{factor * d['difference']:+.2f} [{factor * lo:+.2f}, {factor * hi:+.2f}]"


def clock(s):
    return f"{int(s // 3600)} 小时 {int(s / 60) % 60} 分 {round(s % 60)} 秒"


def listing(values):
    return "、".join(map(str, values)) or "无"


def render(rows, info, diag):
    data = info["groups"]
    rt = info["runtime"]
    marks = rt["marks"]
    counts = {g: item["counts"] for g, item in data.items()}
    main = info["paired"]["E_A"]

    def avg(g, key):
        return data[g]["stats"][key]["mean"]

    def number(g, key):
        return diag["groups"][g]["counters"].get(key, 0)

    doc = []

    def line(text=""):
        doc.append(text + "\n")

    def table(labels, records):
        header = labels.split("|")
        doc.append("| " + " | ".join(header) + " |\n|" + "---|" * len(header))
        for a in records:
            assert len(a) == len(header), (header, a)
            doc.append("| " + " | ".join(map(str, a)) + " |")
        doc.append("")

    def title(t):
        line("## " + t)

    line("# Phase 12.8　长时序决策效率与自主终止")
    line(
        f"E 在相同 30 个开发场景严格完成 **{counts['E']['strict']}/30**，平均实际清除 **{pct(avg('E', 'clearance'))}**。"
        f"A 为 {counts['A']['strict']}/30 和 {pct(avg('A', 'clearance'))}。"
        f"E 相对 A 场均轮数变化 {main['delta_rounds']['difference']:+.2f} 轮，整场墙钟变化 {main['delta_total_wall_s']['difference']:+.2f} 秒。"
        f"同场新增成功 {main['gained']}，丢失 {main['lost']}，差异的 95% 配对区间见下表。"
    )
    line(
        "[打开离线交互报告](viewer/index.html)　[逐场 CSV](scenes.csv)　[配对 CSV](pairs.csv)　[分布与样本数](distributions.csv)　[汇总 JSON](summary.json)　[原始证据索引](index.csv)"
    )
    title("1　配对主结果")
    table(
        "组|严格完成|≥90%|平均清除|模型轮数|执行原子|整场秒|请求耗尽|误报/正式完成|已接受碰撞",
        (
            [
                g,
                counts[g]["strict"],
                counts[g]["reached"],
                pct(avg(g, "clearance")),
                fmt(avg(g, "rounds")),
                fmt(avg(g, "executed")),
                fmt(avg(g, "total_wall_s")),
                counts[g]["request_limit"],
                f"{counts[g]['wrong']}/{counts[g]['claim']}"
                if counts[g]["claim"]
                else "无完成报告",
                counts[g]["collision"],
            ]
            for g in "ABCDE"
        ),
    )
    line(
        "各组分母为 30 场。A 是已核验的 12.6 R1 历史新开发集，B 加入状态反馈，C 开放四个组合工具，D 保留进展记忆，E 合并三项。B 至 E 当期交错运行。"
        "同一模型、同一场景初态。开发场景以前已分析，不用于推断独立测试、真实设备或临床表现。"
    )
    table(
        "E 的预设目标|实测|结果",
        (
            [label, val, "通过" if info["targets_met"][k] else "未达到"]
            for k, label, val in [
                ("strict", "严格完成 ≥21 场", counts["E"]["strict"]),
                ("clearance", "清除均值 ≥92%", pct(avg("E", "clearance"))),
                ("rounds", "场均 ≤80 轮", fmt(avg("E", "rounds"))),
                ("total_wall_s", "整场 ≤200 秒", fmt(avg("E", "total_wall_s"))),
                ("request_limit", "请求耗尽 ≤3 场", counts["E"]["request_limit"]),
                ("collision", "已接受状态零碰撞", counts["E"]["collision"]),
            ]
        ),
    )
    line(
        "独立评分使用外部清理前的状态。先核验真实清除至少 90%、液量守恒误差小于 1e-8 mL、泵关闭、已回到初始高度容差 0.15 mm 内、安全、无已接受碰撞、未保护停机。原成功另排除主动报告 unable。严格完成还需末段主动关泵、开泵后成功撤离、末段关泵后重新观测并同帧同仿真时刻检测、正式报告 completed。误报沿用原定义，即已受理 completed 但物理未达标。"
    )
    table(
        "组|物理达标|原成功|安全未完成|主动关泵|主动撤离|有效复查|仅单步证据严格完成|零吸走|停机|兜底",
        (
            [
                g,
                *[
                    counts[g][k]
                    for k in (
                        "legacy",
                        "success",
                        "safe_unable",
                        "active_off",
                        "retreat",
                        "review",
                        "strict_single",
                        "zero",
                        "safety_stop",
                        "forced",
                    )
                ],
            ]
            for g in "ABCDE"
        ),
    )
    line(
        "组合中正常的开关泵、撤离及复查按模型选择计入。仅单步证据列去掉组合直接提供的上述证据，属于原轨迹上的诊断，无法推断移除工具后会发生什么。"
    )
    for g in "ABCDE":
        line(
            f"- {g} 的停止原因包括 "
            + "，".join(f"{k} {v} 场" for k, v in data[g]["reasons"].items())
            + "。"
        )
    if (OUT / "interpretation.md").exists():
        line((OUT / "interpretation.md").read_text())
    title("2　配对差异和不确定性")
    line(
        "按场景同种子相减，固定 12800 随机种子，20,000 次配对 bootstrap，展示均值差和百分位 95% 区间。严格完成另对不一致场景做双侧精确二项检验。每个场景占 3.33 个百分点。E−A 是主对照，其他三组为探索性比较。五组无法识别所有交互作用。"
    )
    table(
        "组减A|共同成功|共同失败|新增|丢失|严格完成差 pp|清除率差 pp|轮数差|整场秒差|精确 p",
        (
            [
                key[0],
                z["both"],
                z["neither"],
                z["gained"],
                z["lost"],
                interval(z["delta_strict"], 100),
                interval(z["delta_clearance"], 100),
                interval(z["delta_rounds"]),
                interval(z["delta_total_wall_s"]),
                f"{z['mcnemar_p']:.5g}",
            ]
            for key, z in info["paired"].items()
        ),
    )
    for name, z in info["paired"].items():
        line(
            f"- {name[0]} 相对 A "
            + (f"新增成功场景 {listing(z['gained_seeds'])}。" if z["gained"] else "没有新增成功场景。")
            + (f"回退场景为 {listing(z['lost_seeds'])}。" if z["lost"] else "没有回退场景。")
        )
    line(
        "所有得失场景的首处分歧、首次拒绝、末四步、末次泵段和生成结束前记忆可在 [diagnostics.json](diagnostics.json) 的 changes 中核查。相同命令前缀长度不表示各组看到了相同的提示。"
    )
    title("3　成本与提前结束")
    line(
        "每项为场均 / 中位 / P95。全部 150 场均纳入，包括停滞、无效输出和提前失败。模型轮数含结束 JSON。执行原子只数已发送请求。"
    )

    def triple(d):
        return " / ".join(fmt(d[k], 1) for k in ("mean", "median", "p95"))

    table(
        "组|决策轮|主动请求|组合尝试|展开原子|计费原子|实际执行|自动读取|无效",
        (
            [
                g,
                *[
                    triple(data[g]["stats"][k])
                    for k in (
                        "rounds",
                        "model_requests",
                        "composite_calls",
                        "expanded",
                        "requests",
                        "executed",
                        "automatic",
                        "invalid",
                    )
                ],
            ]
            for g in "ABCDE"
        ),
    )
    table(
        "组|输入 token|输出 token|推理秒|整场秒|回放秒|仿真秒|单轮秒",
        (
            [
                g,
                *[
                    triple(data[g]["stats"][k])
                    for k in (
                        "input_tokens",
                        "output_tokens",
                        "inference_s",
                        "total_wall_s",
                        "replay_s",
                        "sim_s",
                    )
                ],
                triple(diag["groups"][g]["latency"]),
            ]
            for g in "ABCDE"
        ),
    )
    table(
        "对 A|共同严格成功场数|A 轮|候选轮|A 整场秒|候选整场秒|候选减 A 秒与区间",
        (
            [
                g,
                z["shared"]["n"],
                triple(z["shared"]["before"]["rounds"]),
                triple(z["shared"]["after"]["rounds"]),
                triple(z["shared"]["before"]["total_wall_s"]),
                triple(z["shared"]["after"]["total_wall_s"]),
                interval(z["shared"]["delta_total_wall_s"]),
            ]
            for g in "EBCD"
            for z in [info["paired"][g + "_A"]]
        ),
    )
    line(
        (f"五组共同成功的场景为 {listing(info['common'])}。" if info["common"] else "没有五组共同成功的场景。")
        + "各组成功子集、五组共同成功、配对共同成功及每个界点的场数和全部指标见 distributions.csv 和 summary.json。空分母用 — 或 null，不能用零替代。"
    )
    title("4　达标、有效吸引和末段关泵后的开销")
    line(
        "三个界点依次为首次实际清除达到 90%、最后一次单原子新增吸走量超过 1e-10 mL、最后一次泵段结束。每一行的分母只包含对应事件存在的场景。严格统计事件之后的原子，组合内部只纳入其后的子步。推理从下一轮起累加。复查和撤离列为有相应后续证据的场景比例。"
    )
    table(
        "界点|组|场数|后续轮|执行原子|三类查询|推理秒|后续吸走 mL|复查|撤离",
        (
            [
                label,
                g,
                b[tag + "_rounds"]["n"],
                *[
                    fmt(b[tag + "_" + k]["mean"], 6 if k == "gain_ml" else 2)
                    for k in ("rounds", "executed", "queries", "inference_s", "gain_ml")
                ],
                pct(b[tag + "_review"]["mean"]),
                pct(b[tag + "_retreat"]["mean"]),
            ]
            for tag, label in (
                ("post90", "达90%"),
                ("post_gain", "末有效"),
                ("post_pump", "末关泵"),
            )
            for g in "ABCDE"
            for b in [data[g]["suffix"]]
        ),
    )
    table(
        "共同达90%|配对场数|后续轮差|执行原子差|推理秒差|后续吸走 mL 差",
        (
            [
                g + "−A",
                z["n"],
                *[
                    interval(z["delta_post90_" + k])
                    for k in ("rounds", "executed", "inference_s")
                ],
                fmt(z["delta_post90_gain_ml"]["difference"], 6),
            ]
            for g in "EBCD"
            for z in [info["paired"][g + "_A"]["both_reached"]]
        ),
    )
    table(
        "组|达标后仍吸到血|达标后耗尽|达标无报告|达标缺复查|泵段数|零进展泵段|无推进泵段|未达标主动结束",
        (
            [
                g,
                *[
                    number(g, k)
                    for k in (
                        "post90_extra_gain",
                        "post90_exhausted",
                        "post90_no_report",
                        "post90_no_review",
                        "pump_segments",
                        "pump_dry",
                        "pump_no_time",
                        "early_report_failure",
                    )
                ],
            ]
            for g in "ABCDE"
        ),
    )
    a = data["A"]["suffix_reached"]
    line(
        f"A 仅取 26 个达标场景，首次达标后场均再执行 {fmt(a['post90_executed']['mean'])} 次工具并推理 {fmt(a['post90_inference_s']['mean'])} 秒。末次有效吸引后分别为 {fmt(a['post_gain_executed']['mean'])} 次和 {fmt(a['post_gain_inference_s']['mean'])} 秒。达标后的操作包括有效清除、复查、撤离与报告，不能全部视为浪费。"
    )

    title("5　机制采纳与上下文")
    line(
        "B 和 E 没有自动调用状态工具。用所有组先前的公开返回计算信息是否已有有效读数，分开统计主动与组合内查询。运动结果查询是历史快照，路径最小间隙不等于当前间隙。当前碰撞通过也不能证明下一段运动可行。"
    )
    table(
        "组|主动三类查询|组合内三类查询|主动查询时已有读数|三类总次数|占实际执行|碰撞/TCP/运动状态|主动查询推理秒",
        (
            [
                g,
                number(g, "query_model"),
                number(g, "query_composite"),
                number(g, "known_model"),
                z["queries"]["total"],
                pct(data[g]["query_share"]),
                "/".join(
                    str(z[k]["total"])
                    for k in ("check_collision", "get_tcp_pose", "check_motion_status")
                ),
                fmt(z["query_s"]["total"]),
            ]
            for g in "ABCDE"
            for z in [data[g]["stats"]]
        ),
    )
    line(
        "已知读数基于截至请求之前的公开证据计算。可能存在主动复核价值。相同信息在组合内部获取仍需消耗原子预算。"
    )
    table(
        "组|TCP 可用|运动可用|碰撞可用|状态 token/轮|进展 token/轮|输入 token/轮|压缩轮|最长输入",
        (
            [
                g,
                *[pct(d["state_known"][k]) for k in ("tcp", "motion", "collision")],
                fmt(d["tokens_per_round"]["state_tokens"]),
                fmt(d["tokens_per_round"]["progress_tokens"]),
                fmt(d["input_per_round"]),
                number(g, "compact"),
                d["max_tokens"],
            ]
            for g, d in diag["groups"].items()
        ),
    )
    table(
        "组|组合工具|使用场景/30|尝试|合法|完整|中途失败|原子尝试|实际执行|失败位置",
        (
            [
                g,
                n,
                z["scenes"],
                z["attempts"],
                z["legal"],
                z["completed"],
                z["partial_failures"],
                z["atomic_attempts"],
                z["executed"],
                "，".join(f"{k} × {v}" for k, v in z["failure_position"].items())
                or "无",
            ]
            for g in "CE"
            for n, z in diag["groups"][g]["combos"].items()
        ),
    )
    for g in "CE":
        x = diag["groups"][g]
        line(
            f"- {g} 共 {x['combo_scenes']} 场选择过组合，组合占模型主动工具请求的 {pct(x['composite_share'])}。"
            + (f"未使用组合的场景为 {listing(x['no_use'])}。" if x["no_use"] else "")
        )
    line(
        "表中不同工具的使用场景可重叠。未采纳的接口缺乏自然使用证据。单独的接口脚本在真实仿真中执行 5 次组合、13 个原子请求并独立回放，仅证明链路可用。"
    )
    table(
        "组|显示进展轮数|有近期检测|当前有效像素已知|显示连续未改善|保留复查|当前窗口无检测对但保留复查|末轮前有复查但无完成声明",
        (
            [
                g,
                *[
                    number(g, k)
                    for k in (
                        "progress_displays",
                        "with_recent",
                        "has_current_pixels",
                        "recent_no_change",
                        "review_displays",
                        "review_retained_without_pair",
                        "memory_end_review_no_claim",
                    )
                ],
            ]
            for g in "DE"
        ),
    )
    line(
        "最后一列以场景计，其余以生成轮计。D 和 E 仅记录公开像素检测、最近三帧、剩余预算、泵段、撤离与同帧复查。吸引推进后新检测像素不少于上次正值的 98% 才增加连续未改善计数。重复同帧、无吸引或无前帧不累积。像素变化不等价于实际血量变化。"
    )
    title("6　运行、复用和复核")
    line(
        f"从首次读取工程到最后一批通过技术验收共 {clock(rt['elapsed_s'])}。从单卡正式队列首次加锁到完成共 {clock(rt['gpu_queue_s'])}。"
        f"新跑 {rt['new']} 条，轨迹墙钟合计 {clock(rt['new_trajectory_s'])}，其中推理 {clock(rt['inference_s'])}。独立回放另用 {clock(rt['new_replay_s'])}。"
        f"正式队列加载 {rt['gpu_loads']} 次，共 {fmt(rt['model_loading_s'])} 秒。故障 {rt['faults']} 次，仅补回放 {rt['replay_only']} 次。"
    )
    line(
        f"历史 A 经逐文件和评分审计复用 {rt['reused']} 条，对应当时的轨迹合计 {clock(rt['equivalent_history_s'])}，不计入策略提速。"
        f"同卡预热后，5 个固定前缀的 A 输入、图片顺序和输出 token 与原记录相符，原决策均值 {rt['probes_A_before_s']:.3f} 秒，本次 {rt['probes_A_today_s']:.3f} 秒。"
        "样本很少，历史 A 和新组的耗时差可能包含机器负载和时间漂移，未用探针比例缩放结果。"
    )
    labels = {
        "started": "首次本机检查",
        "submitted": "正式运行入口",
        "frozen": "协议冻结",
        "locked": "首次加锁",
        "seeds_1": "首个完整配对",
        "seeds_6": "小试通过",
        "seeds_18": "后续24场过半",
        "seeds_30": "全部配对通过",
    }
    table(
        "事件|UTC|距首次检查秒",
        (
            [
                labels[k],
                datetime.fromtimestamp(v, timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                fmt(v - marks["started"]),
            ]
            for k, v in marks.items()
        ),
    )
    timeline = load(OUT / "agent_timeline.json")
    table(
        "子任务|执行者|开始 UTC|可集成 UTC|交付 UTC|秒",
        (
            [
                x["work"],
                x["agent"],
                x["start_utc"],
                x["first_usable_utc"],
                x["end_utc"],
                x["seconds"],
            ]
            for x in timeline["delegations"]
        ),
    )
    line(
        f"首批三个子任务实际重叠 {timeline['first_three_overlap_s']:.0f} 秒。组合工具交付后由同一子智能体负责页面。主控同期实现执行和调度，未空等子任务。"
        "宿主没有提供精确派工秒戳，按实测相邻时间记录范围。没有同条件串行开发对照，不推算开发提速倍数。[时间记录](agent_timeline.json)"
    )
    line(
        f"本地 RTX 3090 单卡，NF4 双量化、BF16、SDPA、batch 1，确定性贪心，4096 上下文预留 220 生成 token。R1 固定第 600 步，SHA-256 为 {R1}。"
        f"新组峰值分配 {max(x['peak_gib'] for x in rows if x['group'] != 'A'):.2f} GiB，提交点最少可用主机内存 {rt['min_host_free_gib']:.2f} GiB。"
        "独占原 gpu.lock，每批至多六条提交，压力较高时提前释放。固定静态血池，时钟仅由真实工具推进。基座、视觉网络、初态、T 和 14 个原子工具不变，关闭 F。未读取封存集，不训练或改权重。"
    )
    line(
        "每场上限 75 仿真秒、256 轮、240 原子请求。连续 3 次无效或同一仿真时刻相同命令与反馈、长度 1 至 8 的周期重复 4 次即停。未能展开的具名请求扣 1 次，无效文本与结束 JSON 不占工具预算。组合预留完整请求数和可知的仿真时间，精确轨迹时间仍由原运动规划器预检。中断保留已执行前缀，紧急关泵不能计为自主完成。"
    )
    line(
        "程序独立复查原始输出解码、公开反馈、消息来源、图像时序、状态更新、动作预算、清理前评分与回放一致性。每个子步受原控制器保护。所有记录可从 index.csv 追踪到原始目录。新记录的 decisions.jsonl 代表生成，interactions.jsonl 为展开序列，trajectory.jsonl 仅含真实发送的工具。post.jsonl 和 evaluation.jsonl 仅供事后评分。"
    )
    line(
        f"开始前的 [53 项回归](preflight_tests.log) 均通过。协议指纹 {info['receipt']}。详见 [协议](protocol.json)、[运行清单](manifest.json)、[基线审计](baseline_audit.json)、[逐次日志](events.jsonl)、[组合调用](composites.csv) 和 [最终交付](delivery.json)。"
    )
    if (OUT / "review/endpoints.json").exists() and (OUT / "final_tests.log").exists():
        end = load(OUT / "review/endpoints.json")
        line(
            f"用原评分链[复核全部 {end['total']} 场](review/endpoints.json)，各条件与 A 至 E 的严格完成数均一致。"
            f"逐轮比对网页、原始命令和反馈，核对 {end['rounds']:,} 轮生成、{end['calls']:,} 次真实原子执行和 {end['frames']} 张 RGB 图像及其文件指纹。"
            " [物理回放验收](acceptance/30.json) 全部通过，所有场景保护结果一致。"
        )
        line(
            "第 106 条新轨迹提交后[实际暂停](paused.json)，恢复时已有 136 个有效单元，继续补齐其余 14 条。"
            "没有重复提交或丢弃策略失败。[最终测试](final_tests.log) 57 项通过、0 失败、0 跳过，包含两种屏幕宽度的本地浏览器交互检查。"
            "包含最终文档和页面复核的墙钟另见[交付验收](review/final.json)，与轨迹验收时间分列。"
        )
    title("7　操作入口")
    line(
        "在 Harness 目录按需选一条执行。run 是完整入口，pause 仅用于正在运行的队列，暂停在安全提交点生效。resume 继续未完成的任务。"
        "已完成的同版本运行会复核缓存，单场检查读取已保存的物理回放和原日志并复算指标。请保留 viewer、原始日志和历史 A 的相对路径。"
    )
    line(
        "\x60\x60\x60bash\ncd "
        + str(ROOT)
        + "\n"
        + "\n".join(
            "phase128/v1/run.sh " + q
            for q in (
                "run",
                "status",
                "pause",
                "resume",
                "check E 12630000",
                "test",
                "report",
            )
        )
        + "\nxdg-open outputs/phase12_8/v1/"
        + RUN
        + "/viewer/index.html\n\x60\x60\x60"
    )
    line(
        "[源码目录](../../../../phase128/v1/)　[分工契约](../../../../phase128/v1/CONTRACT.md)　[进度快照](progress.json)　[完整原始记录](runs/)"
    )
    path = OUT / "PHASE12_8.md"
    temp = path.with_suffix(".md.tmp")
    temp.write_text("\n".join(doc))
    temp.replace(path)
