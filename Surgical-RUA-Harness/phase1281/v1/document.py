"""Chinese offline report. All case descriptions are derived from measured events."""

from .common import OUT, RUN, ROOT, load


def list_ids(v):
    return "、".join(map(str, v)) or "无"


def num(v, scale=1):
    return "—" if v is None else f"{v * scale:.2f}"


def ci(x, scale=1):
    return (
        "—"
        if not x["n"]
        else f"{x['difference'] * scale:+.2f} [{x['ci95'][0] * scale:+.2f}, {x['ci95'][1] * scale:+.2f}]"
    )


def clock(v):
    h, r = divmod(round(v), 3600)
    m, s = divmod(r, 60)
    return f"{h} 小时 {m} 分 {s} 秒"


def render(s, analysis):
    doc = []
    l = doc.append

    def t(headers, rows):
        parts = headers.split("|")

        def row(v):
            return "| " + " | ".join(str(x).replace("|", "／") for x in v) + " |"

        l("\n".join([row(parts), row(["---"] * len(parts))] + [row(v) for v in rows]))

    win = s["selection"]["winner"]
    rec = s["recommendation"]
    hist = s["history"]
    a = s["summary"]
    l("# Phase 12.8.1　运动被拒之后的自主决策")
    l(
        f"建议后续语言指令实验以 **{rec}** 为主配置。A 是最简基线，D 是进展记忆对照。{('历史分支入围配置为 ' + win) if win else '历史筛选没有入围配置'}。本阶段到静态积血闭环复验为止。"
    )
    l(
        "[离线交互报告](viewer/index.html) · [协议](protocol.json) · [触发清单](triggers.csv) · [筛选](selection.json) · [逐场配对](pairs.csv) · [完整统计](summary.json) · [原始记录索引](index.csv)"
    )
    l("## 1　两个不同的评估问题")
    l(
        "同状态接管只评估原 D 已触发的 16 场。新场的每个配置从头生成，全体 12 场进入分母。历史 14 条未触发成功场景只核验输入等价性。"
    )
    for stage, title in [("branch", "旧场接管"), ("fresh", "全新初态")]:
        l("### " + title)
        t(
            "组|严格完成|平均清除|达90%|物理达标|原成功|主动关泵|撤离|复查|误报/受理完成|缺证完成",
            (
                [
                    g,
                    f"{r['counts']['strict']}/{r['n']}",
                    num(r["clearance"]["mean"], 100) + "%",
                    *[
                        r["counts"][k]
                        for k in (
                            "reached",
                            "legacy",
                            "success",
                            "active_off",
                            "retreat",
                            "review",
                        )
                    ],
                    f"{r['counts']['wrong']}/{r['counts']['claim']}"
                    if r["counts"]["claim"]
                    else "—",
                    r["counts"]["evidence_gap"],
                ]
                for g, r in a[stage].items()
            ),
        )
        t(
            "组|安全退出|过早退出|零吸走|请求耗尽|循环终止|保护停机|强制接管|紧急动作|碰撞|触发场数",
            (
                [
                    g,
                    *[
                        r["counts"][k]
                        for k in (
                            "safe_unable",
                            "early_unable",
                            "zero",
                            "request_limit",
                            "repeated",
                            "safety_stop",
                            "forced",
                            "emergency",
                            "collision",
                        )
                    ],
                    r["triggers"],
                ]
                for g, r in a[stage].items()
            ),
        )
        t(
            "组差|共同完成|共同未完成|新增|丢失|严格差 pp|清除差 pp|平均轮差|轮差中位|精确 p",
            (
                [
                    k,
                    x["both"],
                    x["neither"],
                    x["gained"],
                    x["lost"],
                    ci(x["delta_strict"], 100),
                    ci(x["delta_clearance"], 100),
                    ci(x["delta_rounds"]),
                    ci(x["delta_median_rounds"]),
                    f"{x['mcnemar_p']:.5g}",
                ]
                for k, x in s["comparisons"][stage].items()
            ),
        )
        for k, x in s["comparisons"][stage].items():
            l(
                f"- {k}　新增成功 {list_ids(x['gained_seeds'])}。丢失成功 {list_ids(x['lost_seeds'])}。"
            )
    l(
        "差值按组名左减右。区间用种子为单位配对重采样 20,000 次，随机种子 1281。中位数为逐对差的中位数。严格完成另做双侧精确 McNemar 检验。没有分母时显示 —。样本少，阈值来自已分析的历史开发数据，存在多重探索。结果不能证明稳定优势或临床效果。"
    )
    l("## 2　按预先冻结的条件筛选")
    l(
        "历史资格要求 16 场技术验收通过，至少挽回 2/9、保留 6/7、净增至少 1 场，平均清除率最多下降 2 个百分点。禁止误报、缺证完成、已接受碰撞和新增保护停机或接管。合格后依次比较完成数、耗尽数、后缀总轮数，平局优先 D1。"
    )
    for g, z in s["selection"]["criteria"].items():
        x = z["paired"]
        failed = [name for name, yes in z["gates"].items() if not yes]
        l(
            f"- **{g}** 挽回 {x['gained']}/9，保留 {x['both']}/7，净增 {x['net']:+d}。未过项为 {list_ids(failed)}。新增停机或接管种子为 {list_ids(z['additional_stops'])}。"
        )
    l(
        "新场去掉历史挽回数和保留数要求。D 对 A 过线后可取代 A。入围配置须对 D 过线，若 D 未过线则还须对 A 过线。net 表示严格完成净增，claims 表示声明合规，safe 表示安全约束，clearance 表示清除保持，rescue 和 retain 表示救回与保留。"
    )
    for k, v in s["gates"].items():
        failed = [name for name, yes in v["gates"].items() if not yes]
        l(
            f"- {k}　"
            + (
                "通过本次工程筛查。"
                if not failed
                else "未过项为 " + list_ids(failed) + "。"
            )
            + f"新增保护或接管场景为 {list_ids(v['additional_stops'])}。"
        )
    l("## 3　恢复有效吸引，还是在清除充分后收尾")
    l(
        "以第 k 轮执行结束、首次显示新增信息之前的真实清除率分层。所有真实血量及达标时刻仅供离线评分。"
    )
    t(
        "接管时|原 D|组|场数|恢复运动|新增吸走|平均新增 mL|增益 pp|原缺高度|恢复高度|重开泵|再次齐证|严格完成|耗尽|循环",
        (
            [
                "≥90%" if x["at90"] else "<90%",
                "成功" if x["original_strict"] else "失败",
                x["group"],
                x["n"],
                x["motion"],
                x["gain"],
                f"{x['mean_gain_ml']:.6f}",
                num(x["mean_gain_pp"]),
                *[
                    x[k]
                    for k in (
                        "missing_home",
                        "restored_home",
                        "reopened",
                        "renewed",
                        "strict",
                        "limit",
                        "loop",
                    )
                ],
            ]
            for x in analysis["strata"]
        ),
    )
    for note in analysis["notes"]:
        l(note)
    for g in ("D1", "D2"):
        wins = s["comparisons"]["branch"][g + "-D"]["gained_seeds"]
        gained = [r for r in s["branch"] if r["group"] == g and r["seed"] in wins]
        l(
            f"- {g} 新增成功中，接管时尚未达标的有 {sum(not x['at90'] for x in gained)} 场，已经达标的有 {sum(x['at90'] for x in gained)} 场。实际新增吸走量大于 1e−10 mL 的有 {sum(x['suffix_gain_ml'] > 1e-10 for x in gained)} 场。"
        )
    l("## 4　逐场追踪")
    l(
        "[完整分歧与证据](cases.json)记录分歧前公开返回、不同的提示、模型命令与后续关键事件。[后缀明细](branch.csv)含首次有效运动和首次重新吸到血的绝对轮号。"
    )
    for r in sorted(
        analysis["branch"],
        key=lambda x: (x["seed"] not in (12630014, 12630015, 12630019), x["seed"]),
    ):
        l(f"### {r['seed']}　原 D " + ("成功" if r["original_strict"] else "未完成"))
        l(r["text"])
        for p in r["pairs"]:
            if p["before"] == "D" or p["after"] == "D":
                l("- " + p["text"])
    l("### 新场逐种子结果")
    by = {r["seed"]: {} for r in s["fresh"]}
    for r in s["fresh"]:
        by[r["seed"]][r["group"]] = r

    def cell(r):
        return f"{'✓' if r['strict'] else '×'} {r['clearance']:.2%} · {r['rounds']}轮 · {r['trigger_kind'] or '无'}"

    t(
        "种子|类别|" + "|".join(s["arms"]["fresh"]),
        (
            [n, by[n]["A"]["category"], *[cell(by[n][g]) for g in s["arms"]["fresh"]]]
            for n in sorted(by)
        ),
    )
    l(
        "✓ 表示严格完成，× 表示未严格完成。R 和 L 表示按所有组的公开事件事后检测到相应条件，只有入围配置会在触发后显示增量。详见[新场明细](fresh.csv)。"
    )
    l("## 5　效率与不确定性")
    l(
        "旧场以 k 之后为成本窗口，新场以第 1 轮开始。下表均为场均，末列峰值取各组最大值。原 D 的整场时间来自历史全程推理，不能与只生成后缀的整场用时相减。"
    )
    for stage in ("branch", "fresh"):
        l("### " + ("接管样本" if stage == "branch" else "新场"))
        t(
            "组|轮|请求|执行|拒绝|有效运动|输入 token|输出 token|推理 s|仿真 s|重演 s|回放 s|整场 s|峰值 GiB",
            (
                [
                    g,
                    *[
                        num(x[k]["mean"])
                        for k in (
                            "suffix_rounds",
                            "suffix_requests",
                            "suffix_executed",
                            "suffix_rejections",
                            "suffix_effective_moves",
                            "suffix_input_tokens",
                            "suffix_output_tokens",
                            "suffix_inference_s",
                            "suffix_sim_s",
                            "prefix_wall_s",
                            "replay_s",
                            "total_wall_s",
                        )
                    ],
                    num(x["peak_gib"]),
                ]
                for g, x in a[stage].items()
            ),
        )
        t(
            "组|首次 90% 后|最后有效吸引后|末泵结束后|最长增量 token",
            (
                [
                    g,
                    *[
                        f"{num(x[k]['mean'])}（{x[k]['n']} 场）"
                        for k in (
                            "post90_rounds",
                            "post_gain_rounds",
                            "post_pump_rounds",
                        )
                    ],
                    x["extra_token_max"],
                ]
                for g, x in a[stage].items()
            ),
        )
    l(
        "三个界点统计完整逻辑轨迹中事件发生后的轮数，含必要的复查和撤离。无事件的样本不进入对应分母。"
    )
    for k, x in s["comparisons"]["fresh"].items():
        l(
            f"- {k}　全体整场耗时差 {ci(x['delta_total_wall_s'])} 秒。共同严格完成 {x['shared']['n']} 场，耗时差 {ci(x['shared']['delta_total_wall_s'])} 秒。"
        )
    l(
        "共同成功子集有选择偏差。提前失败造成的短耗时不能说明任务执行更快。场景中推理期间暂停仿真，历史计时存在环境漂移。"
    )
    l("## 6　复现与验收")
    cfg = load(OUT / "protocol.json")
    scenes = load(OUT / "scenes.json")
    rt = s["runtime"]
    l(
        f"历史 A 严格完成 {hist['strict']['A']}/30，D 完成 {hist['strict']['D']}/30，平均清除 {hist['clearance']:.2%}，平均 {hist['rounds']:.1f} 轮，平均 {hist['total_wall_s']:.2f} 秒。D 相对 A 新增 {hist['paired']['gained']} 场、丢失 {hist['paired']['lost']} 场，精确 p = {hist['paired']['mcnemar_p']:.4f}。D 失败中 {hist['failed_reached']} 场已达 90%。8 场预算耗尽的间隙拒绝次数依次为 {list_ids(hist['clearance_rejections'])}。"
    )
    l(
        f"历史 150 项的交付摘要、文件指纹与 D 全组已核查。两套独立触发器定位 15 场近期拒绝和 1 场周期 7 的定位循环，原 D 后缀共 {hist['d_suffix_rounds']} 轮。14 场未触发历史的 1,201 轮由 D1、D2 各自重建。三场独立探针的原始输入、图像次序、输出 token 和动作均匹配。每个新分支独立复位、重演、沿用计数并生成后缀。两臂状态逐项精确比较，保护与物理回放一致。"
    )
    l(
        f"新场先按种子去重，再按同池数最优排列的三维中心 RMS 距离排除小于 2 mm 的样本。共对照 {len(load(OUT / 'excluded_geometry.json'))} 个历史几何，本批最近距离 {min(x['nearest_m'] for x in scenes['selected']) * 1000:.3f} mm。覆盖 {scenes['history_counts']}。12.8 沿用 12.6 新开发集。封存分区与未提供几何的记录不在比对范围内。"
    )
    l(
        "Qwen3-VL-8B-Instruct + R1，单张 RTX 3090，NF4 双量化，BF16，SDPA，单样本贪心生成。原 T、14 个工具和控制器不变。输入上限 3876，最多生成 220 token。计时上限 75 仿真秒、256 轮、240 个原子请求、连续 3 次无效、最长 8 步周期重复 4 次。终止优先。"
    )
    l(
        "近 12 轮至少两次已送达运动在校验或预检被拒，或同帧连续成功定位的完整参数序列重复两遍，才从下一轮追加提示。D1 显示拒绝、几何可比性、循环和观测时距。D2 再显示泵段、复查、当前图像及可见趋势，请求或轮次剩余不超过 12 时提示预算紧张。所有组无额外状态查询、组合调用和宿主代办。几何可比性按 0.5 mm、0.5°。新文字可能改变保留的历史，因此实验反映整套输入变化。"
    )
    l(
        "严格完成沿用外部清理前的原物理判据。清除至少 90%，守恒误差小于 1e−8 mL，泵关闭，回到初始高度 0.15 mm 容差内，安全且无已接受碰撞或执行停机。原成功另排除主动 unable。严格完成还要求主动关泵、开泵后成功撤离、末次关泵后的新帧同刻检测与正式完成声明。无真实液量等特权输入。"
    )
    l(
        f"从工程检查至全部轨迹验收 {clock(rt['elapsed_s'])}，其中分支 {clock(rt['branch_s'])}，新场 {clock(rt['fresh_s'])}。记录的程序故障 {len(rt['faults'])} 次。共 {len(s['branch']) - 16} 条新后缀和 {len(s['fresh'])} 条新场闭环。三名子 Agent 同步开发，首批共同重叠约 206 秒。首个空闲槽继续完成页面。无同条件串行基准，不推算开发加速倍数。"
    )
    l(
        f"协议摘要为 `{cfg['digest']}`。详见[运行时间线](timeline.json)、[并行分工](agent_timeline.json)、[逐场回放](replays.csv)、[探针](probes.json)、[测试日志](tests.log)和[最终验收](acceptance.json)。"
    )
    if (OUT / "findings.md").is_file():
        doc.insert(2, (OUT / "findings.md").read_text())
    l(
        "以下命令在 Harness 下按需使用。暂停仅用于正在执行的队列，续跑校验已有提交。同一运行不会重复计入已通过的场次。打开网页时保留原目录结构。"
    )
    l(
        "\x60\x60\x60bash\ncd "
        + str(ROOT)
        + "\n"
        + "\n".join(
            "./phase1281/v1/run.sh " + x
            for x in ("run", "status", "pause", "resume", "test", "report")
        )
        + "\nxdg-open outputs/phase12_8_1/v1/"
        + RUN
        + "/viewer/index.html\n\x60\x60\x60"
    )
    (OUT / "PHASE12_8_1.md").write_text("\n\n".join(doc) + "\n", encoding="utf-8")
