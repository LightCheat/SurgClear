"""Build an auditable motion appendix from the four cached generations."""

import json

from training.sft.encoding import images

from .geometry import CASES, PHASES
from .protocol import DATA, MODELS, MOVES, OUT, load, rows
from .report import NAMES

TAIL = "2c98e5be190ab21090307b388a761719b2f06b0e1ed8055191e09f85d1017f35"


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def code(obj):
    return "\n~~~json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n~~~\n"


def build(data, cases):
    summaries = data["models"]
    lines = [
        "# 空间推理与误差追溯",
        "",
        "本次按参考动作分组，同时给出工具与参数联合命中、终点几何符合和不可计算数量。全部为离线比较，未执行任何生成命令。两种表示可给出相同终点，但带姿态要求的绝对运动不能仅凭位置等价判为完整动作正确。",
        "",
        "## 如何读表",
        "",
        "- 右臂 suction_tip 的世界系位置记为 p，单位为米。控制器处理 move_relative 时直接执行 p + delta_m，不做工具系旋转。move_to_pose 的 position_m 是世界系绝对位置。未指定姿态则沿用当前姿态，四元数按 wxyz 排列。见 [控制器](../../../simulation/control.py) 和 [TCP 定义](../../../simulation/piper_motion.py)。",
        "- 位置误差向量为 1000 ×（模型世界终点 − 专家世界终点），单位 mm。角度为归一化四元数内积绝对值的两倍反余弦，单位为度。投影使用视觉定位样本的单位法向 n。带符号法向偏差为 e·n，切向误差为 ‖e − (e·n)n‖。",
        "- 仅统计两边都有合法运动的误差分布。缺失与错误工具计入全部 510 条参考运动的未达标数，不当作零误差。位置门槛为 1 mm，表中联合命中另要求工具、参数键、速度和姿态等符合原协议。角度分布包括保持姿态的动作。",
        "- 通过 episode、step、source_frame_id、target_id 和 sample_index 追溯记录，核验 20 条源轨迹的 SHA-256 和所有运动目标。恢复分支按分叉点对齐，按对应源步骤交叉核对。事后分析所用目标、法向和候选位姿均未追加到模型输入。",
        "- 496 个窗口有可用表面法向，14 个窗口缺失，未拿世界 Z 轴填补。返回观察姿态的 70 条只沿用刚处理的血液区域作投影参照，法向偏差不等于真实吸引高度。",
        "",
        "## 运动分布",
        "",
        "|模型|参考组|数量|缺失|位置 ≤1 mm|联合命中|均值 mm|中位 mm|P95 mm|最大 mm|角度均值 °|中位 °|P95 °|最大 °|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ["all", *MOVES, "normal", "spatial", "recovery"]:
        for m, name in zip(MODELS, NAMES, strict=True):
            s = summaries[m]["motion"][key]
            values = [
                fmt(s[f][v]) for f in ("error", "angle") for v in ("mean", "median", "p95", "max")
            ]
            lines.append(
                f"|{name}|{key}|{s['n']}|{s['n'] - s['emitted']}|{s['within_1mm']}|{s['close']}|"
                + "|".join(values)
                + "|"
            )
    lines += [
        "",
        "![运动误差](charts/motion.png)",
        "",
        "## 法向及切向",
        "",
        "|模型|可投影|带符号法向均值|绝对法向均值|绝对法向 P95|切向均值|切向 P95|切向最大|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, name in zip(MODELS, NAMES, strict=True):
        s = data["geometry"][m]["all"]
        lines.append(
            f"|{name}|{s['projectable']}|{s['signed_normal']['mean']:.4f}|{s['abs_normal']['mean']:.4f}|{s['abs_normal']['p95']:.4f}|{s['tangent']['mean']:.4f}|{s['tangent']['p95']:.4f}|{s['tangent']['max']:.4f}|"
        )
    lines += [
        "",
        "![方向分布](charts/surface.png)",
        "",
        "## 误差特征与证据边界",
        "",
        "每个窗口仅归入第一个符合的类别。统计记录的是输出的可观察特征，不能据此证明模型的内部原因。额外标志可重叠，收录于 [逐条几何结果](geometry.csv)。",
        "",
        "|归类及判定顺序|原始|Epoch 1|Epoch 2|Epoch 3|",
        "|---|---:|---:|---:|---:|",
    ]
    rules = {
        "no_motion": "无合法运动",
        "within_1mm": "终点误差不超过 1 mm",
        "absolute_delta": "数值与相反坐标表示相差 ≤1 mm",
        "absolute_delta_xy": "仅 XY 符合相反表示，差 ≤0.01 mm",
        "scale_1000": "非微小向量换算 1000 倍后符合",
        "tool_frame": "相对位移旋转至世界系后符合",
        "near_tcp": "距离当前 TCP ≤0.1 mm",
        "other_waypoint": "距同目标另一阶段位姿 ≤1 mm",
        "other_target": "距另一可见区域同阶段候选 ≤1 mm",
        "single_axis": "仅一轴偏差超过 0.01 mm，原因未知",
        "undetermined": "其余，原因未定",
    }
    for k, v in rules.items():
        lines.append(
            "|"
            + v
            + "|"
            + "|".join(str(data["geometry"][m]["all"]["classes"].get(k, 0)) for m in MODELS)
            + "|"
        )
    lines += [
        "",
        "整体换算检查要求原误差超过 1 mm、参考参数向量长度超过 2 mm，按 1000 或 1/1000 缩放后误差不超过 1 mm。工具坐标系检查要求将相对向量按当前姿态旋转后符合参考值，且旋转产生的差异超过 1 mm。两项都只是特征检测，未命中不证明没有其他单位、符号或坐标错误。",
        "",
        "|参考阶段|原始模型|Epoch 1|Epoch 2|Epoch 3|",
        "|---|---:|---:|---:|---:|",
    ]
    for k in PHASES:
        group = [data["geometry"][m][k] for m in MODELS]
        lines.append(
            "|"
            + k
            + "|"
            + "|".join(f"{s['classes'].get('within_1mm', 0)}/{s['n']}" for s in group)
            + "|"
        )
    lines += [
        "",
        "上表为位置达标数 / 全部参考数。横向移到目标上方、预接近、对准吸口、回观察姿态四个阶段取自原始示范。前两阶段使用 70 组原动作及其 70 个换算版本。对准吸口还含 20 条恢复运动。210 组配对动作不彼此独立。候选位置按 [原专家几何定义](../../../experts/pose_generator.py) 与采集时的 1.5 mm 吸引偏移复算，且与主目标轨迹相符。其他区域命中仅代表接近某候选点。",
        "",
        "## 两条历史误差与新发现的极端值",
        "",
    ]
    context = {x["id"]: x for x in rows(DATA / "validation.jsonl")}
    indexed = {x["id"]: x for x in cases}
    notes = [
        "Epoch 1 三个数逐项等于题面的当前 TCP，输出没有落实给定的位移。Z 少下降约 12.105 mm。预测终点靠近预接近位置，和漏做下降相符，也可能是复制了当前坐标。无法区分阶段判断与数值生成原因。原始模型直接给出题面相对位移，几何终点一致，却没有按明确要求转成绝对位置。Epoch 2、3 都达到了 1 mm 门槛，但 X 坐标符号仍与专家相反。",
        "Epoch 1 的 Y、Z 与参考仅相差浮点舍入量，X 分量绝对值少约 14.124 mm。主要是切向偏差。专家此步为高位横移，不是吸引高度控制。输出既不等于绝对目标，也不符合整体单位缩放或工具系误用的特征。现有证据支持 X 分量运算或数字生成出现偏差，无法判断具体机制。Epoch 2、3 的终点均符合。",
        "Epoch 3 的相对 Y 为 −2.079921111111111 m，专家约为 −0.000106361 m。Epoch 2 同一位置输出约 −2.0222×10⁻⁵ m。Epoch 3 的原始文本没有这一数量级的负指数。丢失指数是一种可能解释，不能据此补写指数或更改得分。该终点超出初始工具报告的工作空间。原始模型在此处直接要求开泵。没有执行这些动作。",
    ]
    for j, k in enumerate((*CASES, TAIL)):
        c = indexed[k]
        r = context[k]
        ref = c["reference"]
        lines += [
            f"### {j + 1}. "
            + ["Epoch 1 · 12.13 mm", "Epoch 1 · 14.12 mm", "Epoch 3 · 2079.82 mm"][j],
            "",
            f"样本 ID 为 \x60{k}\x60。场景 {r['seed']}，第 {r['step']} 步，阶段 {ref['phase']}，源帧 {ref['source_frame']}，区域 {ref['target_id']}，视觉采样点 {ref['sample_index']}。",
            "",
        ]
        for p in images(r["messages"]):
            lines += [f"![原始 RGB](../../../sft_dataset/sft_v2/{p})", ""]
        lines += [
            notes[j],
            "",
            f"当前输入长度 {r['layout']['label_start']} token，含标签的完整窗口 {r['layout']['tokens']} token。未做推理时截断。",
        ]
        if j < 2:
            lines += [
                "窗口包含明确换算指令、实测 TCP 和图像。窗口构造时省去了对应的定位明细，不能把事后取得的法向当作模型已知量。题面已有完成运算所需的数值。两例均没有足够证据认定模型误读了法向或另选了血液区域。",
                "",
                r["messages"][-2]["content"],
            ]
        lines += [
            "",
            "记录中的血液目标、法向及 TCP 位姿如下，位置单位为 m。",
            code(
                {
                    key: ref[key]
                    for key in [
                        "position_world",
                        "normal",
                        "target_uv",
                        "measured_tcp",
                        "public_tcp",
                        "goal",
                    ]
                }
            ),
            "专家标准动作",
            code(c["gold"]),
            "|模型|X 偏差 mm|Y 偏差 mm|Z 偏差 mm|总偏差 mm|法向 mm|切向 mm|姿态差 °|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m, name in zip(MODELS, NAMES, strict=True):
            y = c["predictions"][m]
            lines.append(
                "|"
                + name
                + "|"
                + "|".join(
                    fmt(y.get(f))
                    for f in (
                        "dx_mm",
                        "dy_mm",
                        "dz_mm",
                        "error_mm",
                        "normal_mm",
                        "tangent_mm",
                        "rotation_deg",
                    )
                )
                + "|"
            )
        for m, name in zip(MODELS, NAMES, strict=True):
            lines += [
                "",
                name + " 实际输出",
                "\n~~~text\n" + c["predictions"][m]["text"] + "\n~~~\n",
            ]
        lines += [
            "<details><summary>展开模型实际可见的多轮历史</summary>",
            "",
            code(r["messages"][:-1]),
            "</details>",
            "",
        ]
    lines += [
        "[全部动作误差](motions.csv) · [终点工作空间检查](workspace.csv) · [轨迹对应关系](references.json) · [交互式报告](report.html)"
    ]
    (OUT / "spatial.md").write_text("\n".join(lines))


if __name__ == "__main__":
    build(load(OUT / "all_results.json"), load(OUT / "inspected_cases.json"))
