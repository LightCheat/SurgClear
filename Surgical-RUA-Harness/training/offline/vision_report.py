"""Summarize paired visual and history interventions, including cases and input links."""

from .ablation import CONDITIONS
from .protocol import MODELS, OUT, load, rows
from .report import NAMES

LABELS = {
    "A": "完整输入",
    "B": "移除 RGB",
    "C": "替换 RGB",
    "D": "减少历史",
    "E": "遮去感知结果",
    "F": "交换查询顺序",
}


def percent(x):
    return "—" if x is None else f"{x:.1%}"


def build(data):
    meta = load(OUT / "vision_manifest.json")["selected"]
    s = data["vision"]
    lines = [
        "# 输入依赖性实验",
        "",
        "两种冻结模型各运行 6 组条件，每组 200 次真实自回归，共 2,400 次。按种子 12403 从每个验证场景的每个类别抽 2 条有 RGB 且能缩短历史的样本，20 个场景、每类 40 条。同一批输入在所有组间配对。全量验证集的构成不同，请勿直接比较两种抽样的准确率。",
        "",
        "A 使用原验证窗口全部信息，逐例核对两模型共 400 个生成哈希与主实验一致。B 只删除图像块，保留对应的文字和工具反馈。C 替换成其他验证场景的整组图像，图片数不变，文字不变。D 保留全部 RGB、任务、当前帧与泵状态摘要、最后两组调用、最近定位和检测、最近位姿反馈及错误。每条去掉较早的 2–7 对调用及反馈。",
        "",
        "为分辨信号来源，额外进行 E 和 F。E 隐去检测区域列表、面积、定位样点、历史摘要中的候选点等，保留调用记录和必要的状态标识。F 交换最后一对相邻的运动状态与碰撞只读查询，成对移动调用和对应反馈，不增删反馈。199 条可实施 E，175 条可实施 F。主表保留全部 200 条，未改变输入的行也计入分母。",
        "",
        "![视觉对照](charts/vision.png)",
        "",
        "|模型|输入|合法|工具一致|精确|容差联合|带参数通过/133|工具变化|决策变化|超容差变化|新增通过/丢失|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, name in zip(MODELS[:2], NAMES[:2], strict=True):
        for c in CONDITIONS:
            g = s[m][c]
            x = g["all"]
            lines.append(
                f"|{name}|{c} {LABELS[c]}|{percent(x['valid_rate'])}|{percent(x['tool_rate'])}|{percent(x['exact_rate'])}|{percent(x['close_rate'])}|{g['with_parameters']['close']}|{x['tool_change'] / 200:.1%}|{x['action_change'] / 200:.1%}|{x['semantic_change'] / 200:.1%}|{x['gained']}/{x['lost']}|"
            )
    lines += [
        "",
        "工具变化按解析后的工具或结束类别计算。决策变化比较解析后的名称和参数精确值，忽略 JSON 键顺序和结束原因的措辞。超容差变化沿用主实验的参数容差，和 A 的实际输出比较。新增通过/丢失比较各组与同一专家动作是否匹配。每行包含 133 个带参数标签和 62 条运动。",
        "",
        "## 哪些信息影响了输出",
        "",
        "- 移除 RGB 后，Epoch 1 有 33 条精确动作变化，工具名无变化，全部变化均在参数容差内。换图后 30 条精确变化，1 条超出容差。原始模型移除图像有 46 条动作变化、27 条工具变化，虽然通过总数不变，但 3 条由错转对、3 条由对转错。图像能改变模型输出，尚不能证明其使用了正确的血液视觉线索。",
        "- 压缩较早历史使 Epoch 1 的联合符合从 191 降至 144，50 条从对变错、3 条从错变对。去除结构化结果使其降到 158，33 条从对变错，其中 16 条是视觉复查阶段的定位决策。结果支持对工具反馈的依赖。E 同时改变检测和定位字段，无法单独量化 U-Net、几何模块及区域 ID 各自的贡献。",
        "- F 中 Epoch 1 的 14 条损失均在可交换的 175 条中，11 条参考为常规 check_motion_status。存在对历史顺序的敏感性。查询换序可能改变对下一动作的合理解释，F 不足以证明模型完全背诵流程。",
        "- 图像消融也改变视觉 token 数和后续位置编码。C 则引入图像与历史相互矛盾的输入。这里没有只靠 RGB 才能回答的独立任务，也没有对 Epoch 2、3 做图像干预，不能将结果外推到这些情形。",
        "",
        "## 四个配对案例",
        "",
    ]
    variants = {c: list(rows(OUT / "epoch_1" / f"vision_{c}.jsonl")) for c in CONDITIONS}
    for code, short, comment in [
        (
            "C",
            "19eb5876f0a4",
            "替换图像后，X 位移从约 −102.929 mm 变为 −48.902 mm。工具名不变，三维终点相差约 54.027 mm。",
        ),
        ("D", "e044136be2d9", "移除 5 对历史后，模型从查询实际 TCP 改成要求移动。"),
        (
            "E",
            "d1d5872a5e59",
            "隐藏感知结果后，模型仍要求定位，但生成的区域 ID 从 blood_004 变为 blood_0。",
        ),
        ("F", "3447bbef8d44", "交换只读检查后，模型从检查运动状态改成检查碰撞。"),
    ]:
        a = next(x for x in variants["A"] if x["id"].startswith(short))
        b = next(x for x in variants[code] if x["id"] == a["id"])
        q = next(x for x in meta if x["id"] == a["id"])
        lines += [
            f"### Epoch 1 · {LABELS[code]}",
            "",
            f"场景 {a['seed']}，样本 {a['id']}。{comment}",
            "",
        ]
        if code == "C":
            lines.append(f"替换图像来自验证场景 {q['donor_seed']}。")
        for title, t in [("A", a), (code, b)]:
            lines.extend([title + " 实际输出", "\n~~~text\n" + t["output"]["text"] + "\n~~~\n"])
    lines += [
        "[各组完整结果](vision.csv) · [逐条变化](vision_changes.csv) · [固定样本和图像替换表](vision_manifest.json) · [交互式复核](report.html)"
    ]
    (OUT / "vision.md").write_text("\n".join(lines))


if __name__ == "__main__":
    build(load(OUT / "all_results.json"))
