"""Only public facts are formatted. Relative ages refer to the latest response."""

TIGHT = 12
ERROR = {
    "INSUFFICIENT_CLEARANCE": "间隙不足",
    "IK_FAILED": "逆解失败",
    "COLLISION_RISK": "碰撞风险",
    "UNREACHABLE_TARGET": "不可达",
}


def render(s, group, requests_left, rounds_left, compact=False):
    def age(r):
        return str(s["round"] - r) if r else "?"

    last = s["last"]
    history = f"近12轮运动拒绝{len(s['rejected'])}次。"
    if last:
        move = "相对" if last["name"] == "move_relative" else "绝对"
        why = ERROR.get(last["error"], str(last["error"] or "?")[:26])
        repeat = {True: "是", False: "否", None: "?"}[last["repeated"]]
        if last["epoch"] != s["epoch"]:
            repeat = "已失效"
        history += f"距上次拒绝{age(last['round'])}轮({move}/{why})，同条件近似终点重试{repeat}。"
    cycle = s["cycle"] or "无"
    history += (
        f"同帧定位周期{cycle}。距运动成功/新帧检测"
        f"{age(s['last_motion'])}/{age(s['last_detection'])}轮。"
    )
    if group == "D1":
        return history
    flags = [s[k] for k in ("opened", "closed", "retreat", "review", "valid")]
    evidence = "/".join("有" if x else "缺" for x in flags)
    text = (
        f"末段开泵/主动关/撤离/复查/现图有效={evidence}。"
        f"近两帧像素{s['trend'] or '未知'}。"
    )
    if compact:
        text = (
            "末段"
            + "、".join(
                label + ("✓" if value else "缺")
                for label, value in zip(
                    ("开泵", "主动关泵", "撤离", "复查", "有效图"), flags
                )
            )
            + f"。近两帧像素{s['trend'] or '未知'}。"
        )
    if min(requests_left, rounds_left) <= TIGHT:
        text += "预算紧张，留关泵撤离复查报告机会，不可靠可报unable。"
    return history + text
