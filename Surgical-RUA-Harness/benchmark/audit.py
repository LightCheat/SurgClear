"""Validate causal tool provenance without giving the agent evaluation data."""

import json
from pathlib import Path

from rua_agent.tool_schema import validate
from trajectory_collection.audit import audit_episode
from trajectory_collection.trajectory_schema import load, public, rows


def check(folder):
    folder = Path(folder)
    calls = audit_episode(folder)
    m = load(folder / "metrics.json")
    invoked = []
    for row in rows(folder / "trajectory.jsonl"):
        source = row["decision"]["source"]
        action = row["tool_call"]
        if source == "watchdog":
            if action not in [
                dict(name="retreat", arguments={}),
                dict(name="set_suction", arguments=dict(enabled=False)),
            ]:
                raise ValueError("非法保护动作")
        elif source == "model":
            invoked.append((row["decision"]["round"], action))
        else:
            raise ValueError("未知控制来源")
    expected = []
    n = 0
    input_tokens = output_tokens = 0
    current = None
    for n, turn in enumerate(rows(folder / "interactions.jsonl"), 1):
        if n != turn["round"] or public(turn) != turn:
            raise ValueError("轮次异常或泄漏评价字段")
        for message in turn["messages"]:
            if message.get("role") == "tool":
                feedback = json.loads(message["content"])
                if feedback != public(feedback):
                    raise ValueError("工具消息含特权数据")
        if turn["images"] != ([current] if current else []):
            raise ValueError("图像和观测时间不一致")
        for file in turn["images"]:
            if not (folder / file).is_file():
                raise ValueError("缺少图像")
        usage = turn.get("usage", {})
        input_tokens += usage.get("prompt_tokens", 0)
        output_tokens += usage.get("completion_tokens", 0)
        if turn.get("executed"):
            cmd = turn["tool_call"]
            if validate(cmd["name"], cmd["arguments"]):
                raise ValueError("执行了非法参数")
            expected.append((n, cmd))
            if cmd["name"] == "observe_scene":
                current = f"rgb/{turn['feedback']['frame_id']:06d}.png"
            if turn["feedback"].get("frame_expired"):
                current = None
    if n != m["model_rounds"] or expected != invoked or len(invoked) != m["model_tool_calls"]:
        raise ValueError("模型请求和执行日志不匹配")
    if (m["input_tokens"] or 0) != input_tokens or (m["output_tokens"] or 0) != output_tokens:
        raise ValueError("token 统计不匹配")
    return {
        "calls": sum(calls.values()),
        "model_calls": len(invoked),
        "rounds": n,
        "frames": m["frames"],
    }
