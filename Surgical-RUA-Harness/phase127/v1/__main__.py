"""No arbitrary input or output paths and no production backends."""
import argparse
import csv
import json
import math
import sys

from .contracts import SCHEMA_VERSION, dumps, run_path, write_new
from .offline import (copies, history, load_events, output, performance_csv,
                      plan, publish, resources, snapshot, synthetic, table)


def parser():
    p = argparse.ArgumentParser(prog="python3 -B -S -m phase127.v1", description="Phase 12.7 离线复核，仅限小型 CPU 工作", allow_abbrev=False)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("snapshot", help="仅复制白名单内的 12.5 文件，独占新 run_id")
    for name, help_text in [("analyze", "复核 12.5 轨迹和计时"),
                            ("progress", "单次事件前缀进度，支持内置模拟"),
                            ("backtest", "12.5 主批计划的前缀 ETA 回测"),
                            ("queue-demo", "内置 CPU 队列、锁与恢复验证"),
                            ("report", "读取首轮产物，生成中文报告与 JSON")]:
        action = sub.add_parser(name, help=help_text, allow_abbrev=False)
        action.add_argument("--run-id", required=True, help="snapshot 返回的 UTC时间-8位十六进制")
        if name == "progress":
            action.add_argument("--sample", choices=["history", "synthetic"], default="history",
                                help="history 为 12.5，synthetic 为 12.6 格式模拟")
            action.add_argument("--as-of-s", type=float, help="截止秒，历史用 Unix 时间，模拟用相对秒")
    return p


def execute(args):
    if args.action == "snapshot":
        info = snapshot()
        print(dumps(info), end="")
        return 1 if info["errors"] else 0
    run = run_path(args.run_id)
    resources()
    action = args.action
    if action == "queue-demo":
        from .demo import exercise
        dest, first = output(run, "trial", "queue_demo")
        data = exercise(dest)
        artifacts = {"queue_summary.json": dumps(data)}
    elif action == "progress":
        from .progress import summarize
        fake = args.sample == "synthetic"
        as_of = args.as_of_s
        if as_of is not None and (not math.isfinite(as_of) or as_of < 0):
            raise ValueError("无效截止时间")
        if fake:
            events, tasks = synthetic()
            issues = []
        else:
            events, issues = load_events(copies(run))
            tasks = plan()
        # Default snapshot uses the end of the stream; explicit cutoffs never consult later rows.
        if as_of is None:
            as_of = max(e["utc_s" if fake else "time"] for e in events)
        data = summarize(events, tasks, as_of)
        data = dict(origin="模拟 12.6 格式，非真实进度" if fake else "12.5 历史副本", **data)
        data.update(as_of_s=as_of, parse_issues=issues)
        dest, first = output(run, args.sample, "demos")
        name = "progress_synthetic.json" if fake else "progress_example.json"
        artifacts = {name: dumps(data)}
        print(dumps(data), end="")
    elif action == "analyze":
        data = history(run)
        dest, first = output(run, action, "history")
        artifacts = {"performance.json": dumps(data), "performance.csv": performance_csv(data)}
    elif action == "backtest":
        from .progress import backtest
        events, issues = load_events(copies(run))
        data = backtest(events, plan())
        data.update(parse_issues=issues, origin="12.5 主批历史回测")
        dest, first = output(run, action, "history")
        artifacts = {"eta_backtest.json": dumps(data)}
        if data["points"]:
            artifacts["eta_backtest.csv"] = table(data["points"])
        else:
            data["verified"] = False
            print("无有效回测点，详见 eta_backtest.json 的 issues", file=sys.stderr)
    else:
        from .report import build
        data, markdown = build(run)
        dest, first = output(run, action, "reports")
        artifacts = {"summary.json": dumps(data), "PHASE12_7.md": markdown}
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError("schema_version 不匹配")
    publish(run, dest, artifacts, first)
    print(json.dumps({"path": str(dest), "first": first, "verified": data.get("verified")},
                     ensure_ascii=False))
    return 1 if data.get("verified") is False or data.get("parse_issues") else 0


def main():
    args = parser().parse_args()
    try:
        return execute(args)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error, RecursionError, AttributeError) as exc:
        print(f"离线处理失败 {type(exc).__name__} {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
