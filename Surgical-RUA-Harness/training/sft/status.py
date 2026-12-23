"""Read experiment state or request an orderly stop. Does not signal a PID."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def duration(seconds):
    if seconds is None:
        return "待测"
    h, s = divmod(int(seconds), 3600)
    return f"{h}h {s // 60:02}m {s % 60:02}s"


def monitor(root, session):
    """Write low-cost snapshots even during long eval phases. Never signal a worker."""
    while True:
        active = (
            subprocess.run(["systemctl", "--user", "is-active", "--quiet", session]).returncode == 0
        )
        state = read(root / "status.json")
        proc = read(root / "process.json")
        sampled = time.time()
        row = dict(
            time=sampled,
            worker=proc.get("pid"),
            mode=proc.get("mode"),
            phase=state.get("phase"),
            step=state.get("step"),
            processed=state.get("processed"),
            free_gib=shutil.disk_usage(root).free / 2**30,
            active=active,
            age_s=sampled - max(proc.get("time", 0), state.get("time", 0)),
        )
        try:
            raw = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
            row.update(
                zip(
                    ("temp_c", "gpu_percent", "used_mib", "power_w"),
                    map(float, raw.split(",")),
                    strict=True,
                )
            )
        except (subprocess.SubprocessError, OSError, ValueError) as ex:
            row["gpu_error"] = str(ex)
        row["warning"] = (
            row["age_s"] > 900
            or row["free_gib"] < 6
            or state.get("phase") == "error"
            or "gpu_error" in row
        )
        with (root / "monitor.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream, flush=True)
        if not active or (root / "done.json").exists():
            return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="baseline_01")
    parser.add_argument("--stop", action="store_true", help="仅请求此实验在本次更新后保存并暂停")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--monitor", action="store_true", help="每分钟记录一次服务与设备状态")
    a = parser.parse_args()
    if not a.name.replace("_", "").isalnum():
        parser.error("实验名无效")
    root = Path(__file__).resolve().parents[2] / "outputs/training" / a.name
    if not root.is_dir():
        parser.error("实验目录不存在")
    session = "surgical-rua-" + a.name
    if a.monitor:
        if a.stop:
            parser.error("不能同时监控和提交暂停")
        monitor(root, session)
        return
    proc = read(root / "process.json")
    s = read(root / "status.json")
    failure = read(root / "failure.json")
    active = (
        subprocess.run(
            ["systemctl", "--user", "is-active", session], capture_output=True, text=True
        ).returncode
        == 0
    )
    if a.stop:
        if not active or (root / "done.json").exists():
            parser.error("当前没有可暂停的任务")
        (root / "STOP").touch()
        print("已提交暂停请求。正在执行的更新或验证完成后会保存检查点。")
    mode = s.get("mode", proc.get("mode", "preflight"))
    ckpt = read(root / mode / "latest.json")
    state = "completed" if (root / "done.json").exists() else s.get("phase", "starting")
    if active and proc.get("mode") not in ("sft_v0", "sft_smoke"):
        state = proc["mode"]
    if not active and state not in ("paused", "completed"):
        state = "error" if failure else "interrupted"
    # The optimizer ETA covers future updates only. Include validation in progress.
    if state.startswith("validation_") and "processed" in s:
        log = root / mode / "metrics/validation.jsonl"
        events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        same = [x for x in events if "validation_" + x["kind"] == state]
        recent = (same or events)[-1:]
        if recent:
            per_sample = recent[0]["seconds"] / recent[0]["scores"]["all"]["n"]
            s["eta_s"] = (s.get("eta_s") or 0) + per_sample * (s["expected"] - s["processed"])
        elif not s.get("eta_s"):
            s["eta_s"] = None
    elif active and not s.get("eta_s") and state != "completed":
        s["eta_s"] = None
    report = dict(
        s,
        mode=mode,
        state=state,
        active=active,
        session=session,
        supervisor=proc.get("supervisor"),
        worker=proc.get("pid"),
        checkpoint=ckpt.get("path"),
        age_s=round(time.time() - s.get("time", time.time()), 1),
    )
    if a.json:
        print(json.dumps(report, ensure_ascii=False))
        return
    total = s.get("total") or 0
    step = s.get("step", 0)
    print(f"{a.name}  {mode}  {state}  {session}")
    if active:
        print(
            f"监督进程 {proc.get('supervisor')}  当前进程 {proc.get('pid')}  更新于 {report['age_s']} 秒前"
        )
    else:
        print("后台服务已退出，最后状态更新于", report["age_s"], "秒前")
    print(
        f"Epoch {s.get('epoch')}/{s.get('epochs')}   Step {step}/{total}   {100 * step / max(1, total):.2f}%"
    )
    print("最近训练损失", s.get("last_loss"), "学习率", s.get("lr"))
    print("最近验证", s.get("last_val"), "最佳全量验证", s.get("best"))
    if "processed" in s:
        print("验证进度", s["processed"], "/", s["expected"])
    print(
        "显存 GiB",
        s.get("allocated_gib"),
        "保留",
        s.get("reserved_gib"),
        "利用率 %",
        s.get("gpu_percent"),
        "温度 ℃",
        s.get("temp_c"),
    )
    print("已用", duration(s.get("elapsed_s")), "剩余", duration(s.get("eta_s")))
    print("检查点", ckpt.get("path"))
    print("日志", root / (mode + ".log"))
    if state == "error":
        print(failure.get("traceback", ""))


if __name__ == "__main__":
    main()
