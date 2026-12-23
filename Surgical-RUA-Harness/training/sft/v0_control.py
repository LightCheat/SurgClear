"""Orchestrate independent worker lifetimes and a mandatory stop/reload within the smoke test."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
import traceback

from .v0_data import HOME, ROOT, dump, prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("--resume", default=None)
    a = parser.parse_args()
    if not a.experiment.replace("_", "").isalnum():
        raise ValueError("experiment name")
    run = HOME / a.experiment
    run.mkdir(exist_ok=True, parents=True)
    lock = (HOME / "gpu.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / "done.json").exists():
        raise RuntimeError("already completed")
    if (run / "STOP").exists():
        if not a.resume:
            raise RuntimeError("run paused, use --resume")
        (run / "STOP").rename(run / f"stop-{time.time_ns()}")

    def launch(cmd, mode):
        with (run / (mode + ".log")).open("a") as f:
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "training.sft." + cmd[0], *cmd[1:]],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
            )
            dump(
                run / "process.json",
                dict(
                    mode=mode,
                    supervisor=os.getpid(),
                    pid=proc.pid,
                    session=os.environ.get("RUA_SESSION"),
                    command=proc.args,
                    time=time.time(),
                ),
            )
            code = proc.wait()
        if code == 75:
            sys.exit(0)
        if code not in (0, 50):
            raise RuntimeError(f"{mode} failed, exit {code}")
        return code

    try:
        dump(run / "supervisor.json", dict(pid=os.getpid(), start=time.time(), command=sys.argv))
        if not (run / "preflight.json").exists():
            prepare(run)
        for mode in ("sft_smoke", "sft_v0"):
            if (run / "STOP").exists():
                return
            dest = run / mode
            if not (dest / "summary.json").exists():
                args = ["train", str(run), mode]
                if a.resume and (dest / "checkpoints").exists():
                    if a.resume != "latest" or list((dest / "checkpoints").glob("step-*")):
                        args.extend(["--resume", a.resume])
                    a.resume = None
                code = launch(args, mode)
                if code == 50:
                    if mode != "sft_smoke" or (run / "STOP").exists():
                        return
                    launch(["train", str(run), mode, "--resume", "latest"], mode)
            if mode == "sft_smoke" and not (dest / "pass.json").exists():
                launch(["v0_reports", str(run), "smoke"], "smoke_report")
        if (run / "STOP").exists():
            return
        if not (run / "sft_v0/examples/comparison.json").exists():
            launch(["v0_infer", str(run)], "comparison")
        launch(["v0_reports", str(run), "final"], "final_report")
        dump(run / "done.json", dict(completed=time.time()))
    except Exception:
        dump(run / "failure.json", dict(time=time.time(), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
