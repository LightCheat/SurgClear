"""Commands are scoped to the frozen run; no old pipeline entry points."""

import fcntl
import json
import subprocess
import sys
import time
from .common import OUT, PILOT, HERE, event, load, sha, once, require
from .runtime import paused, supervise
from .protocol import freeze


def main(cmd, args):
    if cmd == "status":
        p = OUT / "progress.json"
        print(
            json.dumps(
                dict(paused=paused(), **(load(p) if p.exists() else {})),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if cmd == "pause":
        (OUT / "STOP").touch()
        event("pause_requested")
        return
    if cmd == "test":
        dest = OUT / f"tests_{time.time_ns()}.log"
        with dest.open("x") as f:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    str(HERE / "tests"),
                    "-v",
                ],
                stdout=f,
                stderr=f,
            )
        print(dest, dest.read_text()[-900:])
        result.check_returncode()
        return
    require(
        cmd in ("report", "run", "resume", "probes"),
        "run | status | pause | resume | report | test",
    )
    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cmd == "report":
            from .report import build

            return build()
        if cmd == "resume" and paused():
            (OUT / "STOP").rename(OUT / f"resumed_{time.time_ns()}")
        if paused():
            return
        freeze()
        once(
            OUT / "dispatch.json",
            {
                n: sha(HERE / n)
                for n in ("queue.py", "storage.py", "cli.py", "__main__.py", "run.sh")
            },
        )
        event("schedule", mode=cmd)
        if any(not (OUT / "probes" / str(n) / "complete.json").exists() for n in PILOT):
            supervise("probes")
        if cmd == "probes" or paused():
            return
        supervise("run")
        if not paused() and load(OUT / "progress.json")["stage"] == "verified":
            mainproc = [sys.executable, "-u", "-m", "phase1281.v1.report"]
            import os

            subprocess.run(
                mainproc, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True
            )
