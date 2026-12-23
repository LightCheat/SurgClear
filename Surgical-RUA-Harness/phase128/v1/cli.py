"""Local CLI. Only probe, interface, run and resume can acquire CUDA."""

import fcntl
import json
import os
import subprocess
import sys
import time

from .common import (
    HERE,
    OUT,
    SEEDS,
    SWITCH,
    P,
    event,
    folder,
    load,
    require,
    save,
    sha,
)
from .runtime import paused, supervise


def cpu_test(pre=False):
    parts = [
        "phase128.v1.tests." + f.stem
        for f in sorted((HERE / "tests").glob("test_*.py"))
        if not (pre and ("viewer" in f.name or "delivery" in f.name))
    ]
    cmd = [sys.executable, "-m", "unittest", "-v", *parts]
    name = "preflight_tests.log" if pre else f"tests/{time.time_ns()}.log"
    output = OUT / name
    output.parent.mkdir(parents=True, exist_ok=True)
    if pre and output.exists():
        output.rename(output.with_name("earlier_tests_" + str(time.time_ns()) + ".log"))
    with output.open("x") as f:
        print(" ".join(cmd), file=f, flush=True)
        result = subprocess.run(
            cmd, check=False, stdout=f, stderr=f, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")
        )
    print(name, output.read_text()[-500:])
    require(result.returncode == 0, "test failure " + str(output))


def call_cpu(task):
    subprocess.run(
        [sys.executable, "-u", "-m", "phase128.v1", task],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        check=True,
    )


def prepare():
    from .protocol import freeze

    event("tests_start")
    cpu_test(True)
    event("tests_ok")
    freeze()


def start(cmd):
    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cmd == "resume" and paused():
            (OUT / "STOP").rename(OUT / f"resumed_{time.time_ns()}.flag")
        if paused():
            print("STOP 已生效。使用 resume 安全续跑。")
            return
        event("schedule", mode=cmd)
        if (OUT / "manifest.json").is_file():
            call_cpu("validate")
        else:
            if not (OUT / "baseline.json").exists():
                call_cpu("history")
            for stage, file in [
                ("probe", "probes.json"),
                ("interface", "interface_probe/replay.json"),
            ]:
                if not (OUT / file).exists():
                    supervise(stage)
                if paused():
                    return
            call_cpu("prepare")
        if not paused() and not (OUT / "acceptance/30.json").exists():
            supervise("run")
        if (OUT / "acceptance/30.json").exists():
            call_cpu("report")


def check_case(n, g):
    from .audit import check
    from .metrics import scene
    from .protocol import key, verify
    from .storage import validate

    m = verify()
    require(n in SEEDS and g in SWITCH, "invalid requested scene")
    p = folder(n, g)
    if p.is_relative_to(P):
        receipt = load(P / "completed/dev/R1.json")["items"]["new"][str(n)]
        require(sha(p / "complete.json") == receipt, "broken A marker")
        for name, digest in load(p / "complete.json")["files"].items():
            require(sha(p / name) == digest, "A file " + name)
    else:
        validate(p, key(m, n, g))
    return dict(
        row=scene(p, g, n), audit=check(p, g, n), replay=load(p / "replay.json")
    )


def command(cmd, args):
    if cmd == "status":
        file = OUT / "progress.json"
        print(
            json.dumps(
                dict(
                    paused=paused(),
                    **(load(file) if file.exists() else dict(stage="preparation")),
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif cmd == "pause":
        (OUT / "STOP").touch()
        event("pause_requested")
    elif cmd in ("run", "resume"):
        start(cmd)
    elif cmd == "test":
        cpu_test()
    elif cmd == "check":
        print(
            json.dumps(check_case(int(args[1]), args[0]), ensure_ascii=False, indent=2)
        )
    elif cmd == "history":
        from .baseline import verify

        require(not (OUT / "baseline.json").exists(), "existing evidence")
        save(OUT / "baseline.json", verify())
    elif cmd == "prepare":
        require(not (OUT / "manifest.json").exists(), "already frozen")
        prepare()
    elif cmd == "validate":
        from .protocol import verify
        from .queue import validate_all

        m = verify(True)
        validate_all(m, load(OUT / "baseline.json"))
        event("cache_verified", key=m["fingerprint"])
    elif cmd in ("report", "update"):
        from .report import build

        build(final=cmd == "report")
    else:
        raise SystemExit(
            "run | status | pause | resume | check E 12630000 | test | update | report"
        )
