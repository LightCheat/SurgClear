"""Release simulation objects only after verified per-case commits."""

import ctypes
import gc
import os
import time
from functools import wraps
from pathlib import Path

from .common import OUT, write_line


class Recycle(Exception):
    pass


def limit(module, name, index, chunk=6):
    original = getattr(module, name)
    counter = 0

    @wraps(original)
    def run(*args, **kw):
        nonlocal counter
        dest = args[index]
        existing = (dest / "complete.json").exists()
        result = original(*args, **kw)
        if not existing and (dest / "complete.json").exists():
            counter += 1
            gc.collect()
            ctypes.CDLL(None).malloc_trim(0)
            fields = Path("/proc/self/status").read_text().splitlines()
            rss = {
                x.split(":")[0]: int(x.split()[1])
                for x in fields
                if x.startswith(("VmRSS:", "VmHWM:", "VmSwap:"))
            }
            with (OUT / "memory.jsonl").open("a") as f:
                write_line(
                    f,
                    dict(
                        time=time.time(),
                        pid=os.getpid(),
                        case=str(dest.relative_to(OUT)),
                        **rss,
                    ),
                )
            if counter >= chunk or rss["VmRSS"] + rss["VmSwap"] > 8 * 1024 * 1024:
                raise Recycle
        return result

    setattr(module, name, run)


def install(task):
    if not os.environ.get("RUA126_PROCESS_BATCH"):
        return
    if task == "sources":
        from . import common

        limit(common, "full_case", 2)
    elif task in ("teacher", "pilot"):
        from . import candidates

        limit(candidates, "branch", 3)
    elif task == "build":
        from . import coverage

        limit(coverage, "branch", 3)
    elif task in ("forks", "dev"):
        from . import evaluate

        limit(evaluate, "branch", 3)
        limit(evaluate, "full_case", 2)
