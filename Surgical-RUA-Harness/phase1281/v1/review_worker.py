"""Low-frequency CPU reviewer. Only reads published directories; never opens an unfinished episode."""

from .common import OUT, load, require
import sys, os, subprocess, time


def run():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only process")
    last = 0
    while True:
        status = load(OUT / "progress.json")
        n = status["committed"]
        done = status["stage"] in ("blocked", "verified", "paused")
        if n >= last + 2 or (done and n != last):
            subprocess.run([sys.executable, "-m", "phase1281.v1.receipt"], check=True)
            last = n
        if done:
            break
        time.sleep(45)


if __name__ == "__main__":
    run()
