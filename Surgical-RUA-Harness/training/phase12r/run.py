"""Resume Phase 12-R in stage order. No optimizer or training entry point."""

import os
import subprocess
import sys
from pathlib import Path


def run():
    root = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        MUJOCO_GL="egl",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    out = root / "outputs/sft_v2"
    out.mkdir(exist_ok=True, parents=True)
    for stage in (
        "history",
        "check",
        "batch",
        "independent",
        "split",
        "recovery",
        "risks",
        "dataset",
        "validate",
        "tests",
        "stats",
    ):
        print(stage, flush=True)
        cmd = [sys.executable, "-m", "training.phase12r." + stage]
        if stage == "tests":
            cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
        with (out / f"{stage}.log").open("a", encoding="utf8") as stream:
            subprocess.run(
                cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, cwd=root, env=env
            )


if __name__ == "__main__":
    run()
