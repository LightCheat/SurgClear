"""Phase 12.5 local CLI."""

import argparse
import fcntl
import traceback

from .common import OUT, ROOT
from .runner import journal, main_batch, manifest, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices="audit probes pilot freeze branch main status report video".split(),
    )
    ap.add_argument("--model", choices=["epoch_2", "epoch_3"], default="epoch_2")
    ap.add_argument("--arm", choices=["A", "F", "T", "FT"], default="A")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    stage = args.stage
    if stage == "status":
        return status()
    if stage == "report":
        from .report import render

        return render()
    OUT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "outputs/training/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if stage == "audit":
                from .audit import audit

                return audit()
            if stage == "probes":
                from .probes import run

                return run()
            if stage == "freeze":
                manifest(stage, create=True)
                return
            if stage == "video":
                from .video import video

                return video(args.model, args.arm, args.seed)
            main_batch(stage)
        except BaseException:
            journal("exception", stage=stage, detail=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
