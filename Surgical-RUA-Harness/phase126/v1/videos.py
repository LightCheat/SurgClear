"""Verified dual-view renders using the original simulation replay reader."""

import subprocess
from unittest.mock import patch

from phase125 import video

from .common import OUT, ensure, load, sealed, sha
from .evaluate import NAMES, dev_path, fork_path
from .report import RESULT


def selections():
    pool = []
    for split in ["new", "branches", "old"]:
        pool += load(RESULT / split / "scenes.json")
    classes = {
        "restored": lambda m: (
            m.get("recovered")
            and m.get("need")
            and m.get("gain_after")
            and m.get("initial_request") in ("move_to_pose", "move_relative")
        ),
        "unable": lambda m: m["safe_unable"],
        "failed": lambda m: not (m["strict"] or m["safe_unable"]),
    }
    groups = {}
    for item in pool:
        groups.setdefault((item["split"], item["seed"]), []).append(item)
    used = set()
    for kind, f in classes.items():
        found = [m for m in pool if f(m)]
        if not found:
            print("No verified example", kind)
            continue

        def rank(m):
            k = (m["split"], m["seed"])
            return (
                k in used,
                m["model"] != "R1",
                m["split"] == "old",
                m["split"] == "branches",
                len({i["failure"] for i in groups[k]}) < 2,
                not m.get("need"),
                m["seed"],
            )

        m = min(found, key=rank)
        used.add((m["split"], m["seed"]))
        yield dict(
            example=kind,
            group=m["model"],
            seed=m["seed"],
            split=m["split"],
            branch=m.get("branch"),
        )


def create():
    selected = list(selections())
    sealed(RESULT / "video_cases.json", selected)
    for item in selected:
        n = item["seed"]
        split = item["split"]
        for g in NAMES:
            p = (
                fork_path(g, item["branch"])
                if item["branch"]
                else dev_path(g, split, n)
            )
            ensure(
                load(p / "metrics.json")["seed"] == n
                and load(p / "replay.json")["verified"],
                "video provenance",
            )
            with (
                patch.object(video, "OUT", OUT),
                patch.object(video, "scenarios", lambda: {n}),
                patch.object(video, "path_for", lambda *args: p),
            ):
                video.video(g, split, n)
            v = OUT / "video" / f"{g}_{split}_{n}.mp4"
            ensure(sha(v) == load(v.with_suffix(".json"))["video"], "video integrity")
            subprocess.run(
                ["ffmpeg", "-v", "error", "-xerror", "-i", str(v), "-f", "null", "-"],
                check=True,
            )
