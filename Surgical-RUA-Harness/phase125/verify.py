"""Check archived and recorded responses independently from the report."""

import json
import subprocess

from .common import (
    OUT,
    ROOT,
    check_original,
    ensure,
    load,
    raw,
    sealed,
    sha,
)
from .runner import path_for, spec


def main():
    main, debug = check_original()
    frozen = load(OUT / "freeze.json")
    ensure(
        frozen["protocol"] == json.loads(json.dumps(spec(main, debug))),
        "experiment source drift",
    )

    def check(x):
        return [
            x["messages"],
            x["command"],
            x["output"]["token_hash"],
            x["feedback"],
            x["frame_before"],
            x["frame_after"],
            x["start_s"],
            x["end_s"],
        ]

    pairs = []
    for b in load(OUT / "branch_summary.json")["records"]:
        ground = path_for("main", "epoch_2", "F" if b["arm"] == "B" else "A", b["seed"])
        other = ROOT / b["path"]
        a, c = raw(ground), raw(other)
        pairs.append(
            dict(
                seed=b["seed"],
                arm=b["arm"],
                matches_main=len(a) == len(c)
                and all(check(u) == check(v) for u, v in zip(a, c)),
            )
        )
    videos = []
    for p in sorted((OUT / "video").glob("*.mp4")):
        m = load(p.with_suffix(".json"))
        ensure(sha(p) == m["video"] and m["replay"]["verified"], "movie mismatch")
        result = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=width,height,nb_frames,duration,codec_name",
                    "-of",
                    "json",
                    str(p),
                ]
            )
        )
        videos.append(dict(path=p.name, **result))
    safety = {}
    for stage in ("main", "branch", "pilot"):
        inspections = [load(f) for f in (OUT / stage).glob("*/*/*/safety.json")]
        ensure(
            all(r["clock_ok"] and r["expected"] == r["states"] for r in inspections),
            "clock",
        )
        safety[stage] = dict(
            verified=len(inspections),
            states=sum(x["states"] for x in inspections),
            min_sweep_m=min(x["swept_lower_m"] for x in inspections),
        )
    sealed(
        OUT / "verified.json",
        dict(
            matching=sum(p["matches_main"] for p in pairs),
            pairs=pairs,
            videos=videos,
            safety=safety,
        ),
    )
    print(
        "main/branch agreement", sum(p["matches_main"] for p in pairs), videos, safety
    )


if __name__ == "__main__":
    main()
