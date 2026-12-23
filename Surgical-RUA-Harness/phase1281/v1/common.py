"""Phase 12.8 identifiers & IO. No simulator, model or driver imports."""

import hashlib
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = "20261222T121814Z"
START = 1797941894
OUT = ROOT / "outputs/phase12_8_1/v1" / RUN
P = ROOT / "outputs/phase12_8/v1/20261222T040921Z-r1"
V6 = ROOT / "outputs/phase12_6/v1"
ADAPTER = V6 / "training/R1/checkpoints/step-00000600"
R1 = "be15919681569ae3defb113bf5047c0b3d034d1e0530a1d49c026fa70be1861e"
SEEDS = tuple(range(12630000, 12630030))
PILOT = (12630007, 12630014, 12630019)


def require(test, message):
    if not test:
        raise RuntimeError(message)


def load(p):
    return json.loads(p.read_bytes())


def lines(p):
    with p.open("rb") as f:
        for line in f:
            yield json.loads(line)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sig(d):
    return hashlib.sha256(
        json.dumps(
            d,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def save(p, d):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + "." + str(os.getpid()) + ".tmp")
    tmp.write_text(json.dumps(d, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(p)


def once(p, d):
    if p.exists():
        require(sig(load(p)) == sig(d), "frozen value changed " + str(p))
    else:
        save(p, d)


def event(event, **data):
    obj = dict(utc_s=time.time(), pid=os.getpid(), event=event, **data)
    with (OUT / "events.jsonl").open("a") as f:
        f.write(
            json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
            + "\n"
        )
    print(time.strftime("%F %T"), event, data, flush=True)


def record(n):
    if n in SEEDS:
        return dict(
            seed=n,
            scene=load(V6 / f"scenes/new/{n}.json"),
            initial=load(V6 / f"initial/new/{n}.json"),
        )
    case = load(OUT / "scenes.json")["records"][str(n)]
    revision = OUT / "revision/reset.json"
    if revision.is_file():
        patch = next(d for d in load(revision) if d["seed"] == n)
        require(sig(case) == patch["old"], "source drift")
        for change in patch["diff"]:
            route = change["path"]
            require(
                route
                in (
                    "state/episode",
                    "state/suction/episode",
                    "state/collision/episode",
                ),
                "illegal override",
            )
            part = case["initial"]
            for key in route.split("/")[:-1]:
                part = part[key]
            require(
                part["episode"] == change["from"] and change["to"] == 2, "reset delta"
            )
            part["episode"] = change["to"]
        require(sig(case) == patch["new"], "independent reset drift")
    return case
