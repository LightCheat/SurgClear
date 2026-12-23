"""Phase 12.8 identifiers & IO. No simulator, model or driver imports."""

import hashlib
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = "20261222T040921Z-r1"
OUT = ROOT / "outputs/phase12_8/v1" / RUN
P = ROOT / "outputs/phase12_6/v1"
ADAPTER = P / "training/R1/checkpoints/step-00000600"
R1 = "be15919681569ae3defb113bf5047c0b3d034d1e0530a1d49c026fa70be1861e"
SEEDS = tuple(range(12630000, 12630030))
SWITCH = {
    g: dict(state=g in "BE", composite=g in "CE", progress=g in "DE") for g in "ABCDE"
}
TASKS = [
    (s, g) for j, s in enumerate(SEEDS) for g in ("EBCD"[j % 4 :] + "EBCD"[: j % 4])
]
START = 1797912561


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


def folder(seed, group, baseline=None):
    require(seed in SEEDS and group in SWITCH, "outside development protocol")
    if (
        group == "A"
        and seed
        in (baseline if baseline is not None else load(OUT / "baseline.json"))[
            "eligible"
        ]
    ):
        return P / "development/new/R1" / str(seed)
    return OUT / "runs" / group / str(seed)


def record(seed):
    require(seed in SEEDS, "development only")
    return dict(
        seed=seed,
        initial=load(P / f"initial/new/{seed}.json"),
        scene=load(P / f"scenes/new/{seed}.json"),
    )
