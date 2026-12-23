"""Small, atomic progress views. Never count probes, failed attempts or replays as decisions."""

import time
from statistics import mean, median

from .common import (
    OUT,
    SEEDS,
    START,
    TASKS,
    event,
    folder,
    load,
    once,
    require,
    save,
    sha,
    sig,
)
from .runtime import resources


def schedule(base):
    return [(n, "A") for n in SEEDS if n not in base["eligible"]] + TASKS


def read_rows():
    base = load(OUT / "baseline.json")
    data = {(x["seed"], "A"): x for x in base["rows"]}
    for n, g in schedule(base):
        p = folder(n, g, base)
        if (p / "complete.json").exists():
            marker = load(p / "complete.json")
            require(
                sha(p / "row.json") == marker["files"]["row.json"],
                "changed scene metrics",
            )
            row = load(p / "row.json")
            require((n, g) == (row["seed"], row["group"]), "wrong row")
            data[n, g] = row
    return data


def estimate(rows, tasks, active=None):
    observed = {
        g: [
            x["total_wall_s"] + x["replay_s"]
            for k, x in rows.items()
            if k in tasks and x["group"] == g
        ]
        for g in dict.fromkeys(g for n, g in tasks)
    }
    pending = [k for k in tasks if k not in rows]
    basis = {
        g: dict(n=len(x), mean_s=mean(x) if x else None) for g, x in observed.items()
    }
    eta = None
    if all(observed[g] for _, g in pending):
        eta = sum(basis[g]["mean_s"] for _, g in pending)
        if active:
            eta -= min(
                basis[active["group"]]["mean_s"],
                max(0, time.time() - active["start_s"]),
            )
    return dict(
        eta_s=eta,
        basis=basis,
        eta_note="同组已提交新轨迹与回放的均值，不含加载和复用。每组少于三场时波动大。",
        small_sample=any(len(x) < 3 for x in observed.values()),
    )


def update(rows, tasks, stage, active=None, errors=0):
    n = sum(k in rows for k in tasks)
    recent = sorted(
        (x for k, x in rows.items() if k in tasks), key=lambda x: x["commit_order"]
    )[-8:]
    q = [x["total_wall_s"] + x["replay_s"] for x in recent]
    save(
        OUT / "progress.json",
        dict(
            completed=len(rows),
            reused=150 - len(tasks),
            new_committed=n,
            active=active,
            pending=len(tasks) - n - int(bool(active)) - errors,
            errors=errors,
            total=150,
            inflight=int(bool(active)),
            stage=stage,
            elapsed_s=time.time() - START,
            updated_s=time.time(),
            recent_median_s=median(q) if q else None,
            resources=resources(),
            **estimate(rows, tasks, active),
        ),
    )


def paired(rows, seed):
    if not all((seed, g) in rows for g in "ABCDE"):
        return
    from .metrics import pairs

    out = OUT / f"paired/{seed}.json"
    sample = [rows[seed, g] for g in "ABCDE"]
    data = dict(seed=seed, rows=sample, differences=pairs(sample))
    require(
        len(data["differences"]) == 4 and not any(x["collision"] for x in sample),
        "panel failed",
    )
    if not out.exists():
        once(out, data)
        event(
            "paired",
            seed=seed,
            strict=[g for g in "ABCDE" if rows[seed, g]["strict"]],
            rounds=[x["rounds"] for x in sample],
            combos=sum(x["composite_calls"] for x in sample),
        )
    else:
        require(sig(load(out)) == sig(data), "different paired receipt")


def gate(rows, count):
    top = SEEDS[:count]
    data = [rows[n, g] for n in top for g in "ABCDE"]
    require(
        len(data) == 5 * count and all(not r["collision"] for r in data),
        "safety stop for accepted collision",
    )
    combos = sum(x["composite_calls"] for x in data if x["group"] in "CE")
    if not combos:
        require(
            load(OUT / "interface_probe/replay.json")["verified"]
            and all(
                x["tools"] == 18
                for x in load(OUT / "probes.json")["records"]
                if x["group"] in "CE"
            ),
            "failed adoption probe",
        )
    checks = []
    for n in top:
        require((OUT / f"paired/{n}.json").is_file(), "panel missing")
        for g in "BCDE":
            p = folder(n, g)
            checks.append(load(p / "audit.json"))
    require(
        len(checks) == 4 * count
        and all(x["verified"] and x["ok"] and x["same_guard"] for x in checks),
        "probe or physical replay failed",
    )
    path = OUT / f"acceptance/{count:02}.json"
    value = dict(
        seeds=top,
        commits=len(data),
        new=len(checks),
        combos=combos,
        groups={
            g: sum(int(x["strict"]) for x in data if x["group"] == g) for g in "ABCDE"
        },
        max_input=max(x["max_input"] for x in checks),
        verified=True,
        same_guard=True,
        max_gpu_gib=max(x["peak_gib"] for x in data),
        rows_digest=sig(data),
        checks="public replay and eligibility; no performance cutoff",
    )
    if not path.exists():
        once(path, value)
        event(
            "gate",
            scenes=count,
            **{
                k: value[k]
                for k in ("groups", "new", "combos", "max_input", "max_gpu_gib")
            },
        )
    else:
        require(sig(load(path)) == sig(value), "acceptance drift")
