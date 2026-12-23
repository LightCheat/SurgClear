"""Serial GPU worker. Each commit includes a frozen score and an independent physical replay."""

import time
import traceback

from . import storage
from .common import OUT, SEEDS, event, folder, load, once, record, require, save, sha
from .progress import gate, paired, read_rows, schedule, update
from .protocol import key, verify
from .runtime import collect, gpu, load_model, paused


def validate_all(manifest, base, deep=True):
    for n, g in schedule(base):
        p = folder(n, g, base)
        if (p / "complete.json").exists():
            marker = load(p / "complete.json")
            require(marker["key"] == key(manifest, n, g), "incompatible completed task")
            if deep:
                storage.validate(p, marker["key"])


def one(n, g, p, k, lazy, tick, order):
    from closed_loop.rollout import verify_replay

    from .audit import check
    from .execution import execute
    from .metrics import scene

    data = record(n)
    state = storage.recover(p, k)
    if state == "committed":
        return load(p / "row.json")
    if state == "run":
        model = lazy()
        p.mkdir(parents=True, exist_ok=False)
        save(p / "cache_key.json", k)
        execute(p, data, g, model, k, tick)
        storage.lock_score(p, k)
        event("scored", seed=n, group=g, score=sha(p / "score.json"))
    else:
        event("replay_only", seed=n, group=g)
    tick(None, None)
    if not (p / "replay.json").exists():
        result = verify_replay(p, data)
        require(result["verified"] and result["same_guard"], "physical replay")
        save(p / "replay.json", result)
    a = check(p, g, n)
    row = scene(p, g, n)
    require(
        a["ok"] and a["strict"] == row["strict"] and not row["collision"],
        "technical failure",
    )
    once(p / "audit.json", a)
    row["commit_order"] = order
    once(p / "row.json", row)
    marker = storage.commit(p, k)
    event(
        "committed",
        seed=n,
        group=g,
        marker=marker,
        strict=row["strict"],
        reason=row["reason"],
        rounds=row["rounds"],
        requests=row["requests"],
        combos=row["composite_calls"],
        seconds=row["total_wall_s"],
        replay=row["replay_s"],
        order=order,
    )
    return row


def batch():
    m = verify()
    b = load(OUT / "baseline.json")
    tasks = schedule(b)
    validate_all(m, b, deep=False)
    rows = read_rows()
    for s in SEEDS:
        if all((s, g) in rows for g in "ABCDE"):
            paired(rows, s)

    def gates():
        for q in (1, 6, 18, 30):
            if all((s, g) in rows for s in SEEDS[:q] for g in "ABCDE"):
                gate(rows, q)

    gates()
    model = None

    def lazy():
        nonlocal model
        if model is None:
            model = load_model()
        return model

    made = 0
    for order, (n, g) in enumerate(tasks, 1):
        if (n, g) in rows:
            continue
        if paused():
            update(rows, tasks, "paused")
            event("paused", next=[n, g])
            return
        if n >= SEEDS[6] and g != "A":
            require((OUT / "acceptance/06.json").exists(), "pilot required")
        if n > SEEDS[0] and g != "A":
            require((OUT / "acceptance/01.json").exists(), "first panel required")
        p = folder(n, g, b)
        active = dict(seed=n, group=g, start_s=time.time(), round=0, requests=0)
        event("begin", order=order, **active)

        def tick(i, calls):
            if i is not None:
                active.update(round=i, requests=calls)
            active["elapsed_s"] = time.time() - active["start_s"]
            active["gpu"] = gpu()
            update(rows, tasks, "running" if i is not None else "replay", active)

        try:
            tick(0, 0)
            row = one(n, g, p, key(m, n, g), lazy, tick, order)
            rows[n, g] = row
            made += 1
            paired(rows, n)
            gates()
            mem, low = collect()
            update(rows, tasks, "committed")
            event("resources", seed=n, group=g, **mem)
        except BaseException:
            event("fault", seed=n, group=g, detail=traceback.format_exc())
            update(rows, tasks, "blocked", errors=int((n, g) not in rows))
            raise
        if paused():
            update(rows, tasks, "paused")
            event("paused", committed=len(rows))
            return
        if len(rows) < 150 and (made >= 6 or low or gpu()["others"]):
            event("recycle", committed=len(rows), batch=made, resource_threshold=low)
            raise SystemExit(85)
    require(len(rows) == 150 and (OUT / "acceptance/30.json").is_file(), "unfinished")
    update(rows, tasks, "verified")
    event("complete", committed=len(rows))
