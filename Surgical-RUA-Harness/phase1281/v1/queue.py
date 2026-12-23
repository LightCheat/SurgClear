"""Single GPU queue. Publish a directory only after scoring, replay and independent audit."""

import time
import traceback
from statistics import mean

from . import storage, fork
from .common import (
    START,
    OUT,
    P,
    PILOT,
    require,
    record,
    event,
    load,
    save,
    sha,
    once,
    lines,
    sig,
)
from .runtime import gpu, paused, collect, load_model
from .protocol import verify, key
from .metrics import scene
from .screen import choose


def tasks(cfg, selection=None):
    branch = [("branch", g, n) for g, n in cfg["branch_order"]]
    if selection is None:
        return branch
    arms = ["A", "D"] + ([selection["winner"]] if selection["winner"] else [])
    return branch + [
        ("fresh", g, s["seed"])
        for i, s in enumerate(cfg["fresh"])
        for j in range(len(arms))
        for g in [arms[(i + j) % len(arms)]]
    ]


def path(t):
    stage, g, n = t
    return OUT / stage / g / str(n)


def cached(cfg, seq):
    result = {}
    for t in seq:
        p = path(t)
        if not p.exists():
            continue
        storage.validate(p, key(cfg, *t))
        result[t] = load(p / "row.json")
    return result


def status(rows, seq, stage, active=None):
    a = [r for (s, _, _), r in rows.items() if s == "branch"]
    b = [r for (s, _, _), r in rows.items() if s == "fresh"]

    def eta(c, rem):
        return mean(r["job_s"] for r in c) * rem if c else None

    info = dict(
        stage=stage,
        committed=len(rows),
        branch=len(a),
        fresh=len(b),
        planned=len(seq),
        branch_eta_s=eta(a, 32 - len(a)),
        fresh_eta_s=eta(b, len(seq) - 32 - len(b)),
        basis="该批已验收单元实际处理时间均值乘剩余数量，含当前运行项。候选筛选前未计新场。",
        active=active,
        updated=time.time(),
        elapsed_s=time.time() - START,
        errors=int(stage == "blocked"),
    )
    save(OUT / "progress.json", info)


def prefix_match(left, right):
    a = load(left / "row.json")
    b = load(right / "row.json")
    k = a["trigger_k"] or a["rounds"]
    require(
        a["trigger_k"] == b["trigger_k"] and (a["trigger_k"] or b["rounds"] == k),
        "natural trigger drift",
    )
    from itertools import islice

    def digest(p):
        ds = list(islice(lines(p / "decisions.jsonl"), k))
        fields = (
            "command",
            "messages",
            "output",
            "feedback",
            "step",
            "start_s",
            "end_s",
            "frame_after",
            "context_audit",
        )
        feedback = [[x[name] for name in fields] for x in ds]
        images = [sha(p / x["image"]) for x in ds if x["image"]]
        post = list(islice(lines(p / "post.jsonl"), sum(x["executed"] for x in ds)))
        return sig([feedback, images, post])

    left_sig = digest(left)
    require(left_sig == digest(right), "natural prefix mismatch")
    return dict(k=k, digest=left_sig, triggered=bool(a["trigger_k"]), verified=True)


def gates(cfg, rows, seq):
    for i in (6, 32):
        if len(rows) >= i and not (OUT / f"gate_{i}.json").exists():
            proof = []
            for j in range(0, i, 2):
                a, b = seq[j : j + 2]
                x = load(path(a) / "snapshot.json")
                proof.append(
                    dict(seed=a[-1], **fork.compare(x, load(path(b) / "snapshot.json")))
                )
                if a[-1] in PILOT:
                    probe = OUT / "probes" / str(a[-1])
                    require(load(probe / "probe.json")["result"]["verified"], "probe")
                    fork.compare(x, load(probe / "snapshot.json"))
            once(OUT / f"gate_{i}.json", dict(proof=proof, commits=i, verified=True))
            event("gate", count=i)
    if len(rows) >= 32 and not (OUT / "selection.json").exists():
        baseline = [
            scene(P / "runs/D" / str(n), "D", n, cfg["triggers"][str(n)]["k"])
            for _, _, n in seq[:32:2]
        ]
        once(OUT / "historical.json", baseline)
        data = choose(baseline + [rows[t] for t in seq[:32]])
        data["source"] = {
            str(path(t).relative_to(OUT)): sha(path(t) / "complete.json")
            for t in seq[:32]
        }
        data["digest"] = sig(data)
        once(OUT / "selection.json", data)
        event("selected", winner=data["winner"])
    if (OUT / "selection.json").exists():
        s = load(OUT / "selection.json")
        require(
            s["digest"] == sig({k: v for k, v in s.items() if k != "digest"}),
            "selection drift",
        )
        for n in (x["seed"] for x in cfg["fresh"]):
            if s["winner"] and all(("fresh", g, n) in rows for g in ("D", s["winner"])):
                q = OUT / f"match/{n}.json"
                if not q.exists():
                    once(
                        q,
                        prefix_match(
                            path(("fresh", "D", n)), path(("fresh", s["winner"], n))
                        ),
                    )
        return tasks(cfg, s)
    return seq


def one(t, receipt, lazy, tick):
    from .execution import execute
    from .audit import audit_case
    from closed_loop.rollout import verify_replay

    st, g, n = t
    dst = path(t)
    p = OUT / "work" / st / g / str(n)
    case = record(n)
    state = storage.recover(p, receipt)
    begin = time.time()
    k = receipt["k"]
    if state == "run":
        model = lazy()
        p.mkdir(parents=True, exist_ok=False)
        save(p / "cache_key.json", receipt)
        execute(p, case, g, model, receipt, tick, k)
        storage.lock_score(p, receipt)
        event("scored", task=t, score=sha(p / "score.json"))
    elif state == "replay":
        event("recover_scored", task=t)
    tick(None, None)
    if state != "committed":
        if not (p / "replay.json").exists():
            rp = verify_replay(p, case)
            require(rp["verified"] and rp["same_guard"], "physical replay")
            save(p / "replay.json", rp)
        start = time.time()
        audit = audit_case(p, g, k)
        row = audit["row"].copy()
        require(audit["verified"] and not row["collision"], "technical safety fault")
        once(p / "audit.json", audit)
        if not (p / "row.json").exists():
            row.update(audit_s=time.time() - start, job_s=time.time() - begin)
            save(p / "row.json", row)
        storage.commit(p, receipt)
    dst.parent.mkdir(exist_ok=True, parents=True)
    p.rename(dst)
    return load(dst / "row.json")


def batch():
    cfg = verify()
    seq = tasks(
        cfg, load(OUT / "selection.json") if (OUT / "selection.json").exists() else None
    )
    for n in PILOT:
        p = OUT / "probes" / str(n)
        m = load(p / "complete.json")
        require(
            m["key"] == key(cfg, "probe", "D", n)
            and all(m["checks"].values())
            and all(sha(p / f) == v for f, v in m["files"].items()),
            "probe validation",
        )
    rows = cached(cfg, seq)
    seq = gates(cfg, rows, seq)
    model = None

    def lazy():
        nonlocal model
        if model is None:
            model = load_model()
        return model

    made = 0
    while len(rows) < len(seq):
        if paused():
            status(rows, seq, "paused")
            event("paused", done=len(rows))
            return
        t = next(t for t in seq if t not in rows)
        if t not in seq[:6]:
            require((OUT / "gate_6.json").is_file(), "pilot first")
        active = dict(task=t, start=time.time(), round=0, requests=0)

        def tick(i, calls):
            if i is not None:
                active.update(round=i, requests=calls)
            status(rows, seq, "running" if i is not None else "replay", active)

        try:
            event("begin", task=t)
            tick(0, 0)
            r = one(t, key(cfg, *t), lazy, tick)
            rows[t] = r
            made += 1
            event(
                "committed",
                task=t,
                number=len(rows),
                strict=r["strict"],
                clearance=r["clearance"],
                rounds=r["rounds"],
                generated=r["suffix_rounds"],
                wall=r["job_s"],
                reason=r["reason"],
                marker=sha(path(t) / "complete.json"),
            )
            seq = gates(cfg, rows, seq)
            status(rows, seq, "committed")
            mem, low = collect()
            event("resources", **mem)
        except BaseException:
            event(
                "fault",
                task=t,
                trace=traceback.format_exc(),
                duration=time.time() - active["start"],
            )
            status(rows, seq, "blocked", active)
            raise
        if len(rows) < len(seq) and (made >= 6 or low or gpu()["others"]):
            event("recycle", count=made, low=low)
            raise SystemExit(85)
    status(rows, seq, "verified")
    event("complete", count=len(rows))
