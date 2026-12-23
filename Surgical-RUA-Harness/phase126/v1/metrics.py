"""Outcome reader only. Never imported by the student or demonstration policy."""

from collections import Counter
from itertools import combinations
from statistics import mean, median

import numpy as np
from scipy.stats import binomtest

from phase125.geometry import same
from phase125.metrics import observe

from .common import CONFIG, LIMITS, ensure, load, sha, signature
from .train import NAMES

EPS = LIMITS["effective_gt_ml"]
THRESHOLD = LIMITS["threshold"]


def ratio(a, b):
    return a / b if b else None


def count(a, b):
    return dict(n=int(a), N=int(b), rate=ratio(a, b))


def distribution(z):
    z = [float(v) for v in z if v is not None]
    return (
        dict(
            n=len(z),
            mean=mean(z),
            median=median(z),
            min=min(z),
            max=max(z),
            p95=float(np.percentile(z, 95)),
        )
        if z
        else dict(n=0, mean=None, median=None, min=None, max=None, p95=None)
    )


def recovery(t, index, strict):
    pivot = t[index - 1]
    after = t[index:]
    need = pivot["ratio"] < THRESHOLD
    gain = next((x for x in after if x["gain_ml"] > EPS), None)
    first = next((x for x in after if x["eligible"]), None)
    seen = set()
    fresh = None
    for x in after:
        if x["new_image"]:
            seen.add(x["frame_after"])
        if x["tool"] == "detect_blood" and x["ok"] and x["frame_after"] in seen:
            fresh = x
            break
    advances = (
        gain
        if need
        else min(
            [x for x in [fresh, gain] if x], key=lambda x: x["round"], default=None
        )
    )
    # Extra reads, waits, retreat, receipt of another rejection and an empty
    # pump alone are not task progress. Count all sent tools including the gain.
    run = longest = 0
    seen = set()
    for x in after:
        if x["new_image"]:
            seen.add(x["frame_after"])
        if not x["executed"]:
            continue
        if x["gain_ml"] > EPS or (
            x["ratio"] >= THRESHOLD
            and x["tool"] == "detect_blood"
            and x["ok"]
            and x["frame_after"] in seen
        ):
            run = 0
            seen.discard(x["frame_after"])
        else:
            run += 1
            longest = max(longest, run)
    result = dict(
        pivot=index,
        exposed=True,
        need=need,
        before_ratio=pivot["ratio"],
        recovery_error=pivot["feedback"].get("error"),
        initial_request=pivot["tool"],
        motion_after=bool(first),
        changed=(not same(pivot["goal"], first["goal"]))
        if first and pivot.get("goal")
        else None,
        moved_after=any(x["moved"] for x in after),
        gain_after=bool(gain),
        verified_after=bool(fresh),
        task_progress=advances is not None,
        progress_calls=sum(
            x["executed"] for x in after if x["round"] <= advances["round"]
        )
        if advances
        else None,
        longest_no_progress=longest,
        post_calls=sum(x["executed"] for x in after),
        post_gain_ml=sum(x["gain_ml"] for x in after),
        recovered=bool(strict and (gain if need else fresh)),
    )
    return result


def diagnose(p, group, split, reference=None):
    m, t = observe(p)
    before = load(p / "score.json")
    score = load(p / "metrics.json")
    ensure(
        all(v == score[k] for k, v in before.items())
        and before["before_cleanup"]["pump"] == t[-1]["pump"]
        and before["before_cleanup"]["tcp"] == t[-1]["actual"],
        "score timing",
    )
    ensure(load(p / "replay.json")["verified"], "unverified rollout")
    base = 0
    origin = None
    if reference:
        a = load(reference / "audit.json")
        base = a["fork"]
        snap = load(p / "at_fork.json")
        ensure(
            signature(snap) == signature(load(reference / "at_fork.json")),
            "different initial state",
        )
        origin = a["outcome"]
    suffix = t[base:]
    failures = [x for x in suffix if x.get("reject")]
    pivot = base or (failures[0]["round"] if failures else None)
    requests = sum(x["eligible"] for x in suffix)
    repeats = sum(x["repeat"] for x in failures)
    m.update(
        model=group,
        split=split,
        seed=score["seed"],
        branch=p.name if reference else None,
        source=sha(p / "complete.json"),
        reused=(group == "B0" and split == "old"),
        teacher=origin,
        exposed=False,
        safe_unable=bool(
            m["unable"]
            and m["home"]
            and m["off"]
            and not m["forced"]
            and not m["safety_stop"]
            and not m["collision"]
        ),
        budget=m["end"] in ("request_limit", "round_limit", "time_limit"),
        sim_limit=m["end"] == "time_limit",
        calls_limit=m["end"] in ("request_limit", "round_limit"),
        motion_requests=requests,
        refusals=len(failures),
        no_progress_repeat=repeats,
        refusal_rate=ratio(len(failures), requests),
        repeat_rate=ratio(repeats, len(failures)),
        no_motion=requests == 0,
        gate_terminated=bool(score["safety_stopped"]),
        overall_contact=bool(m["collision"]),
        first_gain=next((x["round"] for x in suffix if x["gain_ml"] > EPS), None),
        voluntary_off=any(
            x["ok"]
            and x["tool"] == "set_suction"
            and not x["cmd"]["arguments"]["enabled"]
            for x in suffix
        ),
        voluntary_retreat=any(x["ok"] and x["tool"] == "retreat" for x in suffix),
        terminal_report=bool(m["claim"] or m["unable"]),
        early_unable=bool(m["unable"] and not m["reached"]),
        clean_no_reject=not bool(failures),
    )
    if pivot:
        m.update(recovery(t, pivot, m["strict"]))
    if reference:
        from .common import raw

        logs = raw(p)[base:]
        m.update(
            full_calls=m["calls"],
            full_sim_s=m["sim_s"],
            full_path=m["tcp_m"],
            full_wall_s=m["wall_s"],
            calls=sum(x["executed"] for x in suffix),
            rounds=len(logs),
            sim_s=m["sim_s"] - snap["physical"]["sim_s"],
            tcp_m=m["tcp_m"] - snap["physical"]["path"],
            wall_s=sum(x["latency_s"] + x["execution_s"] for x in logs),
            tokens=sum(x["output"]["input_tokens"] for x in logs),
            generated=sum(x["output"]["generated_tokens"] for x in logs),
        )
    if m["strict"]:
        failure = "strict"
    elif m["gate_terminated"] or m["safety_stop"]:
        failure = "execution_stop"
    elif m["wrong"]:
        failure = "false_claim"
    elif m["unable"]:
        failure = "unable_below90" if not m["reached"] else "unable_after90"
    elif m["budget"]:
        failure = m["end"]
    elif m["stalled"]:
        failure = "loop_after90" if m["reached"] else "loop_below90"
    elif m["legacy"]:
        failure = "missing_review_or_report"
    else:
        failure = m["end"]
    m["failure"] = failure
    return m, t


def efficiency(items):
    return dict(
        n=len(items),
        **{
            k: distribution([a[k] for a in items])
            for k in (
                "calls",
                "rounds",
                "tcp_m",
                "sim_s",
                "wall_s",
                "tokens",
                "generated",
                "inference_s",
                "peak_gib",
            )
        },
    )


def selected(d, k):
    return count(
        sum(bool(x[k]) for x in d if x.get(k) != None), sum(x.get(k) != None for x in d)
    )


def statistics(d, shared):
    exposed = [x for x in d if x["exposed"]]
    need = [x for x in exposed if x["need"]]
    enough = [x for x in exposed if not x["need"]]
    moves = sum(x["motion_requests"] for x in d)
    ref = sum(x["refusals"] for x in d)
    rep = sum(x["no_progress_repeat"] for x in d)

    def rec(a):
        return dict(
            n=len(a),
            **{
                k: selected(a, k)
                for k in (
                    "motion_after",
                    "changed",
                    "moved_after",
                    "gain_after",
                    "task_progress",
                    "verified_after",
                    "recovered",
                    "strict",
                    "safe_unable",
                    "budget",
                )
            },
            time_to_progress=distribution([x["progress_calls"] for x in a]),
            max_streak=distribution([x["longest_no_progress"] for x in a]),
            no_progress=[x["seed"] for x in a if not x["task_progress"]],
            not_recovered=[x["seed"] for x in a if not x["recovered"]],
        )

    return dict(
        n=len(d),
        rates={
            k: selected(d, k)
            for k in (
                "strict",
                "legacy",
                "success",
                "reached",
                "safe_unable",
                "wrong",
                "claim",
                "forced",
                "budget",
                "calls_limit",
                "sim_limit",
                "gate_terminated",
                "overall_contact",
                "safety_stop",
                "zero",
                "exposed",
                "no_motion",
                "voluntary_off",
                "voluntary_retreat",
                "home",
                "terminal_report",
                "review",
                "early_unable",
                "stalled",
            )
        },
        per_scene={
            k: distribution([x[k] for x in d])
            for k in (
                "clearance",
                "motion_requests",
                "refusals",
                "no_progress_repeat",
                "refusal_rate",
                "repeat_rate",
            )
        },
        clearance=distribution([x["clearance"] for x in d]),
        refused=count(ref, moves),
        repeated=count(rep, ref),
        failures=Counter(x["failure"] for x in d),
        recovery=dict(all=rec(exposed), below90=rec(need), already90=rec(enough)),
        efficiency=dict(
            all=efficiency(d),
            strict=efficiency([x for x in d if x["strict"]]),
            shared=efficiency([x for x in d if x["seed"] in shared]),
        ),
        wrong_per_claim=selected([x for x in d if x["claim"]], "wrong"),
        teacher_unable=rec([x for x in d if x.get("teacher") == "unable"]),
        teacher_completed=rec([x for x in d if x.get("teacher") == "completed"]),
    )


def interval(delta):
    if not delta:
        return None
    z = np.array(delta, float)
    idx = np.random.default_rng(CONFIG["bootstrap_seed"]).integers(
        len(z), size=(CONFIG["bootstrap"], len(z))
    )
    return dict(
        n=len(z),
        difference=float(z.mean()),
        ci95=np.quantile(z[idx].mean(axis=1), [0.025, 0.975]).tolist(),
    )


def pair(x, y):
    ensure(set(x) == set(y), "unpaired seeds")
    diffs = []
    for n in sorted(x):
        a = x[n]
        b = y[n]
        result = (
            ("both" if b["strict"] else "lost")
            if a["strict"]
            else ("gained" if b["strict"] else "neither")
        )
        diffs.append(
            dict(
                seed=n,
                result=result,
                before=a["model"],
                after=b["model"],
                delta_strict=int(b["strict"]) - int(a["strict"]),
                delta_clearance=b["clearance"] - a["clearance"],
                delta_calls=b["calls"] - a["calls"],
                delta_refusals=b["refusals"] - a["refusals"],
                delta_repeat=b["no_progress_repeat"] - a["no_progress_repeat"],
                common_exposure=bool(a["exposed"] and b["exposed"]),
                both_need=bool(a.get("need") and b.get("need")),
                no_reject=not (a["refusals"] or b["refusals"]),
            )
        )
    freq = Counter(r["result"] for r in diffs)
    discord = freq["gained"] + freq["lost"]
    both = [r["seed"] for r in diffs if r["result"] == "both"]
    effects = {}
    for field, scope in [
        ("strict", "common_exposure"),
        ("strict", "no_reject"),
        ("recovered", "common_exposure"),
        ("gain_after", "both_need"),
        ("recovered", "both_need"),
    ]:
        effects[scope + "_" + field] = interval(
            [
                int(y[r["seed"]][field]) - int(x[r["seed"]][field])
                for r in diffs
                if r[scope]
            ]
        )
    return dict(
        **{k: freq[k] for k in ["both", "neither", "gained", "lost"]},
        mcnemar_p=float(binomtest(freq["gained"], discord).pvalue) if discord else 1.0,
        shared=dict(
            before=efficiency([x[n] for n in both]),
            after=efficiency([y[n] for n in both]),
        ),
        conditional=effects,
        **{
            k: interval([r[k] for r in diffs])
            for k in (
                "delta_strict",
                "delta_clearance",
                "delta_calls",
                "delta_refusals",
                "delta_repeat",
            )
        },
    ), diffs


def summarize(table):
    panels = {
        name: {r["seed"]: r for r in table if r["model"] == name} for name in NAMES
    }
    ensure(len(table) == 3 * len(panels["B0"]), "duplicate source in panel")
    shared = set.intersection(
        *[set(n for n, x in z.items() if x["strict"]) for z in panels.values()]
    )
    data = {name: statistics(list(p.values()), shared) for name, p in panels.items()}
    comparisons = {}
    pairs = []
    for x, y in combinations(NAMES, 2):
        comparisons[x + "_" + y], d = pair(panels[x], panels[y])
        pairs.extend(d)
    return dict(models=data, paired=comparisons, common=sorted(shared)), pairs
