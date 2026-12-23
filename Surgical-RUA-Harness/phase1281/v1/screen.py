"""Pre-registered engineering screens; score only verified complete paired cases."""

from statistics import mean
from .common import require
from .metrics import paired


def screen(baseline, candidate, branch):
    n = 16 if branch else 12
    require(len(candidate) == len(baseline) == n, "incomplete screen")
    contrast = paired(baseline, candidate)
    source = {x["seed"]: x for x in baseline}

    def issues(x):
        return x["safety_stop"] or x["emergency"] or x["forced"]

    extra = [
        x["seed"] for x in candidate if issues(x) and not issues(source[x["seed"]])
    ]
    require(not branch or sum(x["strict"] for x in baseline) == 7, "reference")
    conditions = dict(
        net=contrast["net"] >= 1,
        clearance=contrast["delta_clearance"]["difference"] >= -0.02,
        safe=not any(x["collision"] for x in candidate) and not extra,
        claims=not any(x["claim"] and not x["strict"] for x in candidate),
    )
    if branch:
        conditions.update(rescue=contrast["gained"] >= 2, retain=contrast["both"] >= 6)
    return dict(
        pass_all=all(conditions.values()),
        gates=conditions,
        paired=contrast,
        additional_stops=extra,
        mean_clearance=mean(r["clearance"] for r in candidate),
        strict=sum(r["strict"] for r in candidate),
        exhausted=sum(r["request_limit"] for r in candidate),
        suffix_rounds=sum(r["suffix_rounds"] for r in candidate),
    )


def choose(rows):
    groups = {g: [r for r in rows if r["group"] == g] for g in ("D", "D1", "D2")}
    r = {g: screen(groups["D"], groups[g], True) for g in ("D1", "D2")}
    order = sorted(
        (g for g in r if r[g]["pass_all"]),
        key=lambda g: (-r[g]["strict"], r[g]["exhausted"], r[g]["suffix_rounds"], g),
    )
    return dict(winner=order[0] if order else None, criteria=r, ranking=order)


def recommend(rows):
    groups = {
        g: [r for r in rows if r["group"] == g] for g in {r["group"] for r in rows}
    }
    checks = {"D-A": screen(groups["A"], groups["D"], False)}
    best = "D" if checks["D-A"]["pass_all"] else "A"
    for alt in sorted(groups.keys() - {"A", "D"}):
        for b in ("A", "D"):
            checks[alt + "-" + b] = screen(groups[b], groups[alt], False)
        if checks[alt + "-D"]["pass_all"] and checks[alt + "-" + best]["pass_all"]:
            best = alt
    return best, checks
