"""Post-hoc read-only checks. No change to any rollout or frozen decision contract."""

from collections import Counter, defaultdict
from itertools import combinations

from closed_loop.review import reviewed
from phase125.common import table

from .common import (
    OUT,
    ROOT,
    TRAIN,
    csvout,
    ensure,
    load,
    raw,
    readplan,
    rows,
    sealed,
    sha,
)
from .data import DATABASE
from .metrics import count, distribution, interval
from .report import RESULT
from .train import NAMES


def training():
    visits = table(TRAIN / "R1/visits.csv")
    grad = defaultdict(list)
    for r in visits:
        if r["source"] == "special":
            grad[r["id"]].append(float(r["gradient_probe"]))
    trace = table(DATABASE / "special_train/trace.csv")
    info = defaultdict(list)
    report = []
    for row in trace:
        g = grad[row["id"]]
        entry = dict(
            id=row["id"],
            seed=row["seed"],
            branch=row["branch"],
            label=row["rationale"],
            initial=row["initial_tool"],
            first=int(row["step"]) == int(row["fork"]) + 1,
            round=row["step"],
            visits=len(g),
            nonzero=sum(a > 0 for a in g),
            gradients=g,
            supervised_tokens=int(row["supervised"]) * len(g),
        )
        for k in [
            "all",
            "reason/" + row["rationale"],
            "target/" + row["detail"],
            "initial/" + row["initial_tool"],
            "outcome/" + row["outcome"],
            "stage/" + row["stage"],
        ]:
            info[k].append(entry)
        if entry["first"]:
            info["first_decision"].append(entry)
        report.append(entry)
    output = {
        k: dict(
            labels=len(v),
            unique_sampled=sum(x["visits"] > 0 for x in v),
            visits=sum(x["visits"] for x in v),
            nonzero=sum(x["nonzero"] for x in v),
            tokens=sum(x["supervised_tokens"] for x in v),
        )
        for k, v in info.items()
    }
    ensure(
        output["all"]["visits"] == 1440 and output["all"]["nonzero"] == 1440,
        "untracked gradient",
    )
    csvout(RESULT / "gradient_trace.csv", report)
    return output


def intake(episode):
    start = episode.get("pivot") if episode["split"] == "branches" else 0
    p = ROOT / episode["path"]
    score = load(p / "score.json")
    log = raw(p)
    tail = log[start:]
    requests = sum("name" in (x["command"] or {}) for x in tail)
    ensure(
        score["requests"]
        == requests + sum("name" in (x["command"] or {}) for x in log[:start]),
        "request ledger mismatch",
    )
    safety = load(p / "safety.json")
    events = Counter(a["kind"] for a in safety["events"])
    ensure(safety["clock_ok"], "guard clock")
    switch = [
        a
        for a in log
        if a["executed"]
        and a["feedback"].get("ok")
        and a["command"]["name"] == "set_suction"
    ]
    opened = [a["round"] for a in switch if a["command"]["arguments"]["enabled"]]
    off = [a["round"] for a in switch if not a["command"]["arguments"]["enabled"]]
    last_on = max(opened, default=0)
    last_off = next((a for a in off if a > last_on), None)
    exact = reviewed(log, last_off)
    visible = [
        x["feedback"]["visible_pixels"]
        for x in log
        if x["executed"]
        and x["command"]["name"] == "detect_blood"
        and x["feedback"].get("ok")
    ]
    detect = next(
        (
            x["feedback"]["visible_pixels"]
            for x in log[::-1]
            if x["executed"]
            and x["command"]["name"] == "detect_blood"
            and x["feedback"].get("ok")
        ),
        None,
    )
    last = tail[-1]
    stages = Counter(
        x["feedback"].get("error") for x in tail if not x["feedback"]["ok"]
    )
    prefix = log[:start]
    if start:
        ensure(
            reviewed(log, start) == episode["verified_after"], "fresh frame mismatch"
        )
    threshold = episode["threshold_round"]
    next_commands = [x for x in tail if threshold and x["round"] > threshold]
    accepted = sum(t["collision"]["collision"] for t in rows(p / "post.jsonl"))
    ensure(accepted == episode["collision"], "contact mismatch")
    return dict(
        split=episode["split"],
        model=episode["model"],
        seed=episode["seed"],
        strict=episode["strict"],
        outcome=episode["failure"],
        requests=requests,
        attempted_moves=sum(
            (x["command"] or {}).get("name") in ("move_to_pose", "move_relative")
            for x in tail
        ),
        moves_at_controller=episode["motion_requests"],
        tools=sum(x["executed"] for x in tail),
        invalid_requests=requests - episode["calls"],
        full_active_off=bool(last_on and last_off and last_off > last_on),
        full_retreat_after_on=bool(
            episode["last_retreat"] and episode["last_retreat"] > last_on and last_on
        ),
        full_valid_reinspection=bool(last_on and exact),
        suffix_opened=any(i > start for i in opened),
        last_detection_pixels=detect,
        visible_start=visible[0] if visible else None,
        total_pump_starts=len(opened),
        threshold=threshold,
        after90=sum(x["executed"] for x in next_commands),
        after90_moves=sum(
            x["executed"] and x["command"]["name"] in ("move_relative", "move_to_pose")
            for x in next_commands
        ),
        final_command=last["command"],
        final_reply=last["feedback"].get("error"),
        reason=score["reason"],
        reported=score["model_finish"],
        failure_codes=dict(stages),
        rollbacks=events["rollback"],
        accepted_contact=accepted,
        contacts_flag=bool(score["flags"].get("live_contact")),
        balance_error_ml=score["balance_error_ml"],
        time_s=score["sim_seconds"],
        before_cleanup=score["conditions"],
        stage=last["feedback"].get("failure_stage"),
        source=episode.get("branch"),
        prior_request=prefix[-1]["command"] if prefix else None,
    )


def paired_states(d):
    cohorts = {}

    def add(k, r):
        cohorts.setdefault(k, []).append(r)

    for x in d:
        a = load(OUT / "teacher/validation" / x["branch"] / "audit.json")
        add("all", x)
        add("teacher_" + a["outcome"], x)
        add("below90" if x["need"] else "already90", x)
        add("natural" if a["natural"] else "boundary", x)
        if a["reject_guarded"]:
            add("motion", x)
            if x["need"]:
                add("motion_below90", x)
        if a["tool"] == "move_relative":
            add("relative", x)
            add("relative_follow" if a["after_intake"] else "relative_first", x)
            if x["need"]:
                add("relative_below90", x)
        if a["tool"] == "detect_blood":
            add("stale", x)
    results = {}
    for k, cohort in cohorts.items():
        z = {}
        for name in NAMES:
            v = [x for x in cohort if x["model"] == name]
            z[name] = {
                a: count(sum(bool(x[a]) for x in v), len(v))
                for a in (
                    "strict",
                    "safe_unable",
                    "recovered",
                    "moved_after",
                    "task_progress",
                    "gain_after",
                    "safety_stop",
                )
            }
            z[name]["clearance"] = distribution([x["clearance"] for x in v])
            z[name]["seed_list"] = [x["seed"] for x in v]
        for a, b in combinations(NAMES, 2):
            compare = {}
            for key in (
                "strict",
                "recovered",
                "gain_after",
                "safe_unable",
                "clearance",
            ):
                left = {x["seed"]: x[key] for x in cohort if x["model"] == a}
                diffs = [
                    float(x[key]) - left[x["seed"]] for x in cohort if x["model"] == b
                ]
                compare[key] = dict(
                    **interval(diffs),
                    gained=sum(v > 0 for v in diffs),
                    lost=sum(v < 0 for v in diffs),
                )
            z[a + "_" + b] = compare
        results[k] = z
    return results


def main():
    data = dict(gradients=training(), panels={}, protocol=readplan()["fingerprint"])
    extra = []
    for split in ["branches", "old", "new"]:
        records = load(RESULT / split / "scenes.json")
        if split == "branches":
            data["matched"] = paired_states(records)
        taps = [intake(x) for x in records]
        extra += taps
        csvout(RESULT / split / "execution.csv", taps)
        by = {}
        for name in NAMES:
            v = [x for x in taps if x["model"] == name]
            k = [x for x in records if x["model"] == name]
            by[name] = dict(
                requests=distribution([r["requests"] for r in v]),
                not_executed=sum(x["invalid_requests"] for x in v),
                motion_proposals=sum(x["attempted_moves"] for x in v),
                active_off=sum(x["full_active_off"] for x in v),
                review=sum(x["full_valid_reinspection"] for x in v),
                retreated=sum(x["full_retreat_after_on"] for x in v),
                rollback=sum(x["rollbacks"] for x in v),
                accepted_contacts=sum(x["accepted_contact"] for x in v),
                live_contacts=sum(x["contacts_flag"] for x in v),
                late_budget=sum(x["budget"] and x["reached"] for x in k),
                after90=distribution([x["after90"] for x in v if x["threshold"]]),
                post_moves=distribution(
                    [x["after90_moves"] for x in v if x["threshold"]]
                ),
                after90_fail=sum(x["reached"] and not x["strict"] for x in k),
                no_rejection=count(
                    sum(x["strict"] and not x["refusals"] for x in k),
                    sum(not x["refusals"] for x in k),
                ),
            )
        data["panels"][split] = by
    data["worst_balance"] = max(abs(x["balance_error_ml"]) for x in extra)
    data["failed_budgets"] = [
        v
        for v in extra
        if v["reason"] in ("time_limit", "request_limit", "round_limit")
    ]
    data["stops"] = [x for x in extra if x["reason"] == "safety_stop"]
    current = {f.name: sha(f) for f in (OUT / "versions").glob("*.json")}
    data["versions"] = current
    for file in (OUT / "versions").glob("*.json"):
        from .common import HERE

        ensure(
            all(sha(HERE / k) == v for k, v in load(file)["files"].items()),
            "changed " + file.name,
        )
    sealed(RESULT / "diagnostics.json", data)


if __name__ == "__main__":
    main()
