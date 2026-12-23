"""Read-only diagnosis of the two v0_02 cohorts and the actual recovery labels."""

from collections import Counter

from closed_loop.protocol import DATA, EX, OFFLINE
from training.offline.diagnostics import feedback_categories
from training.offline.protocol import expert

from .common import (
    MODELS,
    OLD,
    OUT,
    RULES,
    check_original,
    csvout,
    ensure,
    load,
    old_path,
    raw,
    rows,
    sealed,
    sha,
    table,
)
from .geometry import MOVES, same
from .metrics import calls, observe, rejection_visible, totals

HERE = OUT / "audit"


def audit_labels():
    summary = {}
    samples = []
    branches = []
    for split in ("train", "validation"):
        path = DATA / (split + ".jsonl")
        ensure(
            sha(path) == load(OFFLINE / "manifest.json")["data"][path.name],
            "SFT version",
        )
        data = {}
        labels = Counter()
        injected = Counter()
        coverage = Counter()
        for x in rows(path):
            if not x["branch"]:
                ensure(x["kind"] != "recovery", "unexpected label source")
                continue
            cmd = expert(x)
            reason = x["branch"]
            k = x["episode"], reason
            if k not in data:
                d = load(EX / "branches" / x["episode"] / reason / "verified.json")
                ensure(d["verified"], "missing branch")
                seq = d["transcript"]
                info = dict(
                    split=split,
                    seed=x["seed"],
                    branch=reason,
                    source=d["source"],
                    initial=seq[0]["cmd"],
                    initial_error=seq[0]["feedback"].get("error"),
                    removed_ml=d["removed_ml"],
                    effective=d["removed_ml"] > 1e-10,
                    took_new_motion=any(
                        j["cmd"]["name"] in MOVES and j["feedback"].get("ok")
                        for j in seq[1:]
                    ),
                    retreated=any(
                        j["cmd"]["name"] == "retreat" and j["feedback"]["ok"]
                        for j in seq
                    ),
                    supervised=[seq[j]["cmd"]["name"] for j in d["labels"]],
                )
                injected[reason] += 1
                branches.append(info)
                data[k] = (d, set())
            d, idx = data[k]
            j = x["step"] - 1 - d["prefix"]
            ensure(
                j in d["labels"] and cmd == d["transcript"][j]["cmd"] and j not in idx,
                "label mismatch",
            )
            idx.add(j)
            if x["kind"] == "recovery":
                labels[cmd["name"]] += 1
                tags = feedback_categories(x)[0]
                key = (
                    "status_read"
                    if cmd["name"] in ("check_collision", "get_tcp_pose")
                    else (
                        "changed_move"
                        if cmd["name"] in MOVES and cmd != d["transcript"][0]["cmd"]
                        else "perception"
                    )
                )
                coverage[key] += 1
                if cmd["name"] in MOVES and reason == "clearance":
                    coverage["clearance_changed"] += 1
                    if d["transcript"][0]["cmd"]["name"] == "move_relative":
                        coverage["clearance_after_relative"] += 1
                samples.append(
                    dict(
                        split=split,
                        id=x["id"],
                        seed=x["seed"],
                        branch=reason,
                        index=j,
                        tool=cmd["name"],
                        type=key,
                        tags=tags,
                        cmd=cmd,
                        previous=d["transcript"][0]["cmd"],
                    )
                )
        ensure(
            all(set(d["labels"]) == idx for d, idx in data.values()),
            "branch labels omitted",
        )
        b = [v for v in branches if v["split"] == split]
        summary[split] = dict(
            dataset_sha256=sha(path),
            recovery_labels=sum(labels.values()),
            tools=labels,
            types=coverage,
            branches=injected,
            effective_branches=sum(t["effective"] for t in b),
            retreated_branches=sum(t["retreated"] for t in b),
            supervised_pump_on=sum(
                1
                for d, _ in data.values()
                for j in d["labels"]
                if d["transcript"][j]["cmd"]["arguments"].get("enabled")
            ),
            supervised_wait=sum(t["supervised"].count("wait") for t in b),
            supervised_retreat=sum(t["supervised"].count("retreat") for t in b),
            complete_exit=sum(t["supervised"].count("finish") for t in b),
        )
    csvout(HERE / "labels.csv", samples)
    csvout(HERE / "label_branches.csv", branches)
    return summary


def divergence(a, b):
    exact = major = None
    for x, y in zip(a, b):
        if exact is None and x["cmd"] != y["cmd"]:
            exact = x["round"]
        if x["tool"] != y["tool"] or x["ok"] != y["ok"]:
            reason = "different_action_or_status"
        elif x.get("goal") and y.get("goal") and not same(x["goal"], y["goal"]):
            reason = "different_world_pose"
        elif x["cmd"] != y["cmd"] and not x.get("goal"):
            reason = "different_parameters"
        else:
            continue
        major = x["round"]
        break
    else:
        reason = "length" if len(a) != len(b) else "no_material_difference"
    return dict(
        exact=exact if exact else min(len(a), len(b)) + 1 if len(a) != len(b) else None,
        key=major if major else min(len(a), len(b)) + 1 if len(a) != len(b) else None,
        reason=reason,
    )


def audit():
    sealed(OUT / "rules.json", RULES)
    main, debug = check_original()
    scene_rows = {(x["group"], int(x["seed"])): x for x in table(OLD / "scenes.csv")}
    pairs = table(OLD / "paired.csv")
    rates = table(OLD / "rates.csv")
    oldstalls = table(OLD / "stalled_sequences.csv")
    diagnostics = load(OLD / "risk.json")
    ensure(
        diagnostics["original_pose_probe"]["code"] == "workspace_limit",
        "old guard test",
    )
    training = audit_labels()
    dataset = {}
    context = []
    motions = []
    gates = []
    pending = {}
    for group in MODELS:
        for item in main["scenarios"]:
            seed = item["seed"]
            directory = old_path(group, seed)
            m, t = observe(directory)
            dataset[group, seed] = m
            source = scene_rows[group, seed]
            ensure(
                str(m["legacy"]) == source["success"]
                and abs(m["clearance"] - float(source["clearance_ratio"])) < 1e-10,
                "old CSV",
            )
            decisions = raw(directory)
            if group == "epoch_2" and m["stalled"]:
                pending[seed] = t
                sealed(
                    HERE / "timelines" / f"{seed}.json",
                    dict(
                        summary=m, actions=t, cleanup=load(directory / "cleanup.json")
                    ),
                )
            if m["first"] and group == "epoch_2":
                first = t[m["first"] - 1]
                ensure(
                    first["feedback"]["error"] == "INSUFFICIENT_CLEARANCE",
                    "first reason",
                )
                gates.append(
                    dict(seed=seed, fork=first["round"], first=first, summary=m)
                )
            for i, x in enumerate(t):
                if x.get("eligible"):
                    prior = next(
                        (s for s in reversed(t[:i]) if s["gain_ml"] > 1e-10), None
                    )
                    positive = (
                        next(
                            (
                                s
                                for s in reversed(t[: prior["round"] - 1])
                                if s["tool"] == "move_relative" and s["ok"]
                            ),
                            None,
                        )
                        if prior
                        else None
                    )
                    proxy = x.get("target_proxy") or {}
                    motions.append(
                        dict(
                            model=group,
                            seed=seed,
                            round=x["round"],
                            tool=x["tool"],
                            ok=x["ok"],
                            dz_mm=x["dz_mm"],
                            first=m["first"] == x["round"],
                            requested=x["goal"],
                            previous_tcp=x["tcp"],
                            recent_positive_dz=positive["dz_mm"] if positive else None,
                            **proxy,
                        )
                    )
                if x.get("reject"):
                    for j in range(i + 1, len(t)):
                        d = decisions[j]
                        after = t[j]
                        visible = rejection_visible(
                            d["messages"],
                            dict(
                                cmd=x["cmd"],
                                cause=x["feedback"]["error"],
                                feedback=x["feedback"],
                            ),
                        )
                        selected = [
                            v
                            for c, v in calls(d["messages"])
                            if c["name"] == "localize_blood"
                        ]
                        entry = dict(
                            model=group,
                            seed=seed,
                            rejected_at=x["round"],
                            round=j + 1,
                            step=after["tool"],
                            **visible,
                            another_move=after["eligible"],
                            same=after.get("same_request", False),
                            tokens=d["output"]["input_tokens"],
                            active_frame=d["frame_before"],
                            historical_location_frames=[
                                v.get("frame_id") for v in selected
                            ],
                            rejected_action=x["cmd"],
                            actual=d["command"],
                        )
                        context.append(entry)
                        if after["eligible"] or j == i + 1:
                            sealed(
                                HERE
                                / "context"
                                / group
                                / str(seed)
                                / f"reject_{i + 1}_round_{j + 1}.json",
                                dict(
                                    **entry,
                                    messages=d["messages"],
                                    raw=d["output"]["raw_text"],
                                ),
                            )
                        if (
                            after["eligible"]
                            or after["new_image"]
                            or after["tool"] == "retreat"
                        ):
                            break
    analysis = {
        g: totals([v for (k, _), v in dataset.items() if g == k]) for g in MODELS
    }
    expected = dict(
        reached=15,
        legacy=9,
        strict=8,
        protected_success=2,
        protected=13,
        unprotected_success=7,
        threshold_no_home=6,
        low_stalled=4,
        low_wrong=1,
        relative=43,
        absolute=4,
    )
    for g, z in analysis.items():
        for k, old in (
            ("legacy", "success"),
            ("protected", "protected"),
            ("review", "reviewed"),
        ):
            ensure(
                z[k]
                == int(
                    next(
                        r["num"]
                        for r in rates
                        if r["group"] == g and r["metric"] == old
                    )
                ),
                k,
            )
    diff = {
        k: [n, analysis["epoch_2"][k]]
        for k, n in expected.items()
        if analysis["epoch_2"][k] != n
    }
    ensure(
        set(pending) == {int(x["seed"]) for x in oldstalls if x["group"] == "epoch_2"},
        "stall census",
    )
    contrast = []
    for r in pairs:
        if (
            r["other"] != "epoch_3"
            or r["epoch2_success"] != "False"
            or r["control_success"] != "True"
        ):
            continue
        n = int(r["seed"])
        a, b = [observe(old_path(g, n))[1] for g in MODELS]
        split = divergence(a, b)
        contrast.append(
            dict(
                seed=n,
                **split,
                epoch_2_first=dataset["epoch_2", n]["first"],
                epoch_3_first=dataset["epoch_3", n]["first"],
            )
        )
        sealed(HERE / f"contrast_{n}.json", dict(split=split, epoch_2=a, epoch_3=b))
    csvout(HERE / "baseline.csv", dataset.values())
    csvout(HERE / "exposure.csv", context)
    csvout(HERE / "candidate_poses.csv", motions)
    sealed(HERE / "forks.json", gates)
    sealed(
        HERE / "audit.json",
        dict(
            baseline=analysis,
            legacy=main["fingerprint"],
            debug=debug["fingerprint"],
            expected=expected,
            discrepancies=diff,
            training=training,
            epoch3_only=contrast,
        ),
    )
    ensure(not diff and len(gates) == 13, "count discrepancy")
    print("verified", analysis["epoch_2"], contrast, flush=True)


if __name__ == "__main__":
    audit()
