"""Offline diagnostics: truth and future turns stay strictly on the analysis side."""

from collections import Counter, defaultdict
from pathlib import Path
from .common import OUT, SWITCH, require, load, save, sha, folder, sig
from .metrics import streams, QUERIES, COMPOSITES, LANDMARKS, distribution, EPS
from .state import State


def tool(x):
    c = x["command"] or {}
    return str(c.get("name", c.get("status", "invalid")))


def measure(row, path):
    atoms, decisions, post = streams(path)
    m = load(path / "metrics.json")
    states = State()
    counts = Counter()
    errors = Counter()
    sources = defaultdict(Counter)
    combos = []
    segments = []
    seen = []
    gain = []
    pump = False
    sucked = 0.0
    prior_close = None
    pivots = {tag: row[tag + "_step"] for tag in LANDMARKS}
    repeated = {tag: 0 if step is not None else None for tag, step in pivots.items()}
    for j, a in enumerate(atoms):
        cmd = tool(a)
        position = a["round"]
        fb = a["feedback"]
        sent = a["executed"]
        source = a.get("source", "model")
        if sent:
            sources[source][cmd] += 1
            if cmd in QUERIES:
                counts["all_high_frequency"] += 1
                counts["query_" + source] += 1
                counts[cmd + "_" + source] += 1
        if not fb.get("ok") and cmd != "check_motion_status":
            errors[str(fb.get("error", "rejected"))] += 1
        ev = {
            k: a[k]
            for k in (
                "command",
                "feedback",
                "frame_before",
                "frame_after",
                "executed",
                "start_s",
                "end_s",
            )
        }
        ev.update(
            step_id=a["step"],
            decision_id=position,
            substep_index=a.get("substep_index", 1),
        )
        states.update_state(ev)
        if states.last_query_repeated:
            counts[cmd + "_known"] += 1
            counts["known_" + source] += 1
            for tag, k in pivots.items():
                if k is not None and a["step"] > k:
                    repeated[tag] += 1
        if not sent:
            continue
        t = post[a["step"] - 1]
        amount = t["sucked"] - sucked
        if amount > EPS:
            gain.append(position)
        if not pump and t["pump"]:
            segments.append(
                dict(
                    start=position,
                    step=a["step"],
                    end=None,
                    end_step=None,
                    source=source,
                    s=a["end_s"],
                    dt=0.0,
                    ml=0.0,
                    review=False,
                    tip=t["tcp"],
                )
            )
            seen = []
        if segments and (t["pump"] or pump):
            seg = segments[-1]
            seg["ml"] += amount
            if pump and cmd != "retreat":
                seg["dt"] += a["end_s"] - a["start_s"]
            if not t["pump"]:
                seg.update(
                    end=position, end_step=a["step"], closure=cmd, closed_by=source
                )
                prior_close = position
        if not t["pump"] and segments and fb.get("ok") and prior_close is not None:
            if cmd == "observe_scene" and a.get("image"):
                seen.append((a["frame_after"], a["end_s"]))
            if cmd == "detect_blood" and (fb["frame_id"], a["start_s"]) in seen:
                segments[-1]["review"] = True
        pump, sucked = t["pump"], t["sucked"]
    require(abs(sum(x["ml"] for x in segments) - sucked) < 1e-8, "pump episode mass")
    require(
        bool(segments and segments[-1]["review"]) == row["review"], "review diagnostic"
    )
    brief = []
    for d in decisions:
        ctx = d["context_audit"]
        co = d.get("composite")
        if co is not None:
            result = co["feedback"]
            combos.append(
                dict(
                    seed=row["seed"],
                    group=row["group"],
                    decision=d["round"],
                    name=tool(d),
                    legal=co["legal"],
                    expanded=len(co["actual"]),
                    sent=len(d["step_ids"]),
                    full=bool(result["ok"]),
                    partial=bool(co["actual"] and not result["ok"]),
                    error=result.get("error"),
                    failed_at=result.get("failed_tool"),
                    emergency=co["emergency"],
                    latency=d["latency_s"],
                    execution_s=d["execution_s"],
                )
            )
        elif tool(d) in QUERIES and d["executed"]:
            counts["explicit_query_ms"] += round(d["latency_s"] * 1e3)
        state = ctx.get("state")
        progress = ctx.get("progress")
        if state:
            counts["state_displays"] += 1
            counts["state_tokens"] += ctx["state_tokens"]
            for field in ("tcp", "motion", "collision", "pump_enabled", "level"):
                counts["known_" + field] += int(state[field] is not None)
        if progress:
            counts["progress_displays"] += 1
            counts["progress_tokens"] += ctx["progress_tokens"]
            counts["with_recent"] += int(bool(progress["recent_visible_pixels"]))
            counts["recent_no_change"] += int(
                progress["consecutive_no_improvement"] > 0
            )
            counts["review_displays"] += int(progress["fresh_visual_review"])
            counts["near_end"] += int(progress["remaining_requests"] <= 10)
            counts["has_current_pixels"] += int(
                progress["current_visible_pixels"] is not None
            )
            counts["review_retained_without_pair"] += int(
                progress["fresh_visual_review"]
                and not any(
                    z.get("name") in ("detect_blood", "observe_and_detect")
                    for z in d["messages"]
                )
            )
        counts["compact"] += int(bool(ctx.get("compact")))
        counts["cropped"] += int(bool(ctx.get("removed_turns")))
        counts["invalid_wire"] += int(d["command"] is None)
        counts["refused_claim"] += int(
            tool(d) == "completed" and d["feedback"].get("error") == "UNSAFE_FINISH"
        )
        counts["reviewed_claim"] += int(
            tool(d) == "completed"
            and row["review"]
            and d["feedback"].get("finished", False)
        )
        brief.append(
            dict(
                r=d["round"],
                name=tool(d),
                args=(d["command"] or {}).get("arguments"),
                steps=d.get("step_ids", [d["step"]] if d["executed"] else []),
                err=d["feedback"].get("error"),
                end=d["end_s"],
                id=sig(d["command"]),
            )
        )
    last = decisions[-1]["context_audit"]
    memory = last.get("progress")
    counts.update(
        dict(
            pump_segments=len(segments),
            pump_dry=sum(x["ml"] <= EPS for x in segments),
            pump_no_time=sum(x["dt"] == 0 for x in segments),
            pump_unreviewed=sum(not x["review"] for x in segments),
            positive_atoms=len(gain),
            rejected_plans=sum(
                a["executed"]
                and a["feedback"].get("failure_stage") == "preflight"
                and tool(a) != "check_motion_status"
                for a in atoms
            ),
            rejected_after_90=sum(
                a["executed"]
                and a["feedback"].get("failure_stage") == "preflight"
                and tool(a) != "check_motion_status"
                and a["step"] > (pivots["post90"] or 10000)
                for a in atoms
            ),
            post90_dry_segments=sum(
                x["step"] > (pivots["post90"] or 10000) and x["ml"] <= EPS
                for x in segments
            ),
            post90_extra_gain=int(row["reached"] and row["post90_gain_ml"] > EPS),
            post90_no_report=int(row["reached"] and row["missing_report"]),
            post90_no_review=int(row["reached"] and not row["review"]),
            post90_exhausted=int(row["reached"] and row["request_limit"]),
            early_report_failure=int(
                not row["reached"] and (row["claim"] or row["unable"])
            ),
            memory_end_review=int(bool(memory and memory["fresh_visual_review"])),
            memory_end_review_no_claim=int(
                bool(memory and memory["fresh_visual_review"] and not row["claim"])
            ),
            success_no_chain=int(row["legacy"] and not row["strict"]),
        )
    )
    final_progress = (
        None
        if not memory
        else {
            k: memory[k]
            for k in (
                "remaining_rounds",
                "remaining_requests",
                "remaining_sim_s",
                "consecutive_no_improvement",
                "fresh_visual_review",
                "review_frame",
                "retreated",
                "pump_enabled",
                "current_visible_pixels",
            )
        }
    )
    return dict(
        group=row["group"],
        seed=row["seed"],
        sources=sources,
        counters=counts,
        queries_after=repeated,
        errors=errors,
        segments=segments,
        combinations=combos,
        final_prompt_progress=final_progress,
        sequence=brief,
        decision_seconds=[x["latency_s"] for x in decisions],
        flags=m["flags"],
        exit=m["model_finish"],
        peak_reserved=m["gpu_reserved_gib"],
        max_tokens=max(d["output"]["input_tokens"] for d in decisions),
    )


def compare(a, b):
    x, y = a["sequence"], b["sequence"]
    common = 0
    for u, v in zip(x, y):
        if u["id"] != v["id"]:
            break
        common += 1

    def digest(m):
        z = m["sequence"]
        failure = next((v for v in z if v.get("err")), None)
        return dict(
            first_change=z[common] if common < len(z) else None,
            first_rejection=failure,
            last=z[-4:],
            exit=m["exit"],
            pump_count=len(m["segments"]),
            last_pump=m["segments"][-1] if m["segments"] else None,
            final_note=m["final_prompt_progress"],
        )

    return dict(equal_prefix=common, A=digest(a), candidate=digest(b))


def group_info(g, items, rows):
    counts = Counter()
    errors = Counter()
    for t in items:
        counts.update(t["counters"])
        errors.update(t["errors"])
    cc = [x for t in items for x in t["combinations"]]
    by_name = {}
    for name in COMPOSITES:
        trials = [x for x in cc if x["name"] == name]
        by_name[name] = dict(
            attempts=len(trials),
            scenes=len(set(x["seed"] for x in trials)),
            legal=sum(x["legal"] for x in trials),
            completed=sum(x["full"] for x in trials),
            partial_failures=sum(x["partial"] for x in trials),
            atomic_attempts=sum(x["expanded"] for x in trials),
            executed=sum(x["sent"] for x in trials),
            emergencies=sum(x["emergency"] for x in trials),
            failure_position=Counter(
                x["failed_at"] or "preflight" for x in trials if not x["full"]
            ),
            errors=Counter(x["error"] for x in trials if not x["full"]),
        )
    turns = sum(x["rounds"] for x in rows)
    return dict(
        n=len(items),
        counters=counts,
        errors=errors,
        combos=by_name,
        decisions=turns,
        explicit_repeated=counts["known_model"],
        system_reads=sum(x["automatic"] for x in rows),
        tokens_per_round={
            k: (counts[k] / turns if turns else None)
            for k in ("state_tokens", "progress_tokens")
        },
        input_per_round=sum(x["input_tokens"] for x in rows) / turns,
        output_per_round=sum(x["output_tokens"] for x in rows) / turns,
        latency=distribution(x for z in items for x in z["decision_seconds"]),
        max_tokens=max(z["max_tokens"] for z in items),
        peak_reserved=max(z["peak_reserved"] for z in items),
        repeat_after={
            k: distribution(t["queries_after"][k] for t in items) for k in LANDMARKS
        },
        combo_scenes=sum(bool(t["combinations"]) for t in items),
        attempts=len(cc),
        composite_share=len(cc) / sum(x["model_requests"] for x in rows)
        if sum(x["model_requests"] for x in rows)
        else None,
        no_use=[t["seed"] for t in items if not t["combinations"]],
        state_known={
            k: counts["known_" + k] / counts["state_displays"]
            if counts["state_displays"]
            else None
            for k in ("tcp", "motion", "collision", "pump_enabled", "level")
        },
    )


def diagnostics(rows, pairs):
    index = {}
    base = load(OUT / "baseline.json")
    version = sha(Path(__file__))
    for row in rows:
        n, g = row["seed"], row["group"]
        path = folder(n, g, base)
        dest = OUT / f"detail/{g}/{n}.json"
        identity = [version, sha(path / "complete.json")]
        if dest.exists() and (data := load(dest))["key"] == identity:
            info = data["info"]
        else:
            info = measure(row, path)
            save(dest, dict(key=identity, info=info))
        index[n, g] = info
    groups = {
        g: group_info(
            g,
            [t for (n, f), t in index.items() if f == g],
            [x for x in rows if x["group"] == g],
        )
        for g in SWITCH
        if any(x["group"] == g for x in rows)
    }
    scenes = [
        {
            k: v
            for k, v in t.items()
            if k not in {"sequence", "decision_seconds", "segments", "combinations"}
        }
        for t in index.values()
    ]
    changes = [
        dict(
            group=x["after"],
            seed=x["seed"],
            result=x["result"],
            **compare(index[x["seed"], "A"], index[x["seed"], x["after"]]),
        )
        for x in pairs
        if x["result"] in ("lost", "gained")
    ]
    info = dict(
        groups=groups,
        changes=changes,
        scenes=scenes,
        notes="known_model 取同一公开前缀重建的复用读数计数，表示具备已知值，不能证明每一次查询都可省。末次可见进展为最后生成前。",
    )
    return info, [x for t in index.values() for x in t["combinations"]]
