"""State-matched branches. Replay prefixes through the unchanged decision loop."""

from itertools import islice
from unittest.mock import patch

import numpy as np

from closed_loop import rollout as base
from closed_loop.__main__ import reconcile
from phase125.geometry import rejected
from phase125.metrics import observe
from phase125.policy import Variant
from phase125.probes import digest, snapshot
from rua_agent.context_manager import compact
from training.sft.encoding import END, HEADER
from training.sft.trajectory_converter import action
from trajectory_collection.replay import compare

from .common import (
    CONFIG,
    LIMITS,
    TASK,
    archive,
    cache,
    check_cache,
    commit,
    ensure,
    hashbytes,
    load,
    raw,
    rows,
    sealed,
    sha,
    signature,
    source,
    verify_replay,
)
from .teacher import policy


def answer(cmd):
    if cmd.get("finish"):
        return dict(role="assistant", content=compact(cmd))
    return action(cmd)


def authored(agent, prompt, cmd, origin, stage, rationale):
    # Render deterministic expert text. This is NOT a model inference.
    text = (
        agent.enc.render(prompt + [answer(cmd)])
        .rpartition(HEADER)[2]
        .removesuffix(END + "\n")
    )
    ids = agent.enc.tok.encode(text + END, add_special_tokens=False)
    out = dict(
        text=text,
        raw_text=text + END,
        token_ids=ids,
        generated_tokens=len(ids),
        input_tokens=agent.audit["final_tokens"],
        token_hash=hashbytes(np.asarray(ids, dtype=np.int64).tobytes()),
    )
    return cmd, dict(
        messages=prompt,
        output=out,
        latency_s=0.0,
        origin=origin,
        stage=stage,
        rationale=rationale,
        context_audit=agent.audit,
    )


def fork_runner(parent, case, dest, expert, reference):
    fork = case["fork"]
    prefix = list(islice(rows(parent / "interactions.jsonl"), fork))
    past = list(islice(rows(parent / "post.jsonl"), sum(x["executed"] for x in prefix)))
    ensure(fork == len(prefix), "short prefix")
    original = base.run_model

    def run(rec, safety, stream, model):
        c = rec.robot
        ex = None

        class Host(base.ToolExecutor):
            def __init__(self, invoke):
                nonlocal ex
                super().__init__(invoke)
                ex = self

        class Replay(Variant):
            def __init__(self, f):
                super().__init__(f, "T")
                self.public_prefix = []
                self.teacher = None

            def record(self, cmd, res, frame, image):
                i = len(self.history)
                if i < fork:
                    orig = prefix[i]
                    if not case["injected"] or i < fork - 1:
                        ensure(
                            (
                                orig["command"],
                                orig["feedback"],
                                orig["frame_after"],
                                orig["image"],
                            )
                            == (cmd, res, frame, image),
                            "prefix public feedback",
                        )
                        if image:
                            ensure(
                                sha(dest / image) == sha(parent / image), "prefix image"
                            )
                        if orig["executed"]:
                            compare(
                                past[orig["step"] - 1],
                                base.telemetry(c),
                                "prefix physics",
                            )
                    self.public_prefix.append((cmd, res, frame, image))
                super().record(cmd, res, frame, image)

            def generate(self, model):
                i = len(self.history)
                if i < fork:
                    prompt = self.prompt()
                    x = prefix[i]
                    ensure(
                        prompt == x["messages"]
                        and x["frame_before"] == base.view(rec.tools)
                        and x["start_s"] == c.d.time,
                        "causal past changed",
                    )
                    if case["injected"] and i == fork - 1:
                        return authored(
                            self,
                            prompt,
                            case["injected"],
                            "boundary",
                            "prefix",
                            case["kind"],
                        )
                    return x["command"], dict(
                        messages=prompt,
                        output=x["output"],
                        latency_s=0.0,
                        context_audit=self.audit,
                        origin="source",
                        replayed_prefix=True,
                    )
                if i == fork:
                    prompt = self.prompt()
                    cmd, res, *_ = self.public_prefix[-1]
                    budget = dict(
                        rounds=LIMITS["rounds"] - i,
                        requests=LIMITS["requests"]
                        - sum("name" in (t[0] or {}) for t in self.public_prefix),
                        sim_s=LIMITS["sim_s"] - c.d.time,
                    )
                    snap = snapshot(c, rec.tools, ex)
                    snap.update(
                        remaining=budget,
                        history=signature(self.public_prefix),
                        messages=signature(prompt),
                        visited=digest(self.visited),
                        terminal_error=res.get("error"),
                        rejection=rejected(cmd, res),
                        images=[sha(dest / q[3]) for q in self.public_prefix if q[3]],
                    )
                    sealed(dest / "at_fork.json", snap)
                    if not case["injected"]:
                        nxt = next(
                            islice(rows(parent / "interactions.jsonl"), fork, fork + 1),
                            None,
                        )
                        if nxt:
                            ensure(
                                nxt["messages"] == prompt,
                                "natural fork context mismatch",
                            )
                    if reference:
                        compare(load(reference / "at_fork.json"), snap, "branch state")
                        ensure(
                            signature(snap)
                            == signature(load(reference / "at_fork.json")),
                            "snapshot drift",
                        )
                    if expert:
                        self.teacher = policy(prompt, budget, CONFIG["teacher"])
                        cmd, stage, note = next(self.teacher)
                        return authored(self, prompt, cmd, "teacher", stage, note)
                if expert:
                    prompt = self.prompt()
                    cmd, stage, note = self.teacher.send(prompt)
                    return authored(self, prompt, cmd, "teacher", stage, note)
                cmd, log = super().generate(model)
                return cmd, dict(log, origin="student")

        with (
            patch.object(base, "ToolExecutor", Host),
            patch.object(base, "Live", Replay),
        ):
            return original(rec, safety, stream, model)

    return run


def audit(p, case):
    logs = raw(p)
    fork = case["fork"]
    pre = logs[fork - 1]
    tail = logs[fork:]
    m, t = observe(p)
    has_fork = (p / "at_fork.json").exists()
    why = []
    if not has_fork:
        why.append("no_budget_at_fork")
    if not (
        rejected(pre["command"], pre["feedback"])
        or pre["feedback"].get("error") in ("STALE_OBSERVATION", "TARGET_LOST")
    ):
        why.append("not_rejected")
    if not tail or not (m["strict"] or m["unable"]):
        why.append("unverified_finish")
    if any(not d["feedback"].get("ok") for d in tail):
        why.append("failed_teacher_action")
    if (
        m["collision"]
        or m["safety_stop"]
        or m["forced"]
        or not all(
            (m["off"], m["home"], m["last_retreat"] and m["last_retreat"] > fork)
        )
    ):
        why.append("safety_or_cleanup")
    if has_fork:
        snap = load(p / "at_fork.json")
        state = signature(
            [
                snap[k]
                for k in (
                    "qpos",
                    "qvel",
                    "blood",
                    "frame_cache",
                    "tracker",
                    "observation",
                )
            ]
        )
    else:
        state = None
    gain = sum(z["gain_ml"] for z in t[fork:])
    if (
        m["strict"]
        and t[fork - 1]["ratio"] < 0.90
        and gain <= LIMITS["effective_gt_ml"]
    ):
        why.append("missing_intake")
    if tail and tail[-1].get("origin") == "teacher":
        import json

        from phase125.metrics import calls

        visible = list(calls(tail[-1]["messages"]))
        frames = [v for c, v in visible if c["name"] == "detect_blood" and v.get("ok")]
        if not frames or (
            m["strict"]
            and (
                len({v["frame_id"] for v in frames}) < 2
                or any(
                    v["visible_pixels"] > CONFIG["teacher"]["clear_pixels"]
                    for v in frames[-2:]
                )
            )
        ):
            why.append("finish_evidence")
        if (
            m["unable"]
            and frames
            and frames[-1]["visible_pixels"] <= CONFIG["teacher"]["clear_pixels"]
        ):
            why.append("uncertain_exit")
        # Exact T can drop an intermediate query. The live pump summary is
        # derived from the last genuine result, not a guessed state.
        public_note = json.loads(tail[-1]["messages"][2]["content"].split("。")[-1])
        if public_note.get("pump") is not False or not any(
            c["name"] == "check_collision" and not v["unsafe"] for c, v in visible
        ):
            why.append("end_status_missing")
        if not any(
            c == pre["command"] and v.get("error") == pre["feedback"].get("error")
            for c, v in calls(tail[0]["messages"])
        ):
            why.append("missing_rejection")
        for a in tail:
            name = a["command"].get("name")
            history = list(calls(a["messages"]))
            if name in ("move_relative", "move_to_pose") and a["stage"] != "withdraw":
                if not any(
                    c["name"] == "localize_blood" and v.get("samples")
                    for c, v in history
                ):
                    why.append("missing_patch")
                if not any(
                    c["name"] == "get_tcp_pose"
                    or (v.get("tcp") and c["name"] in ("move_to_pose", "move_relative"))
                    for c, v in history
                ):
                    why.append("missing_tcp")
            if a["rationale"] == "restore_view" and "home_tcp" not in str(
                a["messages"][2]
            ):
                why.append("missing_home")
            if a["rationale"] == "hold" and not json.loads(
                a["messages"][2]["content"].split("。")[-1]
            ).get("pump"):
                why.append("missing_pump")
    return dict(
        id=case["id"],
        seed=m["seed"],
        fork=fork,
        kind=case["kind"],
        natural=not case["injected"],
        tool=pre["command"]["name"],
        error=pre["feedback"].get("error"),
        state=state,
        accepted=not why,
        reasons=sorted(set(why)),
        outcome="completed" if m["strict"] else "unable" if m["unable"] else "other",
        basis=logs[-1].get("rationale"),
        decisions=len(tail),
        gain_ml=gain,
        ratio_before=t[fork - 1]["ratio"],
        ratio=m["clearance"],
        after_intake=any(a["pump"] for a in t[:fork]),
        target=t[fork - 1].get("target_proxy"),
        dz_mm=t[fork - 1].get("dz_mm"),
        actual_tcp=t[fork - 1]["actual"],
        reject_guarded=bool(t[fork - 1].get("reject")),
    )


def branch(identity, case, s, p, group="teacher", model=None, reference=None):
    parent = source(case["split"], s["seed"])
    key = cache(
        identity,
        phase="branch",
        case=case,
        group=group,
        seed=s["seed"],
        state=signature(s),
        source=sha(parent / "complete.json"),
        reference=sha(reference / "at_fork.json") if reference else None,
    )
    if not check_cache(key, group, s, p):
        if not (p / "metrics.json").exists():
            archive(p)
            p.mkdir(exist_ok=False, parents=True)
            sealed(p / "case.json", case)
            sealed(p / "cache_key.json", key["cache_key"])
            with patch.object(
                base,
                "run_model",
                fork_runner(parent, case, p, group == "teacher", reference),
            ):
                base.rollout(p, s, group, model, key)
        reconcile(p, group, s, key)
        for a in raw(p):
            ensure(
                a["messages"][0]["content"].endswith(TASK)
                and a["output"]["input_tokens"] == a["context_audit"]["final_tokens"]
                and not a["context_audit"]["feedback"],
                "training contract mismatch",
            )
        if not (p / "replay.json").exists():
            sealed(p / "replay.json", verify_replay(p, s))
        if group == "teacher":
            sealed(p / "audit.json", audit(p, case))
        commit(key, group, s, p)
    return load(p / ("audit.json" if group == "teacher" else "metrics.json"))
