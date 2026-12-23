"""Replay archived commands through the live executor. Never return source feedback.

The old action labels only drive the k already committed decisions. The probe is
a separate, post-generation check. No post telemetry or frame hash enters prompts.
"""

from copy import deepcopy
from itertools import islice
from .common import lines, require, sha, sig
from .identity import prefix_digest, source

CHECK_FIELDS = (
    "round",
    "decision_id",
    "step",
    "command",
    "executed",
    "feedback",
    "requests_before",
    "requests_after",
    "image",
    "frame_before",
    "frame_after",
    "start_s",
    "end_s",
    "stop",
    "repeated_period",
)


def assert_same(a, b, label):
    require(sig(a) == sig(b), "archived prefix differs: " + label)


def tokens(enc, prompt):
    """Expand each visual placeholder in exactly the same image order as predict."""
    from training.sft.encoding import images

    paths = images(prompt)
    ids = enc.tok.encode(enc.render(prompt, True), add_special_tokens=False)
    if not paths:
        require(enc.image_id not in ids, "missing image")
        return ids
    counts = iter(enc.patches(p) for p in paths)
    require(ids.count(enc.image_id) == len(paths), "image order")
    return [x for v in ids for x in ([v] * next(counts) if v == enc.image_id else [v])]


def input_check(policy, row):
    prompt = policy.prompt()
    assert_same(prompt, row["messages"], f"messages round {row['round']}")
    # The archive stores the actual rendered length and messages. Compare token
    # sequences reconstructed with the frozen tokenizer and visual patch rules.
    ids = tokens(policy.enc, prompt)
    require(
        ids == tokens(policy.enc, row["messages"])
        and len(ids) == policy.audit["final_tokens"] == row["output"]["input_tokens"],
        f"prefix tokens round {row['round']}",
    )
    return prompt, sig(ids)


class Prefix:
    def __init__(self, seed, k):
        from .signals import Tracker

        self.shadow = Tracker()
        self.seed, self.k = seed, k
        self.path = source(seed)
        self.identity = prefix_digest(seed, k)
        self.rows = list(islice(lines(self.path / "decisions.jsonl"), k))
        self.atoms = list(islice(lines(self.path / "interactions.jsonl"), k))
        sent = sum(d["executed"] for d in self.rows)
        self.posts = list(islice(lines(self.path / "post.jsonl"), sent))
        self.checked = []
        self.inputs = []
        self.frames = {}
        self.physical = []
        self.last_invalid = 0
        self.last_pump = False
        require(len(self.posts) == sent and len(self.atoms) == k, "truncated evidence")

    def reuse(self, i, policy):
        require(
            i == len(self.inputs) + 1 == len(self.checked) + 1 and i <= self.k,
            "prefix order",
        )
        d = self.rows[i - 1]
        prompt, token_hash = input_check(policy, d)
        self.inputs.append(token_hash)
        return deepcopy(d["command"]), dict(
            messages=prompt,
            context_audit=deepcopy(policy.audit),
            output=deepcopy(d["output"]),
            latency_s=0.0,
            source_latency_s=d["latency_s"],
            replayed_prefix=True,
        )

    def check(self, i, decision, atom, rec):
        from phase128.v1.state import pump_reply, MOTION
        from closed_loop.rollout import telemetry

        require(
            i == len(self.inputs) == len(self.checked) + 1 and i <= self.k,
            "prefix step",
        )
        d, a = self.rows[i - 1], self.atoms[i - 1]
        for row, ref, fields in (
            (decision, d, CHECK_FIELDS + ("messages", "valid", "step_ids", "output")),
            (
                atom,
                a,
                tuple(x for x in CHECK_FIELDS if x != "repeated_period")
                + ("substep_index", "step_id", "charged", "source"),
            ),
        ):
            for field in fields:
                assert_same(row[field], ref[field], f"{i}.{field}")
        if d["image"]:
            for rel in (d["image"], f"depth/{d['frame_after']:06d}.npy", "camera.json"):
                digest = sha(rec.folder / rel)
                require(digest == sha(self.path / rel), "source " + rel)
                self.frames[rel] = digest
        self.last_invalid = 0 if d["valid"] else self.last_invalid + 1
        if d["executed"]:
            cmd = d["command"]["name"]
            if cmd == "detect_blood" and d["feedback"].get("ok"):
                rel = f"masks/{d['frame_after']:06d}.png"
                require(sha(rec.folder / rel) == sha(self.path / rel), "mask")
                self.frames[rel] = sha(rec.folder / rel)
            enabled, _ = pump_reply(cmd, d["feedback"])
            if isinstance(enabled, bool) or cmd in (
                *MOTION,
                "set_suction",
                "set_suction_level",
            ):
                self.last_pump = enabled
            require(d["step"] == rec.step == len(self.physical) + 1, "step count")
            state = telemetry(rec.robot)
            assert_same(state, self.posts[rec.step - 1], f"{i}.telemetry")
            self.physical.append(sig(state))
        from phase128.v1.policy import projection

        self.shadow.update(projection(atom))
        self.checked.append(
            sig([atom[key] for key in CHECK_FIELDS if key != "repeated_period"])
        )

    def snapshot(self, rec, executor, policy, history, invalid, requests, pump):
        from phase125.probes import snapshot
        from closed_loop.protocol import LIMITS, signature

        require(
            len(self.checked) == len(history) == len(policy.history) == self.k,
            "incomplete takeover",
        )
        require(
            self.rows[-1]["requests_after"] == requests
            and invalid == self.last_invalid
            and pump is self.last_pump,
            "prefix counters",
        )
        assert_same(
            history,
            [
                signature([r["command"], r["feedback"], r["start_s"], r["end_s"]])
                for r in self.rows
            ],
            "repeated-period detector",
        )
        if hasattr(policy, "tracker"):
            assert_same(self.shadow.snapshot(), policy.tracker.snapshot(), "tracker")
        state = snapshot(rec.robot, rec.tools, executor)
        require(
            state["physical"]["sim_s"] == self.rows[-1]["end_s"]
            and state["frame"] == self.rows[-1]["frame_after"],
            "frame/time",
        )
        remaining = dict(
            rounds=LIMITS["rounds"] - self.k,
            requests=LIMITS["requests"] - requests,
            sim_s=LIMITS["sim_s"] - rec.robot.d.time,
        )
        return dict(
            seed=self.seed,
            k=self.k,
            prefix=self.identity,
            **state,
            history=sig([t.pair() for t in policy.history]),
            visited=sig([v.tolist() for v in policy.visited]),
            views=list(policy.views),
            progress=policy.progress.snapshot(),
            trigger=self.shadow.snapshot(),
            inputs=self.inputs,
            frames=self.frames,
            events=self.checked,
            post=self.physical,
            period_history=history.copy(),
            invalid=invalid,
            requests=requests,
            pump=pump,
            sent=rec.step,
            remaining=remaining,
            comparison="exact JSON and file SHA-256",
            recorded_telemetry_max_abs_error=0.0,
        )


def compare(left, right):
    """Fail closed for any change, including controller, observation and RNG."""
    require(left.keys() == right.keys() and "integration" in left, "fork fields")
    for key in left:
        assert_same(left[key], right[key], "restored state " + key)
    return dict(verified=True, digest=sig(left), fields=sorted(left), tolerance=0)


def probe(seed, k, cmd, log):
    # Historical next action is accessed only for this isolated comparison.
    d = next(islice(lines(source(seed) / "decisions.jsonl"), k, k + 1))
    out = log["output"]
    ref = d["output"]
    checks = dict(
        messages=sig(log["messages"]) == sig(d["messages"]),
        input_tokens=out["input_tokens"] == ref["input_tokens"],
        output_tokens=out["token_ids"] == ref["token_ids"],
        output_text=out["raw_text"] == ref["raw_text"],
        action=sig(cmd) == sig(d["command"]),
    )
    return dict(
        seed=seed,
        round=k + 1,
        verified=all(checks.values()),
        checks=checks,
        archived=dict(input=sig(d["messages"]), command=d["command"], output=ref),
        generated=dict(input=sig(log["messages"]), command=cmd, output=out),
        latency_s=log["latency_s"],
    )
