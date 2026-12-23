"""Causal 12.8 prompt. No evaluator, episode identifier, private state or future input."""

from copy import deepcopy

import numpy as np

from closed_loop.policy import Live
from phase125.policy import TASK, Variant
from rua_agent.context_manager import compact
from training.phase12r.windows import Windows
from training.sft.encoding import Encoder, images
from training.sft.trajectory_converter import START, Turn
from training.sft.v0_data import config
from trajectory_collection.trajectory_schema import public

from . import schema
from .common import SWITCH, require, sig

CAP = 3876
FIELDS = (
    "decision_id",
    "substep_index",
    "step_id",
    "command",
    "feedback",
    "executed",
    "frame_before",
    "frame_after",
    "start_s",
    "end_s",
)


def projection(row):
    return {k: public(row[k]) for k in FIELDS}


class CompositeTurn(Turn):
    def pair(self):
        body = compact(self.feedback)
        if self.image:
            body = [dict(type="text", text=body), dict(type="image", image=self.image)]
        return [
            dict(
                role="assistant",
                content="",
                tool_calls=[dict(type="function", function=self.cmd)],
            ),
            dict(role="tool", name=self.name, content=body),
        ]


def bundles(prompt):
    k = 3
    while k < len(prompt):
        pair = prompt[k : k + (2 if prompt[k]["role"] == "assistant" else 1)]
        require(pair[-1]["role"] in ("user", "tool"), "orphaned turn")
        k += len(pair)
        yield pair


def name(pair):
    return pair[-1].get("name", "invalid")


def make(root, group):
    return Variant(root, "T") if group == "A" else Policy(root, group)


class Policy(Live):
    def __init__(self, root, group):
        from .memory import Progress
        from .state import State

        self.features = SWITCH[group]
        self.enc = Encoder(root)
        self.enc.tools = schema.tools(self.features["composite"])
        self.windows = Windows(
            self.enc
        )  # prefix costs must be computed AFTER registration
        self.cfg = config("sft_v0")
        self.history = []
        self.visited = []
        self.state = State() if self.features["state"] else None
        self.progress = Progress() if self.features["progress"] else None
        self.audit = {}
        self.views = []

    def update(self, ev, budget):
        item = projection(ev)
        require(item == {k: ev[k] for k in FIELDS}, "nonpublic response")
        if self.state:
            self.state.update_state(item)
        if self.progress:
            self.progress.update_progress(item, budget)
        if (
            self.features["composite"]
            and ev.get("source") == "composite"
            and (item["command"] or {}).get("name") == "wait"
            and item["executed"]
        ):
            f = item["feedback"]
            if f.get("pump") and f.get("tcp"):
                self.visited.append(np.array(f["tcp"]["position_m"]))

    def record(self, cmd, res, frame, image):
        require(public(res) == res, "private response")
        if image:
            self.views.append(image)
        if (
            self.features["composite"]
            and (cmd or {}).get("name") in schema.NAMES
            and not schema.validate(cmd["name"], cmd["arguments"])
        ):
            self.history.append(CompositeTurn(cmd, res, frame, image))
        else:
            super().record(cmd, res, frame, image)

    def _notes(self, brief):
        return [
            self.state.render_state(compact=brief) if self.state else "",
            self.progress.render_progress(
                with_state=self.state is not None, compact=brief
            )
            if self.progress
            else "",
        ]

    def _base(self):
        if not self.history:
            return START.copy()
        # Original window on all compatible histories. Treat a compound observation
        # as a single complete turn, without inventing atomic assistant messages.
        try:
            base = super().prompt()
        except (ValueError, RuntimeError) as exc:
            if "latest feedback too large" not in str(exc):
                raise
            base = (
                START
                + [
                    dict(
                        role="user",
                        content="公开历史节选。旧图仅供对比。"
                        + compact(dict(valid_frame=self.history[-1].frame)),
                    )
                ]
                + self.history[-1].pair()
            )
        if (
            self.history[-1].frame is not None
            and self.views
            and self.views[-1] not in images(base)
        ):
            # The legacy window only recognizes atomic observe_scene.
            idx = next(
                i
                for i in range(len(self.history) - 1, -1, -1)
                if self.history[i].image == self.views[-1]
            )
            return base[:3] + [
                m
                for j in sorted(
                    {idx, *range(max(0, len(self.history) - 8), len(self.history))}
                )
                for m in self.history[j].pair()
            ]
        return base

    def prompt(self):
        base = self._base()
        original = self.length(base)
        head = deepcopy(base[:3])
        head[0]["content"] += "\n" + TASK
        pairs = list(bundles(base))
        valid = bool(self.history and self.history[-1].frame is not None)
        protected = {len(pairs) - 1} if pairs else set()
        priority = {
            "check_motion_status": 0,
            "check_collision": 1,
            "get_suction_state": 2,
            "get_tcp_pose": 3,
            "get_robot_state": 3,
            "observe_scene": 7,
            "observe_and_detect": 7,
            "detect_blood": 6,
            "localize_blood": 5,
        }
        if valid:
            for j in reversed(range(len(pairs))):
                if images(pairs[j]):
                    protected.add(j)
                    break

        # Dropping stale images first prevents a previous review displacing current evidence.
        def rank(j):
            n = name(pairs[j])
            if (
                images(pairs[j])
                and self.views
                and self.views[-1] not in images(pairs[j])
            ):
                return (0, j)
            return (priority.get(n, 4), j)

        seq = sorted(set(range(len(pairs))) - protected, key=rank)
        bare = self.length(head)
        for brief in (False, True):
            notes = self._notes(brief)
            header = deepcopy(head)
            tokens = []
            for note in notes:
                if note:
                    header[-1]["content"] += "\n" + note
                tokens.append(self.length(header) - bare - sum(tokens) if note else 0)
            kept = set(range(len(pairs)))

            def assembled():
                return header + [m for i, p in enumerate(pairs) if i in kept for m in p]

            size = self.length(assembled())
            before_crop = size
            for j in seq:
                if size <= CAP:
                    break
                kept.remove(j)
                size -= self.windows._sizes(compact(pairs[j]))
            prompt = assembled()
            size = self.length(prompt)
            for j in seq:
                if size <= CAP:
                    break
                if j in kept:
                    kept.remove(j)
                    prompt = assembled()
                    size = self.length(prompt)
            if size <= CAP:
                break
        require(
            size <= CAP and prompt[0]["content"].endswith(TASK),
            f"protected context overflow {size}",
        )
        require(
            not pairs or prompt[-len(pairs[-1]) :] == pairs[-1], "latest response lost"
        )
        retained = images(prompt)
        require(
            not valid or (self.views and self.views[-1] in retained), "valid frame lost"
        )
        self.audit = dict(
            final_tokens=size,
            base_tokens=original,
            before_crop=before_crop,
            state_tokens=tokens[0],
            progress_tokens=tokens[1],
            feedback_tokens=sum(tokens),
            compact=brief,
            notes=notes,
            source_hash=sig(base),
            window_prefix=self.windows.prefix,
            state=self.state.snapshot() if self.state else None,
            progress=self.progress.snapshot() if self.progress else None,
            history_turns=len(self.history),
            retained_turns=len(kept),
            removed_turns=[name(x) for j, x in enumerate(pairs) if j not in kept],
            removed_images=[x for x in self.views if x not in retained],
            removed_tokens=before_crop - size,
            valid_frame=self.history[-1].frame if self.history else None,
        )
        return prompt

    def generate(self, model):
        cmd, log = super().generate(model)
        log["context_audit"] = self.audit
        return cmd, log
