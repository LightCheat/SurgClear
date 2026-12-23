"""Causal live V0 context. No episode metadata, expert command, or simulator object."""

import time
from pathlib import Path

import numpy as np

from experts.suction_strategy import choose_sample
from rua_agent.backends.base import Reply, parse
from rua_agent.context_manager import compact
from rua_agent.tool_schema import validate
from training.offline.protocol import ensure
from training.phase12r.windows import Windows
from training.sft.trajectory_converter import START, Turn, find, select
from training.sft.v0_data import Encoder, config, images
from trajectory_collection.trajectory_schema import public


def decode(text):
    text = text.strip()
    if text.startswith("<tool_call>") and text.endswith("</tool_call>"):
        text = text.removeprefix("<tool_call>").removesuffix("</tool_call>").strip()
    return parse(Reply({"content": text}, {}, "local"))


class InvalidTurn(Turn):
    def pair(self):
        return [dict(role="user", content="调用未执行。" + compact(self.feedback))]


class Live:
    def __init__(self, folder):
        self.enc = Encoder(folder)
        self.windows = Windows(self.enc)
        self.history = []
        self.visited = []
        self.cfg = config("sft_v0")

    def record(self, cmd, res, frame, image):
        ensure(public(res) == res, "privileged field in response")
        if cmd is None or cmd.get("finish") or validate(cmd["name"], cmd["arguments"]):
            t = InvalidTurn(dict(name="_invalid"), res, frame)
        else:
            name = cmd["name"]
            if name == "localize_blood" and res.get("samples"):
                # Same public point compression as v2. Never rank targets or generate a pose.
                s = choose_sample(res, "multi", self.visited)
                res = dict(
                    res,
                    samples=[
                        select(s, "position_world surface_normal_world nearby_top_m")
                    ],
                )
            if name == "wait" and res.get("pump") and res.get("tcp"):
                self.visited.append(np.array(res["tcp"]["position_m"]))
            t = Turn(cmd, res, frame, image)
        self.history.append(t)

    def prompt(self):
        h = self.history
        if not h:
            return START.copy()
        w = self.windows
        views = find(h, "observe_scene")
        # Use the original causal window on compatible histories. Arbitrary model
        # orders can lack a home pose, a prior view or an absolute first motion.
        start = views[-1] if views else 0
        moves = [
            t
            for t in h[start:]
            if t.name in ("retreat", "move_to_pose", "move_relative")
            and t.feedback["ok"]
        ]
        complete = (
            len(h) >= 2
            and h[-1].name == "check_collision"
            and h[-2].name == "get_suction_state"
        )
        compatible = (
            (not complete or len(views) > 1)
            and (not moves or moves[0].name == "move_to_pose")
            and "tcp" in h[0].feedback
        )
        if compatible:
            context = w.context(h)
            if (
                self.length(context)
                <= self.cfg["max_length"] - self.cfg["max_new_tokens"]
            ):
                return context
        # General case for non-expert order. Retain complete pairs. Never fill
        # in missing calls. Prioritize last reply, newest view and recent evidence.
        note = dict(valid_frame=h[-1].frame)
        for t in reversed(h):
            if t.name == "check_motion_status":
                continue
            f = t.feedback
            enabled = f.get(
                "enabled", f.get("pump", f.get("suction", {}).get("enabled"))
            )
            if enabled is not None:
                note["pump"] = enabled
                break
        if (
            moves
            and moves[-1].name == "retreat"
            and h[0].name == "get_robot_state"
            and h[0].feedback.get("tcp")
        ):
            note["home_tcp"] = h[0].feedback["tcp"]
        head = START + [
            dict(
                role="user",
                content="公开历史节选。按调用顺序列出，旧图仅供对比。" + compact(note),
            )
        ]
        priority = [len(h) - 1, *views[-1:]]
        for name in (
            "detect_blood",
            "localize_blood",
            "get_tcp_pose",
            "get_robot_state",
            "set_suction",
        ):
            priority.extend(find(h, name)[-1:])
        if h[-1].name in ("observe_scene", "detect_blood") or complete:
            priority.extend(views[-2:-1])
        priority.extend(range(len(h) - 2, max(-1, len(h) - 11), -1))
        keep = {}
        budget = (
            self.cfg["max_length"] - self.cfg["max_new_tokens"] - self.length(head) - 12
        )
        for i in dict.fromkeys(priority):
            if h[i].image and i not in views[-2:]:
                continue
            pair = h[i].pair()
            cost = w._sizes(compact(pair))
            if budget >= cost:
                keep[i] = pair
                budget -= cost
        ensure(len(h) - 1 in keep, "latest feedback too large")
        return head + [m for i in sorted(keep) for m in keep[i]]

    def length(self, prompt):
        ids = self.enc.tok.encode(
            self.enc.render(prompt, True), add_special_tokens=False
        )
        return len(ids) + sum(self.enc.patches(p) - 1 for p in images(prompt))

    def generate(self, model):
        from copy import deepcopy

        import torch

        from training.offline.run import predict

        torch.cuda.synchronize()
        t = time.perf_counter()
        prompt = self.prompt()
        expected = self.length(prompt)
        ensure(
            expected + self.cfg["max_new_tokens"] <= self.cfg["max_length"],
            "context overflow",
        )
        # Only image blocks are dereferenced. File names never enter rendered text.
        local = deepcopy(prompt)
        for m in local:
            if isinstance(m["content"], list):
                for b in m["content"]:
                    if b["type"] == "image":
                        path = Path(b["image"])
                        ensure(
                            path.parent == Path("rgb") and path.stem.isdigit(),
                            "image source",
                        )
                        b["image"] = str(self.enc.root / path)
        ensure(
            self.enc.render(local, True) == self.enc.render(prompt, True),
            "path leakage",
        )
        reply = predict(model, self.enc, local, self.cfg, expected)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        try:
            cmd = (
                decode(reply["text"])
                if reply["generated_tokens"] < self.cfg["max_new_tokens"]
                or reply["raw_text"].endswith("<|im_end|>")
                else None
            )
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            cmd = None
        return cmd, dict(messages=prompt, output=reply, latency_s=elapsed)
