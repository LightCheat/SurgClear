"""Prompt interventions. Consumes only public replies at the policy boundary."""

from copy import deepcopy

from closed_loop.policy import Live
from rua_agent.context_manager import compact
from training.sft.encoding import images
from training.sft.trajectory_converter import select
from trajectory_collection.trajectory_schema import public

from .common import TASK, ensure, signature
from .geometry import Memory, rejected


class Feedback:
    def __init__(self):
        self.memory = Memory()
        self.last_tcp = None
        self.timestamp = None
        self.change = "empty"
        self.failed = None

    def ingest(self, cmd, r, turn):
        ensure(public(r) == r, "unexpected private data")
        n = (cmd or {}).get("name")
        if n != "check_motion_status":
            p = r if n == "get_tcp_pose" else r.get("tcp")
            if p and "position_m" in p:
                self.last_tcp = select(p, "position_m quaternion_wxyz")
                self.timestamp = r.get("timestamp")
        self.change = self.memory.update(cmd, r, turn)
        if rejected(cmd, r):
            self.failed = dict(
                reason=r.get("error", "未知"),
                stage=r.get("failure_stage", "未知"),
                executed=False
                if r.get("failure_stage") in ("validation", "preflight")
                and r.get("elapsed_s") == 0
                else "未知",
            )
        if not self.memory.active:
            self.failed = None

    def note(self):
        v = self.memory.active
        if not v:
            return None
        cmd = v["cmd"]
        payload = dict(
            last_request=cmd,
            space="世界系相对位移"
            if cmd["name"] == "move_relative"
            else "世界系绝对位姿",
            units="m, m/s, wxyz",
            **self.failed,
            actual_tcp=self.last_tcp or "未知",
            tcp_time_s=self.timestamp if self.timestamp is not None else "未知",
            same_request_rejections=v["geom_count"],
        )
        return (
            "拒绝记录。check_collision 只检查当前状态，不代表候选终点或路径已通过。"
            + compact(payload)
        )


def fit(live, base, add_t, feedback, prior):
    """Preserve fixed instructions, the failure record and the most recent complete return."""
    cap = live.cfg["max_length"] - live.cfg["max_new_tokens"]
    original = live.length(base)
    prompt = deepcopy(base)
    if add_t:
        prompt[0]["content"] += "\n" + TASK
    t_cost = live.length(prompt) - original if add_t else 0
    if feedback:
        ensure(
            len(prompt) > 2 and prompt[2]["role"] == "user", "missing public history"
        )
        prompt[2]["content"] += "\n" + feedback
    size = live.length(prompt) if feedback else original + t_cost
    extra = size - original
    dropped = []
    if size > cap:
        head = prompt[:3]
        bundles = []
        j = 3
        while j < len(prompt):
            width = 2 if prompt[j]["role"] == "assistant" else 1
            pair = prompt[j : j + width]
            ensure(
                len(pair) == width and (width == 1 or pair[-1]["role"] == "tool"),
                "orphan tool reply",
            )
            bundles.append(pair)
            j += width
        keep = set(range(len(bundles)))
        names = [p[-1].get("name", "invalid") for p in bundles]
        preserve = {len(names) - 1}
        if feedback and prior:
            for i in reversed(range(len(bundles))):
                p = bundles[i]
                if len(p) == 2 and p[0]["tool_calls"][0]["function"] == prior["cmd"]:
                    preserve.add(i)
                    break
        # Trim only complete turns and never manufacture a new state.
        priority = {
            "check_motion_status": 0,
            "check_collision": 1,
            "get_suction_state": 2,
            "get_tcp_pose": 3,
            "observe_scene": 7,
            "detect_blood": 6,
            "localize_blood": 5,
        }
        for i in sorted(keep - preserve, key=lambda i: (priority.get(names[i], 4), i)):
            if size <= cap:
                break
            keep.remove(i)
            dropped.append(names[i])
            prompt = head + [m for k, p in enumerate(bundles) if k in keep for m in p]
            size = live.length(prompt)
    ensure(
        size <= cap and (not feedback or feedback in prompt[2]["content"]),
        "protected context overflow",
    )
    ensure(not add_t or prompt[0]["content"].endswith(TASK), "T missing")
    return prompt, dict(
        base_tokens=original,
        final_tokens=size,
        additional_tokens=extra,
        task_tokens=t_cost,
        feedback_tokens=extra - t_cost,
        net_tokens=size - original,
        removed_turns=dropped,
        removed_images=len(images(base)) - len(images(prompt)),
        base_hash=signature(base),
        feedback=feedback,
    )


class Variant(Live):
    def __init__(self, folder, arm):
        super().__init__(folder)
        self.arm = arm
        self.feedback = Feedback()
        self.audit = {}

    def record(self, cmd, res, frame, image):
        super().record(cmd, res, frame, image)
        self.feedback.ingest(cmd, res, len(self.history))

    def prompt(self):
        original = super().prompt()
        note = self.feedback.note() if "F" in self.arm else None
        prompt, info = fit(
            self, original, "T" in self.arm, note, self.feedback.memory.active
        )
        info.update(
            arm=self.arm,
            change=self.feedback.change,
            active=bool(self.feedback.memory.active),
            request_round=(self.feedback.memory.active or {}).get("round"),
        )
        self.audit = info
        return prompt

    def generate(self, model):
        cmd, log = super().generate(model)
        log["context_audit"] = self.audit
        return cmd, log
