"""Causal public tool history. The only supervised message is the final decision."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experts.suction_strategy import choose_sample
from rua_agent.context_manager import SYSTEM, compact
from rua_agent.observation_manager import ObservationManager
from rua_agent.tool_executor import ERRORS, display
from rua_agent.tool_schema import validate
from trajectory_collection.trajectory_schema import INSTRUCTION, public, rows

FNS = {"move_to_pose", "move_relative", "retreat", "wait"}
START = [dict(role="system", content=SYSTEM), dict(role="user", content=INSTRUCTION)]


def action(cmd):
    if validate(cmd["name"], cmd["arguments"]):
        raise ValueError(cmd)
    return dict(role="assistant", content="", tool_calls=[dict(type="function", function=cmd)])


def picture(root, source):
    content = source.read_bytes()
    rel = Path("images") / (hashlib.sha256(content).hexdigest() + ".png")
    if root is None:
        return rel.as_posix()
    dest = root / rel
    if not dest.exists():
        dest.write_bytes(content)
    return rel.as_posix()


def select(data, fields):
    return {key: data[key] for key in fields.split() if key in data}


def short(name, r):
    # Only reduce public values. Keep units, measured and rejected poses distinct.
    fields = "ok error code frame_id frame_expired warning"
    if name == "get_robot_state":
        fields += " tcp limits suction remaining_s"
    elif name == "detect_blood" and "regions" in r:
        fields += " visible_pixels region_count regions"
        r = dict(r, regions=[select(t, "id area_pixels confidence") for t in r["regions"]])
    elif name == "localize_blood":
        fields += " target_id status"
        if r.get("samples"):
            fields += " samples"
        else:
            fields += " position_world surface_normal_world"
    elif name in FNS or name == "check_motion_status":
        fields += " action tcp pump elapsed_s min_clearance_m failure_stage"
        if not r["ok"]:
            fields += " target"
    else:
        return r
    return select(r, fields)


@dataclass
class Turn:
    cmd: dict
    feedback: dict
    frame: int | None
    image: str | None = None

    @property
    def name(self):
        return self.cmd["name"]

    def pair(self):
        content = compact(short(self.name, self.feedback))
        if self.image:
            content = [dict(type="text", text=content), dict(type="image", image=self.image)]
        return [action(self.cmd), dict(role="tool", name=self.name, content=content)]


def convert(folder, root):
    """Return full causal turns. No action metadata, ground truth or evaluator input."""
    obs = ObservationManager()
    history = []
    previous = []
    candidates = {}
    for r in rows(folder / "trajectory.jsonl"):
        cmd = r["tool_call"]
        name = cmd["name"]
        if obs.check(name, cmd["arguments"]):
            raise ValueError("stale source observation")
        resp = public(r["tool_response"])
        rgb = resp.pop("rgb_path", None)
        resp.pop("depth_path", None)
        resp.pop("mask_path", None)
        resp.setdefault("ok", True)
        if not resp["ok"]:
            resp["error"] = ERRORS.get(resp["code"], resp["code"].upper())
        if name == "observe_scene":
            candidates.clear()
        if name == "localize_blood":
            if not resp.get("position_world"):
                resp.update(ok=False, error="TARGET_LOST")
            if resp.get("samples"):
                # Select ONE measured sample for EVERY region using only past points,
                # never the next action, evaluator, or expert's selected target ID.
                sample = choose_sample(resp, "multi", previous)
                candidates[resp["target_id"]] = sample
                resp["samples"] = [
                    select(sample, "position_world surface_normal_world nearby_top_m")
                ]
        if name == "move_to_pose" and candidates and obs.frame is not None:
            # The executed approach reveals the visited patch for subsequent observations.
            from experts.pose_generator import waypoints

            limits = history[0].feedback.get("limits")
            if limits and resp["ok"]:
                for sample in candidates.values():
                    p = waypoints(sample, limits)["approach"]
                    if np.allclose(p[:2], cmd["arguments"]["position_m"][:2], atol=1e-8, rtol=0):
                        previous.append(np.array(sample["position_world"]))
                        break
        obs.update(name, resp)
        history.append(
            Turn(cmd, display(resp), obs.frame, picture(root, folder / rgb) if rgb else None)
        )
    return history


def find(history, name):
    return [i for i, t in enumerate(history) if t.name == name]


def window(history, answer, kind, *, extra="", required=()):
    """Prioritize whole evidence turns; trim only optional history if over budget."""
    keep = set(required)
    if history:
        keep.add(len(history) - 1)
    views = find(history, "observe_scene")
    compare_views = kind == "review" or (
        kind == "recovery"
        and history
        and history[-1].feedback.get("warning") == "NO_SUCTION_PROGRESS"
    )
    if views:
        keep.add(views[-1])
        if (
            compare_views
            or (
                kind == "termination"
                and not answer.get("tool_calls")
                and "completed" in answer["content"]
            )
        ) and len(views) > 1:
            keep.add(views[-2])
        for i in list(keep):
            if i in views and i + 1 < len(history) and history[i + 1].name == "detect_blood":
                keep.add(i + 1)
    name = answer.get("tool_calls", [{"function": {"name": "finish"}}])[0]["function"]["name"]
    if (
        name in ("move_to_pose", "move_relative", "get_tcp_pose", "localize_blood")
        and kind != "spatial"
    ):
        cycle = range(views[-1] if views else 0, len(history))
        candidates = [i for i in cycle if history[i].name == "localize_blood"]
        travel = [
            i for i in cycle if history[i].name == "move_to_pose" and history[i].feedback["ok"]
        ]
        if any(history[i].name == "retreat" for i in cycle):
            candidates = []
        elif travel and candidates:
            # After the initial traverse the chosen XY is public. Retain the
            # matching patch instead of unrelated regions from that old frame.
            xy = history[travel[0]].cmd["arguments"]["position_m"][:2]

            def distance(i):
                sample = history[i].feedback.get("samples", [])
                return (
                    np.linalg.norm(np.subtract(xy, sample[0]["position_world"][:2]))
                    if sample
                    else float("inf")
                )

            candidates = [min(candidates, key=distance)]
        keep.update(candidates)
        if name in ("move_to_pose", "move_relative"):
            for i in reversed(range(len(history))):
                if history[i].name in FNS | {"get_tcp_pose", "get_robot_state"}:
                    keep.add(i)
                    break
    if kind == "spatial":
        # The goal is provided explicitly. Include the measured TCP and frame.
        for i in reversed(range(len(history))):
            if history[i].name in FNS | {"get_tcp_pose"}:
                keep.add(i)
                break
    if compare_views:
        for fn in ["wait", "retreat", "set_suction"]:
            keep.update(find(history, fn)[-1:])
    if name == "finish":
        for fn in ["get_suction_state", "retreat", "check_collision"]:
            keep.update(find(history, fn)[-1:])
    if name == "set_suction" and answer["tool_calls"][0]["function"]["arguments"]["enabled"]:
        keep.update(find(history, "move_relative")[-1:])
    latest = history[-1].frame if history else None
    note = dict(valid_frame=latest)
    for t in reversed(history):
        if "pump" in t.feedback and t.name != "check_motion_status":
            note["pump"] = t.feedback["pump"]
            break
        if "enabled" in t.feedback:
            note["pump"] = t.feedback["enabled"]
            break
    if (
        history
        and history[0].name == "get_robot_state"
        and name == "move_to_pose"
        and history[-1].name == "check_collision"
        and find(history, "retreat")
        and find(history, "retreat")[-1] > views[-1]
    ):
        note["home_tcp"] = history[0].feedback["tcp"]
    start = START.copy()
    if history:
        start.append(
            dict(
                role="user", content="公开历史节选。按调用顺序列出，旧图仅供对比。" + compact(note)
            )
        )
    tail = ([dict(role="user", content=extra)] if extra else []) + [answer]
    # Only additional recent turns from the current cycle. No orphaned replies.
    optional = [
        i
        for i in range(len(history) - 1, max(-1, len(history) - 9), -1)
        if i not in keep
        and history[i].name not in ("observe_scene", "localize_blood", "detect_blood")
    ]

    def assemble(n):
        msgs = start.copy()
        for i in sorted(keep.union(optional[:n])):
            msgs.extend(history[i].pair())
        return msgs + tail

    return assemble, len(optional)
