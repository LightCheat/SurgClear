"""Public endpoint reconstruction; no access to private geometry or expert plans."""

import math

import numpy as np

from .common import RULES

MOVES = ("move_relative", "move_to_pose")


def endpoint(cmd, tcp):
    if not tcp or cmd["name"] not in MOVES:
        return None
    a = cmd["arguments"]
    if cmd["name"] == "move_to_pose":
        xyz = a["position_m"]
    else:
        xyz = np.add(tcp["position_m"], a["delta_m"]).tolist()
    return dict(
        position_m=xyz, quaternion_wxyz=a.get("quaternion_wxyz", tcp["quaternion_wxyz"])
    )


def distance(a, b):
    return float(np.linalg.norm(np.subtract(a, b))) * 1000


def angular(a, b):
    u, v = np.array(a, dtype=float), np.array(b, dtype=float)
    return math.degrees(
        2
        * math.acos(
            min(1.0, abs(float((u / np.linalg.norm(u)) @ (v / np.linalg.norm(v)))))
        )
    )


def same(a, b):
    return bool(
        a
        and b
        and distance(a["position_m"], b["position_m"]) <= RULES["position_mm"]
        and angular(a["quaternion_wxyz"], b["quaternion_wxyz"]) <= RULES["angle_deg"]
    )


def rejected(cmd, r):
    return bool(
        cmd
        and cmd.get("name") in MOVES
        and r.get("failure_stage") in ("validation", "preflight")
        and not r["ok"]
    )


class Memory:
    """Same rules for both public events and evaluator-side full-precision requests."""

    def __init__(self):
        self.current = []
        self.evidence = None
        self.pump = self.level = None
        self.last = None
        self.epoch = 0
        self.exact = self.geometric = self.chain = self.longest = 0

    def update(self, cmd, r, idx, before=None):
        reason = "retain"
        n = (cmd or {}).get("name")
        if n is None or n == "check_motion_status":
            return reason
        state = r.get("suction", {}) if n == "get_robot_state" else r
        pump = state.get("enabled", state.get("pump"))
        level = state.get("level")
        if r.get("elapsed_s", 0) > 0:
            reason = "time"
        if self.pump is not None and pump is not None and pump != self.pump:
            reason = "pump"
        if self.level is not None and level is not None and level != self.level:
            reason = "level"
        if pump is not None:
            self.pump = pump
        if level is not None:
            self.level = level
        if n == "observe_scene" and r.get("frame_id") is not None:
            reason = "new_frame"
            self.evidence = None
        if n == "localize_blood" and r.get("position_world") and r.get("ok", True):
            key = (r.get("frame_id"), r.get("target_id"), r["position_world"])
            if self.evidence != key:
                reason = "new_target"
            self.evidence = key
        if reason != "retain":
            self.current.clear()
            self.chain = 0
            self.epoch += 1
        if rejected(cmd, r):
            # Rejected preflight never changes TCP. In F only the public TCP is available.
            end = endpoint(cmd, before or r.get("tcp"))
            nr = sum(same(end, x["goal"]) for x in self.current)
            exact = sum(x["cmd"] == cmd for x in self.current)
            self.exact += int(exact > 0)
            self.geometric += int(nr > 0)
            self.chain = (
                self.chain + 1
                if self.current and same(end, self.current[-1]["goal"])
                else 1
            )
            self.longest = max(self.longest, self.chain)
            self.last = dict(
                round=idx,
                cmd=cmd,
                goal=end,
                exact_count=exact + 1,
                geom_count=nr + 1,
                epoch=self.epoch,
                cause=r.get("error", r.get("code")),
                chain=self.chain,
            )
            self.current.append(self.last)
            return "update" if nr else "new_rejection"
        return reason

    @property
    def active(self):
        return self.current[-1] if self.current else None
