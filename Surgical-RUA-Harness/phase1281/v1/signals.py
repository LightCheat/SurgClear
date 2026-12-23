"""Causal R/L signals. Only phase128.policy.projection events enter this module."""

from copy import deepcopy
import json
import math

from phase125.geometry import MOVES, endpoint, same
from phase128.v1.memory import Progress, BUDGET
from phase128.v1.state import State

WINDOW = 12
PERIOD_MAX = 8


def period(keys):
    for p in range(1, min(PERIOD_MAX, len(keys) // 2) + 1):
        run = keys[-2 * p :]
        if run[:p] == run[p:] and all(x[0] == run[0][0] for x in run):
            return p
    return None


def goal(cmd, tcp):
    if not tcp:
        return None
    try:
        dest = endpoint(cmd, tcp)
        xyz = dest["position_m"]
        q = dest["quaternion_wxyz"]
        if (
            len(xyz) == 3
            and len(q) == 4
            and all(type(i) in (float, int) and math.isfinite(i) for i in (*xyz, *q))
            and 1e-12 < math.hypot(*q) < 1e12
        ):
            return dest
    except (TypeError, ValueError, KeyError, OverflowError):
        pass
    return None


class Tracker:
    def __init__(self):
        self.i = 0
        self.k = self.kind = self.first = None
        self.state, self.progress = State(), Progress()
        self.locs, self.rejections = [], []
        self.last = self.last_motion = self.last_detection = None
        self.epoch = 0
        self.change = self.target = None
        self.opened = self.closed = self.retreat = self.frame = None
        self.frame_source = None
        self.level = 1.0  # Public reset contract.

    def update(self, event, terminal=False):
        self.i += 1
        i = self.i
        e = dict(event)
        e.setdefault("decision_id", i)
        e.setdefault("substep_index", 1)
        e.setdefault("start_s", 0.0)
        e.setdefault("end_s", e["start_s"])
        cmd, f = e.get("command") or {}, e["feedback"]
        name = cmd.get("name")
        sent = e["executed"] is True
        ok = sent and f.get("ok") is True
        before, after = e["frame_before"], e["frame_after"]
        reject = (
            sent
            and name in MOVES
            and f.get("ok") is False
            and f.get("failure_stage") in ("preflight", "validation")
        )
        self.rejections = [r for r in self.rejections if r["round"] > i - WINDOW]
        localized = (
            ok
            and name == "localize_blood"
            and before is not None
            and before == after == f.get("frame_id")
        )
        if localized:
            key = json.dumps(
                cmd.get("arguments", {}), sort_keys=True, separators=(",", ":")
            )
            self.locs = (self.locs + [(after, key)])[-2 * PERIOD_MAX :]
        else:
            self.locs.clear()
        prior = dict(self.state.values)
        self.state.update_state(e)
        now = self.state.values
        self.progress.update_progress(e, BUDGET)
        v = self.progress.values
        if ok and name in MOVES:
            self.last_motion = i
        if (
            v["recent_visible_pixels"]
            and v["recent_visible_pixels"][-1]["detect"]["decision_id"]
            == e["decision_id"]
        ):
            self.last_detection = i

        if now["pump_enabled"] is True and prior["pump_enabled"] is not True:
            self.opened, self.closed, self.retreat = i, None, None
        if (
            self.opened
            and prior["pump_enabled"] is True
            and now["pump_enabled"] is False
            and ok
            and name in ("set_suction", "set_suction_level", "retreat")
        ):
            self.closed = i
        if self.opened and ok and name == "retreat":
            self.retreat = i
        reasons = []
        if (
            before != after
            or self.frame != after
            or f.get("frame_expired")
            or (ok and name == "observe_scene")
        ):
            reasons.append("frame")
            self.target = None
        self.frame = after
        if reasons:
            self.frame_source = i
        if ok and name in MOVES:
            reasons.append("motion")
        if localized:
            target = (
                after,
                (cmd.get("arguments") or {}).get("target_id", f.get("target_id")),
                f.get("position_world"),
            )
            if target != self.target:
                reasons.append("target")
                self.target = target
        if e["end_s"] != e["start_s"]:
            reasons.append("time")
        if prior["tcp"] is not None and prior["tcp"] != now["tcp"]:
            reasons.append("pose")
        if prior["pump_enabled"] != now["pump_enabled"]:
            reasons.append("pump_enabled")
        if now["level"] is not None and now["level"] != self.level:
            self.level = now["level"]
            reasons.append("level")
        if reasons:
            self.epoch += 1
            self.change = dict(round=i, fields=reasons)
        if reject:
            # Rejection happens before movement. A pose returned with the rejection
            # is valid for reconstructing its own endpoint but never earlier requests.
            tcp = now["tcp"]
            dest = goal(cmd, tcp)
            peers = [r for r in self.rejections if r["epoch"] == self.epoch]
            matches = [r["round"] for r in peers if same(dest, r["goal"])]
            comparable = dest and peers and all(r["goal"] for r in peers)
            self.last = dict(
                round=i,
                name=name,
                error=f.get("error") or f.get("code"),
                stage=f["failure_stage"],
                epoch=self.epoch,
                goal=dest,
                tcp_source=self.state.sources["tcp"],
                matched=matches,
                peers=[r["round"] for r in peers],
                repeated=True if matches else False if comparable else None,
            )
            self.rejections.append(self.last)
        cycle = period(self.locs)
        if not terminal and self.k is None and (len(self.rejections) >= 2 or cycle):
            self.k, self.kind = i, "R" if len(self.rejections) >= 2 else f"L{cycle}"
            self.first = dict(
                k=i,
                kind=self.kind,
                rejected=[x["round"] for x in self.rejections],
                cycle=cycle,
                frame=after,
            )
        return self.k == i

    def snapshot(self):
        v = self.progress.values
        recent = v["recent_visible_pixels"]
        valid = self.frame is not None and self.progress.view is not None
        trend = None
        if valid and len(recent) >= 2 and v["current_frame"] == self.frame:
            delta = recent[-1]["visible_pixels"] - recent[-2]["visible_pixels"]
            trend = "增" if delta > 0 else "减" if delta < 0 else "平"
        p = period(self.locs)
        return deepcopy(
            dict(
                round=self.i,
                k=self.k,
                kind=self.kind,
                trigger=self.first,
                rejected=[r["round"] for r in self.rejections],
                last=self.last,
                epoch=self.epoch,
                change=self.change,
                cycle=p,
                cycle_rounds=list(range(self.i - 2 * p + 1, self.i + 1)) if p else [],
                last_motion=self.last_motion,
                last_detection=self.last_detection,
                opened=self.opened,
                closed=self.closed,
                retreat=self.retreat,
                review=v["fresh_visual_review"],
                review_frame=v["review_frame"],
                review_source=self.progress.sources["fresh_visual_review"],
                frame=self.frame,
                frame_source=self.frame_source,
                valid=valid,
                cycle_frame=self.frame if p else None,
                trend=trend,
                trend_sources=[r["detect"]["decision_id"] for r in recent[-2:]],
            )
        )

    def render(self, group, requests_left, rounds_left, compact=False):
        if self.k is None or group not in ("D1", "D2"):
            return ""
        from .notes import render

        return render(self.snapshot(), group, requests_left, rounds_left, compact)
