"""D. Causal public visual evidence, pump/retreat evidence and exact budgets."""

from copy import deepcopy

from .state import MOTION, RESET, pump_reply, source, stamp, switch

BUDGET = {"remaining_requests": 240, "remaining_rounds": 256, "remaining_sim_s": 75.0}
NO_IMPROVEMENT_RATIO = 0.98


class Progress:
    """Memory is independent of the short model context.

    Only an accepted interval while pumping makes consecutive distinct views
    comparable. Fresh review persists as historical evidence when the live
    detection expires. It resets on the next pump segment.
    """

    def __init__(self):
        self.values = dict(
            initial_visible_pixels=None,
            initial_frame=None,
            current_visible_pixels=None,
            current_frame=None,
            recent_visible_pixels=[],
            consecutive_no_improvement=0,
            pump_enabled=False,
            retreated=False,
            fresh_visual_review=False,
            review_frame=None,
            **BUDGET,
        )
        self.sources = {
            k: (RESET.copy() if v is not None else None) for k, v in self.values.items()
        }
        self.view = None
        self.serial = 0
        self.closed = None
        self.pumped_since_view = False

    def _set(self, key, value, src, reason=None):
        self.values[key] = value
        self.sources[key] = dict(src, invalidated=reason) if reason else src

    def _invalidate(self, src, reason):
        if self.view is not None:
            self._set("current_visible_pixels", None, src, reason)
            self._set("current_frame", None, src, reason)
            self.view = None

    def update_progress(self, public_event, budget):
        e = public_event
        src = source(e)
        for key in BUDGET:
            self._set(key, budget[key], src)
        if not e["executed"]:
            # Wrong requested frame does not invalidate the actual active frame.
            if self.view and (
                e["frame_after"] != self.view["frame_id"]
                or e["end_s"] != self.view["sim_s"]
            ):
                self._invalidate(src, "frame_changed")
            return
        name, r = src["name"], e["feedback"]
        ok = r.get("ok") is True
        f, t = e["frame_after"], e["end_s"]
        advanced = t > e["start_s"]
        old = self.values["pump_enabled"]
        if old and advanced and name in MOTION and name != "retreat":
            self.pumped_since_view = True
        enabled, _ = pump_reply(name, r)
        if isinstance(enabled, bool):
            self._set("pump_enabled", enabled, src)
        elif name in MOTION or name == "set_suction":
            self._set("pump_enabled", None, src, "missing_pump_reply")
        active = self.values["pump_enabled"]
        if old != active:
            self.closed = src if old is True and active is False else None
            self._set("fresh_visual_review", False, src, "pump_changed")
            self._set("review_frame", None, src, "pump_changed")
            if active:
                self._set("retreated", False, src, "new_pump_segment")
        if name == "retreat":
            self._set("retreated", ok, src, None if ok else "retreat_failed")
        elif name in ("move_relative", "move_to_pose") and (ok or advanced):
            self._set("retreated", False, src, "pose_changed")
        if advanced or r.get("frame_expired") or old != active:
            self._invalidate(src, "time_advanced" if advanced else "frame_expired")
        elif self.view and (f != self.view["frame_id"] or t != self.view["sim_s"]):
            self._invalidate(src, "frame_changed")
        if not ok or type(f) is not int or r.get("frame_id") != f or advanced:
            return
        # display() rounds public timestamps to 7 decimals, unlike the event clock.
        if abs(r.get("timestamp", t) - t) > 1e-7 or r.get("frame_expired"):
            return
        if name == "observe_scene" and f > self.serial:
            self.serial = f
            self.view = dict(src, frame_id=f)
        if (
            name == "detect_blood"
            and self.view
            and self.view["frame_id"] == f == e["frame_before"]
            and self.view["sim_s"] == e["start_s"]
            and (e["command"].get("arguments") or {}).get("frame_id", f) == f
        ):
            area = r.get("visible_pixels")
            if type(area) is int and area >= 0:
                self._detect(src, f, area)

    def _detect(self, src, f, area):
        v = self.values
        recent = v["recent_visible_pixels"]
        if recent and recent[-1]["frame_id"] == f:
            return
        if not recent:
            self._set("initial_visible_pixels", area, src)
            self._set("initial_frame", f, src)
        elif self.pumped_since_view:
            prev = recent[-1]["visible_pixels"]
            no_change = prev > 0 and area >= NO_IMPROVEMENT_RATIO * prev
            self._set(
                "consecutive_no_improvement",
                v["consecutive_no_improvement"] + 1 if no_change else 0,
                src,
            )
        self.pumped_since_view = False
        item = {
            "frame_id": f,
            "visible_pixels": area,
            "observe": self.view,
            "detect": src,
        }
        self._set("recent_visible_pixels", recent[-2:] + [item], src)
        self._set("current_visible_pixels", area, src)
        self._set("current_frame", f, src)
        if self.closed and v["pump_enabled"] is False:
            # A changed pump invalidated every observation predating the close.
            self._set("fresh_visual_review", True, src)
            self._set("review_frame", f, src)

    def snapshot(self):
        return deepcopy(
            dict(
                self.values,
                sources=self.sources,
                view=self.view,
                pump_closed=self.closed,
                pumped_since_view=self.pumped_since_view,
            )
        )

    def render_progress(self, *, with_state=False, compact=False):
        v = self.values

        def at(k):
            return stamp(self.sources[k])

        def fp(i, p):
            return f"{i}/{p}" if i is not None else "?"

        initial = fp(v["initial_frame"], v["initial_visible_pixels"])
        current = fp(v["current_frame"], v["current_visible_pixels"])
        recent = ",".join(
            fp(x["frame_id"], x["visible_pixels"]) for x in v["recent_visible_pixels"]
        )
        pump = (
            ""
            if with_state
            else "泵" + switch(v["pump_enabled"]) + at("pump_enabled") + "。"
        )
        ret = ("是" if v["retreated"] else "否") + at("retreated")
        review = f"帧{v['review_frame']}" if v["fresh_visual_review"] else "未确认"
        explain = (
            "趋势与预算仅供参考。"
            if compact
            else "可见趋势与余量仅供参考，按证据处理和复查，关泵撤离后如实报completed或unable。"
        )
        return (
            f"检测帧/像素 初{initial} 当前{current} 最近[{recent}]。"
            f"吸引后连续未改善{v['consecutive_no_improvement']}次。"
            f"{pump}本段已撤离{ret} 关泵后复查{review}。"
            f"剩余请求/轮/秒 {v['remaining_requests']}/{v['remaining_rounds']}/{v['remaining_sim_s']:.3f}。"
            + explain
        )
