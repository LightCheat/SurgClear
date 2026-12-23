"""B. Public instrument feedback. No tool/controller handles or automatic reads."""

from copy import deepcopy
from math import isfinite

MOTION = ("move_to_pose", "move_relative", "retreat", "wait")
READS = {
    "get_tcp_pose": "tcp",
    "check_collision": "collision",
    "check_motion_status": "motion",
}
# The public reset contract is fixed for all five groups, not read from a scene.
RESET = {
    "name": "reset",
    "step_id": 0,
    "decision_id": 0,
    "substep_index": 0,
    "sim_s": 0.0,
}


def source(event):
    return {
        "name": (event.get("command") or {}).get("name"),
        "step_id": event.get("step_id"),
        "decision_id": event["decision_id"],
        "substep_index": event["substep_index"],
        "sim_s": event["end_s"],
    }


def stamp(src):
    if src is None:
        return ""
    i = src["step_id"]
    return f"@{i}" if i is not None else f"@d{src['decision_id']}"


def switch(value):
    return "?" if value is None else "开" if value else "关"


def pump_reply(name, reply):
    # Status returns the pump as of the last motion, *not* the current pump.
    if name in MOTION:
        return reply.get("pump"), None
    if name == "get_robot_state":
        reply = reply.get("suction", {})
    elif name not in ("set_suction", "set_suction_level", "get_suction_state"):
        return None, None
    return reply.get("enabled"), reply.get("level")


def _pose(p):
    if not isinstance(p, dict):
        return None
    pos, rot = p.get("position_m"), p.get("quaternion_wxyz")
    if (
        p.get("frame", "world") == "world"
        and isinstance(pos, list)
        and isinstance(rot, list)
        and len(pos) == 3
        and len(rot) == 4
        and all(type(x) in (int, float) and isfinite(x) for x in [*pos, *rot])
    ):
        return {"position_m": list(pos), "quaternion_wxyz": list(rot)}


class State:
    """The latest accepted public evidence, including failed motion replies.

    A repeated read means the corresponding result was known before the query.
    It says nothing about whether the policy could have skipped verification.
    """

    def __init__(self):
        self.values = {
            "tcp": None,
            "motion": None,
            "last_rejection": None,
            "collision": None,
            "pump_enabled": False,
            "level": 1.0,
        }
        self.sources = {
            k: (RESET.copy() if v is not None else None) for k, v in self.values.items()
        }
        self.repeat_queries = dict.fromkeys(READS, 0)
        self.last_query_repeated = False

    def _set(self, key, value, src, reason=None):
        self.values[key] = value
        self.sources[key] = dict(src, invalidated=reason) if reason else src

    def update_state(self, public_event):
        e = public_event
        src = source(e)
        name, r = src["name"], e["feedback"]
        self.last_query_repeated = False
        if not e["executed"]:
            if name in MOTION and not r.get("ok"):
                self._set(
                    "last_rejection",
                    {
                        "action": name,
                        "error": r.get("error"),
                        "failure_stage": "request",
                        "executed": False,
                    },
                    src,
                )
            return
        if name in READS and self.values[READS[name]] is not None:
            self.repeat_queries[name] += 1
            self.last_query_repeated = True
        ok = r.get("ok") is True
        if (
            name == "check_motion_status"
            and r.get("action") == "idle"
            and self.values["motion"] is None
        ):
            self._set(
                "motion", {"action": "idle", "ok": ok, "min_clearance_m": None}, src
            )
        if name in MOTION:
            rec = {
                "action": name,
                "ok": ok,
                "min_clearance_m": r.get("min_clearance_m"),
            }
            if not ok:
                rec.update(
                    error=r.get("error", r.get("code")),
                    failure_stage=r.get("failure_stage"),
                )
                self._set("last_rejection", dict(rec, executed=True), src)
            self._set("motion", rec, src)
            if e["end_s"] > e["start_s"] or r.get("elapsed_s", 0) > 0:
                # The attempted path (including a rejected endpoint) does not
                # measure clearance at the accepted state.
                for k in ("tcp", "collision"):
                    self._set(k, None, src, "time_advanced")
        if name in MOTION or (ok and name in ("get_robot_state", "get_tcp_pose")):
            pose = _pose(r if name == "get_tcp_pose" else r.get("tcp", {}))
            if pose is not None:
                self._set("tcp", pose, src)
        if ok and name in ("get_robot_state", "check_collision"):
            data = r if name == "check_collision" else r.get("collision", {})
            if (
                isinstance(data, dict)
                and data.get("ok", True)
                and isinstance(data.get("collision"), bool)
                and isinstance(data.get("unsafe"), bool)
            ):
                self._set(
                    "collision",
                    {
                        "collision": data["collision"],
                        "unsafe": data["unsafe"],
                        "clearance_m": data.get("clearance_m"),
                    },
                    src,
                )
        enabled, level = pump_reply(name, r)
        if isinstance(enabled, bool):
            self._set("pump_enabled", enabled, src)
        elif name in MOTION or name == "set_suction":
            self._set("pump_enabled", None, src, "missing_pump_reply")
        if level is not None:
            self._set("level", level, src)

    def snapshot(self):
        return deepcopy(
            dict(
                self.values,
                sources=self.sources,
                repeat_queries=self.repeat_queries,
                last_query_repeated=self.last_query_repeated,
            )
        )

    def render_state(self, *, compact=False):
        v = self.values

        def at(k):
            return stamp(self.sources[k])

        def arr(xs):
            return "[" + ",".join(str(x) for x in xs) + "]"

        p, m, c = v["tcp"], v["motion"], v["collision"]
        tcp = arr(p["position_m"]) + arr(p["quaternion_wxyz"]) + at("tcp") if p else "?"
        motion = "?"
        if m:
            motion = m["action"] + ("成功" if m["ok"] else "失败") + at("motion")
            if m["min_clearance_m"] is not None and not compact:
                motion += " 已执行段最小间隙m" + str(m["min_clearance_m"])
        reject = v["last_rejection"]
        if reject and (
            not m
            or not m["ok"]
            or self.sources["last_rejection"]["decision_id"]
            >= self.sources["motion"]["decision_id"]
        ):
            motion += (
                f" 最近拒绝{reject['action']} {reject['failure_stage']}/{reject['error']}"
                + at("last_rejection")
            )
        collision = "?"
        if c:
            collision = (
                f"{int(c['collision'])}/{int(c['unsafe'])}/{c['clearance_m']}"
                + at("collision")
            )
        pump = (
            switch(v["pump_enabled"])
            + at("pump_enabled")
            + " 强度"
            + str(v["level"])
            + at("level")
        )
        return (
            f"已知状态(@步骤,0复位,?未知)，有效时无需重复查询，可核验。实测TCP米,wxyz{tcp}。"
            f"最近{motion}。当前碰撞/unsafe/间隙m={collision}，不保证路径。泵{pump}。"
        )
