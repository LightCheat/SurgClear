"""Execute guarded atomic calls. No references to simulator internals."""

import numpy as np


class Halt(Exception):
    pass


class Blocked(Exception):
    pass


class Motion:
    def __init__(self, invoke):
        self.invoke = invoke
        self.decision = {}
        self.phase = "start"
        self.time = 0.0
        self.ready = False
        self.stopped = False

    def call(self, name, reason, **args):
        decision = {**self.decision, "phase": self.phase, "reason_code": reason}
        result = self.invoke(name, args, decision)
        self.time = result.get("timestamp", self.time)
        return result

    def checked(self, name, reason, **args):
        result = self.call(name, reason, **args)
        if not result.get("ok", True):
            if result["code"] == "episode_limit":
                raise Halt("time_limit")
            raise Halt("safety_stop")
        return result

    def guard(self):
        if self.checked("check_collision", "confirm_clearance")["unsafe"]:
            raise Halt("safety_stop")

    def move(self, name, reason, *, recoverable=False, **args):
        resp = self.call(name, reason, speed_m_s=0.075, **args)
        status = self.call("check_motion_status", "verify_tracking")
        if not resp["ok"] or not status["ok"]:
            if status["code"] == "episode_limit":
                raise Halt("time_limit")
            if (
                recoverable
                and status.get("failure_stage") == "preflight"
                and status["code"]
                in (
                    "collision",
                    "clearance_limit",
                    "workspace_limit",
                    "ik_unreachable",
                    "tilt_limit",
                    "joint_limit",
                )
            ):
                self.guard()
                raise Blocked()
            raise Halt("safety_stop")
        self.guard()

    def begin(self):
        state = self.checked("get_robot_state", "initialize")
        self.end = state["timestamp"] + state["remaining_s"]
        self.home = state["tcp"]
        self.limits = state["limits"]
        self.guard()
        self.checked("set_suction", "disarm", enabled=False)
        self.checked("set_suction_level", "nominal_flow", level=1.0)
        self.ready = True

    def return_home(self):
        if self.ready:
            return
        self.phase = "withdraw"
        self.move("retreat", "clear_tissue")
        self.move(
            "move_to_pose",
            "restore_observation_pose",
            position_m=self.home["position_m"],
            quaternion_wxyz=self.home["quaternion_wxyz"],
        )
        self.ready = True

    def execute(self, plan, duration):
        home = self.home["position_m"]
        top = [*plan["approach"][:2], home[2]]
        # Reserve time for the ascent and the return to the observation viewpoint.
        travel = np.linalg.norm(np.subtract(home, top)) + np.linalg.norm(
            np.subtract(top, plan["suction"])
        )
        if self.end - self.time < 2 * travel * 1.7 / 0.075 + duration + 2.2:
            raise Halt("time_limit")
        self.phase = "approach"
        self.ready = False
        self.move("move_to_pose", "traverse_above_rim", position_m=top, recoverable=True)
        self.move(
            "move_to_pose",
            "preapproach",
            position_m=plan["approach"],
            quaternion_wxyz=plan["quaternion"],
            recoverable=True,
        )
        p = self.checked("get_tcp_pose", "measure_approach")["position_m"]
        self.phase = "descend"
        self.move(
            "move_relative",
            "align_intake",
            delta_m=np.subtract(plan["suction"], p).tolist(),
            recoverable=True,
        )
        self.phase = "suction"
        self.checked("set_suction", "start_intake", enabled=True)
        try:
            self.checked("wait", "hold_intake", duration_s=duration)
        finally:
            self.checked("set_suction", "stop_intake", enabled=False)
        self.return_home()

    def finish(self, reason):
        self.phase = "finish"
        self.decision = {}
        self.checked("set_suction", "final_disarm", enabled=False)
        if reason != "safety_stop":
            self.return_home()
        if self.checked("get_suction_state", "verify_pump_off")["enabled"]:
            raise Halt("safety_stop")
        self.guard()
