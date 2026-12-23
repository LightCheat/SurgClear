"""Host-side watchdog. It cannot issue task movements or switch on suction."""


class SafetyMonitor:
    def __init__(self, robot, invoke):
        self.robot, self.invoke = robot, invoke
        self.stopped = False
        self.cleanup = []

    def safe_end(self):
        state = self.robot.get_robot_state()
        return (
            not state["suction"]["enabled"]
            and not state["collision"]["unsafe"]
            and state["tcp"]["position_m"][2] >= self.robot.home_z - 0.00015
        )

    def after(self, name, result):
        self.stopped = bool(
            (
                name in ("move_to_pose", "move_relative", "retreat", "wait")
                and result.get("failure_stage") == "execution"
            )
            or self.robot.check_collision()["unsafe"]
        )
        if self.stopped:
            return "safety_stop"
        if (
            result.get("code") == "episode_limit"
            or self.robot.d.time + self.robot.dt > self.robot.scene.duration + 1e-9
        ):
            return "time_limit"
        return None

    def shutdown(self):
        def command(name, args):
            self.cleanup.append(name)
            self.invoke(
                name, args, dict(source="watchdog", reason_code="shutdown", phase="shutdown")
            )

        if self.robot.scene.pump:
            command("set_suction", dict(enabled=False))
        if not self.stopped and not self.safe_end() and not self.robot.check_collision()["unsafe"]:
            command("retreat", {})
