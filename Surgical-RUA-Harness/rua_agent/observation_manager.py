"""Frame lifetime and progress signals computed from public observations only."""


class ObservationManager:
    def __init__(self):
        self.frame = None
        self.regions = None
        self.area = None
        self.active = False
        self.pumped_since_view = False

    def check(self, name, args):
        if name not in ("detect_blood", "localize_blood"):
            return None
        if self.frame is None or args.get("frame_id", self.frame) != self.frame:
            return "STALE_OBSERVATION"
        if name == "localize_blood":
            if self.regions is None:
                return "DETECTION_REQUIRED"
            if args["target_id"] not in self.regions:
                return "TARGET_LOST"
        return None

    def update(self, name, result):
        if name == "observe_scene":
            self.frame = result["frame_id"]
            self.regions = None
        if name == "detect_blood":
            self.regions = {r["id"] for r in result["regions"]}
            area = sum(r["area_pixels"] for r in result["regions"])
            result["visible_pixels"] = area
            if (
                self.pumped_since_view
                and self.area is not None
                and self.area > 0
                and area >= 0.98 * self.area
            ):
                result["warning"] = "NO_SUCTION_PROGRESS"
            self.pumped_since_view = False
            self.area = area
        if name == "check_motion_status":
            return
        active = result.get("pump", self.active)
        if name in ("set_suction", "set_suction_level", "get_suction_state"):
            active = result.get("enabled", active)
        if name == "get_robot_state":
            active = result["suction"]["enabled"]
        elapsed = result.get("elapsed_s", 0.0)
        if elapsed > 0 and self.active and name != "retreat":
            self.pumped_since_view = True
        if elapsed > 0 or self.active != active:
            self.regions = None
            self.frame = None
            result["frame_expired"] = True
        self.active = active
