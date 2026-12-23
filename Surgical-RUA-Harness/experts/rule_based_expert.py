"""Rule-based policies. Visual decisions receive only the public instrument and camera tools."""

from dataclasses import dataclass

import numpy as np

from .pose_generator import waypoints
from .suction_strategy import choose_sample, dwell
from .target_selector import STRATEGIES, rank_targets
from .task_state_machine import Blocked, Halt, Motion
from .termination import Progress


@dataclass(frozen=True)
class Config:
    selector: str = "weighted_score"
    strategy: str = "multi"
    weights: tuple = (0.5, 0.3, 0.2)
    clear_pixels: int = 18
    clear_frames: int = 2
    operations: int = 8
    stalls: int = 4

    def __post_init__(self):
        if self.selector not in STRATEGIES or self.strategy not in ("single", "multi"):
            raise ValueError("未知策略")
        if (
            len(self.weights) != 3
            or not np.isfinite(self.weights).all()
            or min(self.weights) < 0
            or not sum(self.weights)
        ):
            raise ValueError("综合评分需要三个非负权重，和必须大于零")
        if min(self.operations, self.stalls, self.clear_frames) < 1 or self.clear_pixels < 0:
            raise ValueError("终止参数无效")


class VisualExpert:
    def __init__(self, invoke, config=Config()):
        self.bot = Motion(invoke)
        self.cfg = config
        self.progress = Progress(
            config.stalls, config.clear_pixels, config.clear_frames, config.operations
        )

    def candidates(self, det):
        targets = []
        for region in det["regions"]:
            t = self.bot.checked(
                "localize_blood",
                "measure_region",
                frame_id=det["frame_id"],
                target_id=region["id"],
                sample_count=1 if self.cfg.strategy == "single" else 10,
            )
            if t["samples"]:
                targets.append(t)
        return targets

    def assess(self, det):
        return sum(t["area_pixels"] for t in det["regions"]), self.candidates(det)

    def loop(self):
        bot, cfg, progress = self.bot, self.cfg, self.progress
        bot.begin()
        while True:
            bot.decision = {}
            bot.phase = "observe"
            frame = bot.checked("observe_scene", "fresh_view")
            det = bot.checked("detect_blood", "measure_residual", frame_id=frame["frame_id"])
            pixels, targets = self.assess(det)
            progress.observe(pixels)
            reason = progress.stop()
            if reason:
                return reason
            if progress.clear:
                bot.checked("wait", "confirm_clear_view", duration_s=0.12)
                continue
            viable = [t for t in targets if t["target_id"] not in progress.blocked]
            if not viable:
                return "unreachable" if targets else "no_localization"
            tcp = bot.checked("get_tcp_pose", "rank_from_tcp")["position_m"]
            ranked = rank_targets(viable, tcp, cfg.selector, cfg.weights)
            target = min(ranked, key=lambda t: progress.strikes.get(t["target_id"], 0))
            tid = target["target_id"]
            sample = choose_sample(target, cfg.strategy, progress.history)
            retry = progress.strikes.get(tid, 0)
            plan = waypoints(sample, bot.limits, retry)
            bot.decision = dict(
                target_id=tid,
                source_frame_id=frame["frame_id"],
                candidate_count=len(viable),
                selection_score=target["score"],
                selection_rule=cfg.selector,
                sample_index=target["samples"].index(sample),
                retry=retry,
            )
            progress.history.append(np.array(sample["position_world"]))
            progress.operations += 1
            try:
                bot.execute(plan, dwell(target))
                progress.previous = tid, pixels
            except Blocked:
                progress.fail(tid)
                bot.return_home()

    def run(self):
        reason = "safety_stop"
        try:
            reason = self.loop()
        except Halt as exc:
            reason = str(exc)
        finally:
            try:
                self.bot.finish(reason)
            except Halt:
                reason = "safety_stop"
        return dict(
            reason=reason,
            operations=self.progress.operations,
            clear_frames=self.progress.clear,
            returned_home=self.bot.ready,
        )
