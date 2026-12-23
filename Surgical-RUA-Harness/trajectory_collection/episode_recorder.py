"""One-way boundary from public expert tools to an append-only trace and separate evaluator."""

import time
from collections import Counter

import mujoco as mj
import numpy as np
from PIL import Image

from blood_perception.dataset.annotation import get_blood_ground_truth

from .trajectory_schema import PRIVATE, VERSION, dump, public, write_line


class EpisodeRecorder:
    def __init__(self, folder, tools, robot, camera, seed, oracle=False):
        self.folder, self.tools, self.robot, self.camera = folder, tools, robot, camera
        self.seed, self.oracle = seed, oracle
        self.counts = Counter()
        self.errors = Counter()
        self.flags = Counter()
        self.views = []
        self.step = self.intakes = 0
        self.frame_id = self.view = self.pixels = None
        self.reference = mj.MjData(robot.m)
        mj.mj_copyData(self.reference, robot.m, robot.d)
        self.initial = float(robot.scene.film.volume_ml)
        self.start = time.perf_counter()
        self.clearance = robot.check_collision()["clearance_m"]
        self.hidden = False

    def __enter__(self):
        for name in ("rgb", "depth", "masks"):
            (self.folder / name).mkdir()
        self.log = (self.folder / "trajectory.jsonl").open("x", encoding="utf8")
        self.evaluation = (self.folder / "evaluation.jsonl").open("x", encoding="utf8")
        return self

    def __exit__(self, *exc):
        self.log.close()
        self.evaluation.close()

    def save_frame(self, resp):
        frame = self.tools.manager.perception_state.frame
        self.frame_id = resp["frame_id"]
        stem = f"{self.frame_id:06d}"
        self.view = dict(
            rgb_path=f"rgb/{stem}.png",
            depth_path=f"depth/{stem}.npy",
            timestamp=resp["timestamp"],
            camera_id=resp["camera_id"],
        )
        Image.fromarray(frame.rgb).save(self.folder / self.view["rgb_path"], compress_level=2)
        np.save(self.folder / self.view["depth_path"], frame.depth)
        if not self.views:
            dump(self.folder / "camera.json", frame.params.to_dict())
        mask = get_blood_ground_truth(self.camera, frame).mask
        self.views.append(dict(frame_id=self.frame_id, truth_pixels=int(mask.sum())))
        self.pixels = None

    def invoke(self, name, args, decision):
        if name not in self.tools.registry:
            raise ValueError(name)
        robot = self.robot
        # A pre-action snapshot references only data which were already observed.
        state = public(robot.get_robot_state())
        pre = dict(
            robot_state=state,
            suction_state=state["suction"],
            frame_id=self.frame_id,
            frame_valid=self.tools.manager.perception_state is not None,
            **(self.view or {}),
        )
        self.step += 1
        self.counts[name] += 1
        try:
            raw = getattr(self.tools, name)(**args)
        except Exception as exc:
            raw = {"ok": False, "code": "tool_exception", "error_type": type(exc).__name__}
            self.record(name, args, decision, pre, raw)
            raise
        if name == "observe_scene":
            self.save_frame(raw)
        if name == "detect_blood":
            self.pixels = int(raw["mask"].sum())
            self.views[-1]["predicted_pixels"] = self.pixels
            Image.fromarray(raw["mask"].astype("uint8") * 255).save(
                self.folder / f"masks/{self.frame_id:06d}.png"
            )
        self.record(name, args, decision, pre, raw)
        return public(raw)

    def record(self, name, args, decision, pre, raw):
        robot = self.robot
        clean = public({k: v for k, v in raw.items() if k not in ("rgb", "mask")})
        if "rgb" in raw:
            clean.update(self.view)
        if "mask" in raw:
            clean["mask_path"] = f"masks/{self.frame_id:06d}.png"
        if not raw.get("ok", True) and name != "check_motion_status":
            self.errors[raw["code"]] += 1
            self.flags[raw.get("failure_stage", "tool")] += 1
        if name == "set_suction" and raw.get("enabled"):
            self.intakes += 1
        status = robot.check_collision()
        if status["collision"]:
            self.flags["live_contact"] += 1
        if raw.get("min_clearance_m") is not None:
            self.clearance = min(self.clearance, raw["min_clearance_m"])
        if (
            name != "check_motion_status"
            and raw.get("failure_stage") == "execution"
            and raw.get("collision")
        ):
            self.flags["rejected_contact"] += 1
        public_decision = (
            decision if not self.oracle else {k: decision[k] for k in ("phase", "reason_code")}
        )
        write_line(
            self.log,
            dict(
                schema_version=VERSION,
                episode_id=self.folder.name,
                step_id=self.step,
                scenario_seed=self.seed,
                sim_time=pre["robot_state"]["timestamp"],
                end_time=robot.d.time,
                frame_id=self.frame_id,
                observation=pre,
                decision=public_decision,
                tool_call=dict(name=name, arguments=args),
                tool_response=clean,
                metrics=dict(
                    visible_blood_pixels=self.pixels
                    if self.tools.manager.perception_state
                    else None,
                    collision=status["collision"],
                ),
            ),
        )
        f = robot.scene.film
        write_line(
            self.evaluation,
            dict(
                step_id=self.step,
                sim_time=robot.d.time,
                remaining_ml=float(f.volume_ml),
                suction_ml=float(f.sucked_ml),
                overflow_ml=float(f.overflow_ml),
                tcp_path_m=robot.path_m,
                telemetry={k: v for k, v in raw.items() if k in PRIVATE},
                oracle_decision=decision if self.oracle else None,
                fixed_view=self.views[-1] if name == "detect_blood" else None,
            ),
        )

    def metrics(self, outcome, threshold, *, initial_truth=None):
        f = self.robot.scene.film
        empty = dict(frame_id=None, truth_pixels=None, predicted_pixels=None)
        first = dict(empty, **self.views[0]) if self.views else empty.copy()
        last = dict(empty, **self.views[-1]) if self.views else empty.copy()
        if initial_truth is not None:
            first["truth_pixels"] = initial_truth
        # Independent evaluation from the same camera and initial robot posture,
        # including when a safety stop has left the live tool in the field of view.
        frame = self.camera.capture()
        self.camera.renderer.update_scene(self.reference, camera=self.camera.index)
        truth = get_blood_ground_truth(self.camera, frame)
        last["truth_pixels"] = int(truth.mask.sum())

        def reduction(key):
            return 1 - last[key] / first[key] if first[key] and last[key] is not None else None

        removed = float(f.sucked_ml)
        ratio = removed / self.initial
        balance = self.initial - removed - f.volume_ml - f.overflow_ml
        state = self.robot.get_robot_state()
        safe = bool(
            not state["suction"]["enabled"]
            and outcome["returned_home"]
            and not state["collision"]["unsafe"]
            and not self.flags["live_contact"]
            and not self.flags["execution"]
            and outcome["reason"] != "safety_stop"
        )
        return dict(
            **outcome,
            success=bool(safe and ratio >= threshold and abs(balance) < 1e-8),
            threshold=threshold,
            safe_finish=safe,
            visual_clear=outcome["reason"] == "visually_clear",
            initial_ml=self.initial,
            removed_ml=removed,
            remaining_ml=float(f.volume_ml),
            overflow_ml=float(f.overflow_ml),
            balance_error_ml=float(balance),
            clearance_ratio=ratio,
            first_view=first,
            last_view=last,
            visible_reduction=reduction("truth_pixels"),
            unet_reduction=reduction("predicted_pixels"),
            sim_seconds=state["timestamp"],
            wall_seconds=time.perf_counter() - self.start,
            suction_count=self.intakes,
            tool_calls=self.step,
            tool_counts=dict(self.counts),
            tcp_path_m=self.robot.path_m,
            min_clearance_m=self.clearance,
            pump_on=state["suction"]["enabled"],
            frames=len(self.views),
            failures=dict(self.errors),
            flags=dict(self.flags),
            protection=bool(self.errors or self.flags["live_contact"]),
            hidden_oracle_target=self.hidden,
        )
