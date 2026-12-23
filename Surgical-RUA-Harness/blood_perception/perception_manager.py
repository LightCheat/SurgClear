"""The deployable perception path consumes RGB-D snapshots only."""

from copy import deepcopy
from dataclasses import dataclass, field

from .blood_tracker import BloodTracker
from .camera_interface import Observation
from .localization.point_cloud import localize


@dataclass
class PerceptionState:
    frame: Observation
    frame_id: int
    segmentation: object = None
    regions: list = field(default_factory=list)
    localized: dict = field(default_factory=dict)


class PerceptionManager:
    def __init__(self, segmenter, *, normal_radius_m=0.004, max_jump_m=0.0025):
        self.segmenter = segmenter
        self.tracker = BloodTracker()
        self.perception_state = None
        self._serial = 0
        self.radius = normal_radius_m
        self.jump = max_jump_m

    def invalidate(self, *, reset_tracker=False):
        self.perception_state = None
        if reset_tracker:
            self.tracker.previous = None

    def observe(self, frame):
        self._serial += 1
        i = self._serial
        self.perception_state = PerceptionState(frame, i)
        return dict(
            frame_id=i,
            timestamp=frame.timestamp,
            camera_id=frame.params.camera_id,
            rgb=frame.rgb.copy(),
        )

    def _state(self, frame_id):
        state = self.perception_state
        if state is None:
            raise RuntimeError("请先调用 observe_scene()")
        if frame_id is not None and state.frame_id != frame_id:
            raise ValueError("帧已过期，请重新检测")
        return state

    def detect(self, frame_id=None):
        s = self._state(frame_id)
        if s.segmentation is None:
            result = self.segmenter.predict(s.frame.rgb)
            s.regions = self.tracker.update_targets(result, s.frame)
            s.segmentation = result
        mask = s.segmentation.mask
        return dict(
            frame_id=s.frame_id,
            timestamp=s.frame.timestamp,
            mask=mask,
            coverage_ratio=float(mask.mean()),
            detected=bool(s.regions),
            region_count=len(s.regions),
            regions=deepcopy(s.regions),
        )

    def localize(self, target_id, frame_id=None, sample_count=0):
        if type(sample_count) is not int or not 0 <= sample_count <= 16:
            raise ValueError("sample_count 必须为 0 到 16 的整数")
        s = self._state(frame_id)
        if s.segmentation is None:
            raise RuntimeError("请先调用 detect_blood()")
        if target_id not in s.localized:
            for i, region in enumerate(s.regions, 1):
                if region["id"] == target_id:
                    result, cloud = localize(
                        s.frame, s.segmentation.labels == i, radius=self.radius, max_jump=self.jump
                    )
                    result.update(
                        frame_id=s.frame_id,
                        timestamp=s.frame.timestamp,
                        target_id=target_id,
                        confidence=region["confidence"],
                        area_pixels=region["area_pixels"],
                    )
                    s.localized[target_id] = result, cloud
                    break
            else:
                raise ValueError(f"当前帧没有区域 {target_id}")
        result, cloud = s.localized[target_id]
        response = deepcopy(result)
        if sample_count:
            from .localization.samples import surface_samples

            response["samples"] = surface_samples(
                s.frame, cloud, response["position_world"], sample_count
            )
        return response

    def point_cloud(self, target_id, frame_id=None):
        self.localize(target_id, frame_id)
        return self.perception_state.localized[target_id][1].copy()

    def get_blood_targets(self, *, min_confidence=0.0, require_normal=False):
        targets = []
        for region in self.detect()["regions"]:
            if region["confidence"] >= min_confidence:
                t = self.localize(region["id"])
                if not require_normal or t["status"] == "ok":
                    targets.append(t)
        return targets
