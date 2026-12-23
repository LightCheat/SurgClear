"""Privileged baseline. Simulator data never enter the visual policy or training input."""

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree

from blood_perception.dataset.annotation import get_blood_ground_truth
from blood_perception.localization.camera_geometry import project

from .rule_based_expert import VisualExpert


class OracleExpert(VisualExpert):
    def __init__(self, invoke, config, recorder):
        self.recorder = recorder
        self._visible = {}

        def tagged(name, args, decision):
            if "sample_index" in decision:
                key = decision["target_id"], decision["sample_index"]
                visible = self._visible[key]
                if not visible:
                    recorder.hidden = True
                decision = dict(decision, visually_supported=visible)
            return invoke(name, args, decision)

        super().__init__(tagged, config)

    def assess(self, det):
        # Keep all public perception responses identical to the unprivileged interface.
        self.candidates(det)
        rec = self.recorder
        scene = rec.robot.scene
        film = scene.film
        state = rec.tools.manager.perception_state
        frame = state.frame
        visible = get_blood_ground_truth(rec.camera, frame).mask & det["mask"]
        depth = film.depth
        ids, n = label(depth > 1e-4, np.ones((3, 3)))
        gy, gx = np.gradient(film.bed + depth, film.dx)
        targets = []
        for component in range(1, n + 1):
            i, j = np.nonzero(ids == component)
            volumes = depth[i, j] * film.cell_ml
            amount = float(volumes.sum())
            if amount < 0.0001:
                continue
            points = np.column_stack((film.axis[j], film.axis[i], film.bed[i, j] + depth[i, j]))
            tree = cKDTree(points)
            # Rank measured columns by nearby volume and by available nozzle height.
            cover = np.array([volumes[k].sum() for k in tree.query_ball_point(points, 10.0)])
            top = np.array(
                [rec.robot.guard._clearance(point, np.eye(3)) * -1000 for point in points]
            )
            scores = cover * np.clip(1.0 - np.maximum(0, top - 2) / 12, 0.01, 1.0)
            samples = []
            tid = f"pool_{int(i[np.argmax(volumes)])}_{int(j[np.argmax(volumes)])}"
            for _ in range(1 if self.cfg.strategy == "single" else 10):
                k = int(scores.argmax())
                if scores[k] <= 0:
                    break
                p = (points[k] + scene.origin) / 1000
                normal = np.array([-gx[i[k], j[k]], -gy[i[k], j[k]], 1.0])
                uv, z = project(p, frame.params)
                u, v = np.rint(uv).astype(int)
                seen = (
                    0 <= u < frame.params.width
                    and 0 <= v < frame.params.height
                    and visible[v, u]
                    and abs(frame.depth[v, u] - z) < 0.0025
                )
                self._visible[tid, len(samples)] = bool(seen)
                samples.append(
                    dict(
                        position_world=p.tolist(),
                        surface_normal_world=(normal / np.linalg.norm(normal)).tolist(),
                        nearby_top_m=float(p[2] + top[k] * 0.001),
                        density=float(scores[k] / amount),
                    )
                )
                scores[tree.query_ball_point(points[k], 6.0)] = 0
            # 1e-4 mL units supply an area-equivalent ranking score only inside the oracle.
            targets.append(
                dict(
                    target_id=tid,
                    position_world=samples[0]["position_world"],
                    samples=samples,
                    confidence=1.0,
                    area_pixels=amount * 10000,
                )
            )
        residual = (
            0
            if film.volume_ml <= 0.02 * rec.initial
            else max(self.cfg.clear_pixels + 1, film.volume_ml * 10000)
        )
        return residual, targets

    def run(self):
        result = super().run()
        if result["reason"] == "visually_clear":
            result["reason"] = "oracle_clear"
        return result
