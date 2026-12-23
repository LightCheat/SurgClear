"""Offline checks. Ground truth is opened here, never in the agent tools."""

from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from PIL import Image

from blood_perception.camera_interface import CameraInterface
from blood_perception.dataset.blood_dataset import examples, load_frame, write_json
from blood_perception.localization.camera_geometry import backproject, project
from blood_perception.localization.point_cloud import estimate_normal, localize
from blood_perception.segmentation.postprocess import connected_regions
from simulation.environment import load_table
from surgical_rua_harness import SurgicalRUAHarness


class ReplayCamera:
    """Load outside the timing window and expose only the current RGB-D snapshot."""

    def capture(self):
        return self.current


def distribution(values):
    if not values:
        return dict(count=0, median=None, p95=None)
    return dict(
        count=len(values), median=float(np.median(values)), p95=float(np.percentile(values, 95))
    )


def geometry_checks(tissue=None):
    """Measure known planar normals and compare camera rays to independent tissue hits."""
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body mocap="true" pos="0 0 .45"><camera name="scope" fovy="45"/></body>
        <geom type="box" pos="0 0 -.01" size="1 1 .01"/>
      </worldbody>
    </mujoco>""")
    data = mj.MjData(model)
    angles, planes = [], []
    with CameraInterface(model, data, "scope") as camera:
        for angle in (0, -0.12, 0.18, -0.24):
            data.mocap_pos[0, 0] = 0.15 * angle
            data.mocap_quat[0] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
            mj.mj_step(model, data)
            f = camera.capture()
            for v, u in ((128, 135), (236, 304), (326, 503)):
                region = np.zeros(f.depth.shape, bool)
                region[v - 20 : v + 21, u - 20 : u + 21] = True
                measurement, _ = localize(f, region)
                cosine = measurement["surface_normal_world"][2]
                angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
                planes.append(abs(measurement["position_world"][2]) * 1000)
    model, data = load_table(tissue)
    errors, tissue_angles = [], []
    with CameraInterface(model, data) as camera:
        for shift in [0.0, 0.008]:
            model.cam_pos[camera.index, 0] += shift
            f = camera.capture()
            p = f.params
            for x in np.linspace(-0.04, 0.04, 9):
                for y in np.linspace(-0.03, 0.03, 7):
                    start = np.array([x, y, 1.1])
                    hit = np.empty(1, np.int32)
                    ray = np.array([0.0, 0.0, -1.0])
                    dist = mj.mj_ray(model, data, start, ray, None, True, -1, hit)
                    if dist < 0 or model.geom_bodyid[hit[0]] != model.body("tissuelab").id:
                        continue
                    point = start + ray * dist
                    pix, _ = project(point, p)
                    u, v = np.rint(pix).astype(int)
                    if 0 <= u < p.width and 0 <= v < p.height:
                        pred = backproject([u, v], f.depth[v, u], p)
                        errors.append(np.linalg.norm(pred - point) * 1000)
                        # Independent mesh face at this *pixel* versus a local
                        # 16-neighbour PCA fit from the rendered surface, without a mask.
                        direction = pred - p.position_world
                        direction /= np.linalg.norm(direction)
                        face = np.zeros(3)
                        distance = mj.mj_ray(
                            model, data, p.position_world, direction, None, True, -1, hit, face
                        )
                        if distance < 0 or np.linalg.norm(face) < 1e-8:
                            continue
                        if model.geom_bodyid[hit[0]] != model.body("tissuelab").id:
                            continue
                        face /= np.linalg.norm(face)
                        if face @ direction > 0:
                            face = -face
                        vv, uu = np.mgrid[
                            max(0, v - 11) : min(v + 12, p.height),
                            max(0, u - 11) : min(u + 12, p.width),
                        ]
                        valid = p.valid_depth(f.depth[vv, uu])
                        xy = np.column_stack([uu[valid], vv[valid]])
                        pts = backproject(xy, f.depth[vv, uu][valid], p)
                        est = estimate_normal(pts, pred, p.position_world)
                        if est is not None:
                            tissue_angles.append(np.degrees(np.arccos(np.clip(face @ est, -1, 1))))
    return dict(
        tissue_error_mm=distribution(errors),
        tissue_normal_deg=distribution(tissue_angles),
        plane_normal_deg=distribution(angles),
        plane_distance_mm=distribution(planes),
        nominal_pixel_pitch_mm=float(1000 * np.median(f.depth) / p.fx),
    )


def evaluate(root, segmenter, output, *, split="test", tissue=None):
    entries = examples(root, split)
    if not entries:
        raise ValueError(f"{split} 没有数据")
    segmenter.predict(load_frame(*entries[0]).rgb)  # exclude model startup
    tp = fp = fn = hit = total = complete = 0
    valid, all_depth = 0, 0
    negative = negative_fp = success = positives = 0
    detected_frames = 0
    segment_ms, pipeline_ms, offsets, rows = [], [], [], []
    previous = None
    replay = ReplayCamera()
    for folder, key in entries:
        replay.current = frame = load_frame(folder, key)
        if previous != folder:
            harness = SurgicalRUAHarness(replay.capture, segmenter)
            previous = folder
        start = perf_counter()
        obs = harness.observe_scene()
        detected = harness.detect_blood(obs["frame_id"])
        middle = perf_counter()
        targets = [harness.localize_blood(r["id"], obs["frame_id"]) for r in detected["regions"]]
        end = perf_counter()
        segment_ms.append((middle - start) * 1000)
        pipeline_ms.append((end - start) * 1000)
        # Only after inference, load independent masks for scoring.
        with Image.open(folder / "masks" / f"{key}.png") as label:
            gt = np.asarray(label) > 0
        pred = detected["mask"]
        intersect, union = int((gt & pred).sum()), int((gt | pred).sum())
        iou = intersect / union if union else 1.0
        tp += intersect
        fp += int((pred & ~gt).sum())
        fn += int((~pred & gt).sum())
        if gt.any():
            positives += 1
            success += int(iou >= 0.5)
        else:
            negative += 1
            negative_fp += int(pred.any())
        valid += int((pred & frame.params.valid_depth(frame.depth)).sum())
        all_depth += int(pred.sum())
        truth = connected_regions(gt.astype("f"), min_pixels=1)
        labels = harness.manager.perception_state.segmentation.labels
        hits = 0
        for i, target in enumerate(targets, 1):
            if target["position_world"] is None:
                continue
            uv, _ = project(target["position_world"], frame.params)
            u, v = np.rint(uv).astype(int)
            if labels[v, u] != i:
                raise AssertionError("三维目标投影超出预测区域")
            total += 1
            hits += int(gt[v, u])
            complete += int(target["status"] == "ok")
            # Compare region representatives only for unambiguous matches.
            a = labels == i
            overlap = np.bincount(truth.labels[a], minlength=2)
            j = 1 + int(np.argmax(overlap[1:]))
            if overlap[j] and overlap[j] / (a | (truth.labels == j)).sum() > 0.5:
                ref, _ = localize(frame, truth.labels == j)
                if ref["position_world"] is not None:
                    offsets.append(
                        1000
                        * np.linalg.norm(
                            np.subtract(target["position_world"], ref["position_world"])
                        )
                    )
        hit += hits
        detected_frames += int(hits > 0)
        rows.append(
            dict(
                scene=folder.name,
                frame=key,
                gt_pixels=int(gt.sum()),
                pred_pixels=int(pred.sum()),
                iou=iou,
                regions=len(targets),
                gt_hits=hits,
            )
        )
    report = dict(
        split=split,
        frames=len(entries),
        positive_frames=positives,
        negative_frames=negative,
        false_positive_frames=negative_fp,
        dice=2 * tp / max(1, 2 * tp + fp + fn),
        iou=tp / max(1, tp + fp + fn),
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        detection_success_iou50=success / max(1, positives),
        success_frames=success,
        frames_with_target_on_gt=detected_frames,
        valid_depth_ratio=valid / max(1, all_depth),
        predicted_regions=sum(x["regions"] for x in rows),
        localized=total,
        with_normal=complete,
        targets_projected_inside_prediction=total,
        targets_projected_inside_gt=hit,
        matched_target_delta_mm=distribution(offsets),
        segmentation_ms=distribution(segment_ms),
        pipeline_ms=distribution(pipeline_ms),
        geometry=geometry_checks(tissue),
        device=str(segmenter.device),
        min_pixels=segmenter.min_pixels,
        threshold=segmenter.threshold,
    )
    path = Path(output)
    path.mkdir(exist_ok=True, parents=True)
    write_json(path / f"{split}_frames.json", rows)
    write_json(path / f"{split}_metrics.json", report)
    return report
