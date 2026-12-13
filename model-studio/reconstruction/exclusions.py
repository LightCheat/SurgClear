"""Remove non-tissue observations before geometry, texture and view matching."""

from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort

WEIGHTS = Path(__file__).parent / "weights/tools.onnx"


def disk(radius):
    side = 2 * max(1, round(radius)) + 1
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (side, side))


class InstrumentFilter:
    def __init__(self):
        self.session = None

    def predict(self, rgb):
        if self.session is None:
            if not WEIGHTS.is_file():
                raise ValueError("缺少器械分割模型，请运行 reconstruction/setup.sh")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 5
            self.session = ort.InferenceSession(
                str(WEIGHTS), options, providers=["CPUExecutionProvider"]
            )
        # MONAI's PIL loader uses width before height. Same normalization as ScaleIntensity.
        sample = cv.resize(rgb, (736, 480), interpolation=cv.INTER_LINEAR)
        sample = cv.normalize(sample, None, 0, 1, cv.NORM_MINMAX, dtype=cv.CV_32F)
        tensor = np.ascontiguousarray(sample.transpose(2, 1, 0)[None])
        logits = self.session.run(None, {"rgb": tensor})[0][0]
        probability = 1 / (1 + np.exp(np.clip(logits[0] - logits[1], -60, 60)))
        return cv.resize(probability.T, (rgb.shape[1], rgb.shape[0]))

    def detect(self, rgb, *, split=False):
        h, w = rgb.shape[:2]
        side = min(h, w)
        excluded = np.zeros((h, w), np.uint8)
        r, g, b = cv.split(rgb.astype(np.float32))
        warm = (r > 1.25 * g) & (r > 1.14 * b) & (r > 40)
        # Do not apply an endoscope-specific detector to isolated graphics on a uniform background.
        if side < 48 or warm.mean() < 0.25:
            return (excluded, excluded.copy()) if split else excluded
        # Drop a peripheral display strip only on a sharp, persistent row transition.
        rows = warm.mean(1)
        for edge in (rows, rows[::-1]):
            for k in np.flatnonzero(np.diff(edge[: h // 6]) > 0.17) + 1:
                if (
                    k >= 0.015 * h
                    and edge[:k].mean() < 0.32
                    and edge[k : k + max(2, h // 40)].mean() > 0.45
                ):
                    target = excluded if edge is rows else excluded[::-1]
                    target[: k + round(0.012 * h)] = 1
                    break
        # Include black margins around the camera field, never isolated dark tissue.
        dark = (rgb.max(2) < 22).astype(np.uint8)
        _, labels = cv.connectedComponents(dark)
        ids = np.unique(
            np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        )
        excluded[np.isin(labels, ids[ids > 0])] = 1

        margins = excluded.copy()
        scores = np.maximum(self.predict(rgb), self.predict(rgb.transpose(1, 0, 2)).T)
        regions, _ = cv.findContours(
            (scores > 0.065).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        tools = np.zeros_like(excluded)
        small = np.zeros_like(excluded)
        for contour in regions:
            x, y, bw, bh = cv.boundingRect(contour)
            if scores[y : y + bh, x : x + bw].max() < 0.5:
                continue
            area = cv.contourArea(contour)
            if area < 0.000025 * h * w:
                continue
            dst = small if area < 0.00055 * h * w else tools
            cv.drawContours(dst, [contour], -1, 1, cv.FILLED)
        tools |= small & cv.dilate(tools, disk(0.052 * side))
        tools = cv.morphologyEx(tools, cv.MORPH_CLOSE, disk(0.022 * side))
        # Capture reflective edges and jaw tips contiguous with the detector's mask.
        adjacent = cv.dilate(tools, disk(side * 0.034))
        neutral = ((r < 1.32 * g + 4) & (r < 1.45 * b + 6)).astype(np.uint8)
        fringe = adjacent & neutral
        _, components = cv.connectedComponents(fringe | tools)
        keep = np.unique(components[tools > 0])
        tools = np.isin(components, keep).astype(np.uint8)
        # A narrow purple filament may run well beyond the metal instrument.
        thread = ((b > g + 19) & (b > r * 0.92) & (b > 72)).astype(np.uint8)
        grouped = cv.morphologyEx(thread, cv.MORPH_CLOSE, disk(side * 0.005))
        for line in cv.findContours(grouped, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            _, (a, b), _ = cv.minAreaRect(line)
            if max(a, b) > side * 0.04 and min(a, b) < max(a, b) * 0.25:
                cv.drawContours(excluded, [line], -1, 1, max(3, round(side * 0.009)))
        excluded |= cv.dilate(tools, disk(side * 0.009))
        return (excluded, margins) if split else excluded


def select_target(base, outline, mode, label):
    if not outline or mode == "full" or label == "透明通道":
        return base, label
    h, w = base.shape
    # Round corners without extending the contour beyond its control points.
    points = np.asarray(outline) * [w - 1, h - 1]
    for _ in range(2):
        nxt = np.roll(points, -1, axis=0)
        points = np.stack(
            [0.8 * points + 0.2 * nxt, 0.2 * points + 0.8 * nxt], axis=1
        ).reshape(-1, 2)
    region = np.zeros_like(base)
    cv.fillPoly(region, [np.rint(points).astype(np.int32)], 1)
    region &= base
    if region.sum() < max(256, base.size * 0.002):
        raise ValueError("视觉方案的主体轮廓太小或与原选区不符，请勾画目标后再生成")
    return region, "视觉主体轮廓"


def tissue_mask(base, exclude, polygons, *, defer_components=False):
    h, w = base.shape
    marked = np.zeros_like(base)
    for poly in polygons:
        pts = np.rint(np.asarray(poly) * [w - 1, h - 1]).astype(np.int32)
        cv.fillPoly(marked, [pts], 1)
    if marked.sum() > 0.6 * marked.size:
        raise ValueError("视觉方案排除区域过大，请更换画面或勾画组织后再试")
    removal = exclude | marked
    mask = base & (1 - removal)
    if not defer_components:
        mask = connected_surface(mask, base)
    return mask, {
        "localPixels": int((base & exclude).sum()),
        "visionPixels": int((base & marked).sum()),
        "removedPixels": int(base.sum()) - int(mask.sum()),
        "inputPixels": int(base.sum()),
    }


def connected_surface(mask, base):
    if not np.array_equal(mask, base):
        # Mesh construction uses one connected surface. Match the visible preview to it.
        count, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=4)
        if count < 2 or stats[1:, cv.CC_STAT_AREA].max() < max(64, base.sum() * 0.08):
            raise ValueError("排除非组织区域后剩余表面过小，请选择遮挡较少的画面")
        mask = (labels == 1 + stats[1:, cv.CC_STAT_AREA].argmax()).astype(np.uint8)
    return mask
