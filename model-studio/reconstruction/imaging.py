"""Local image selection, alignment and relative surface inference."""

from pathlib import Path
import os

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file"
import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort
from fusion import View

cv.setNumThreads(3)
Image.MAX_IMAGE_PIXELS = 48_000_000
WEIGHTS = Path(__file__).parent / "weights/depth.onnx"


def scaled(image, limit):
    h, w = image.shape[:2]
    ratio = min(1.0, limit / max(w, h))
    if ratio == 1:
        return image
    return cv.resize(
        image,
        (max(1, round(w * ratio)), max(1, round(h * ratio))),
        interpolation=cv.INTER_AREA,
    )


def frames(directory, entry, limit):
    path = directory / entry["path"]
    if entry["type"].startswith("image/"):
        with Image.open(path) as raw:
            raw.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            rgba = np.asarray(ImageOps.exif_transpose(raw).convert("RGBA"))
            yield rgba[:, :, :3].copy(), rgba[:, :, 3], None
        return
    video = cv.VideoCapture(str(path), cv.CAP_FFMPEG)
    try:
        n = int(video.get(cv.CAP_PROP_FRAME_COUNT))
        if (
            video.get(cv.CAP_PROP_FRAME_WIDTH) * video.get(cv.CAP_PROP_FRAME_HEIGHT)
            > 36000000
        ):
            return
        if 0 < n < 100000000:
            indices = np.unique(np.linspace(0, n - 1, min(n, limit)).astype(int))
        else:
            indices = range(0, limit * 6, 6)
        for i in indices:
            if i and n > 0:
                video.set(cv.CAP_PROP_POS_FRAMES, int(i))
            elif i:
                for _ in range(5):
                    video.grab()
            ok, bgr = video.read()
            if not ok:
                break
            yield cv.cvtColor(scaled(bgr, 2048), cv.COLOR_BGR2RGB), None, int(i)
    finally:
        video.release()


def quality(image):
    small = cv.cvtColor(scaled(image, 512), cv.COLOR_RGB2GRAY)
    valid = (small > 12) & (small < 248)
    if min(small.shape) < 12 or valid.mean() < 0.02 or small.std() < 1:
        return -1
    return np.log1p(cv.Laplacian(small, cv.CV_32F).var()) * valid.mean() ** 0.5


def reference(directory, files, source, fusion=True, preferred=None):
    # Keep the selected file as the anchor even when other images are sharper.
    best, best_score = None, -1
    # Keep at least one candidate from every readable file, then the sharpest
    # extra video frames. Only compact working copies are retained.
    per_file = []
    extra = []
    count = 0
    order = [source] + [i for i in range(len(files)) if i != source]
    for index in order if fusion else [source]:
        candidates = []
        try:
            for rgb, alpha, frame in frames(
                directory, files[index], 12 if index == source else 3
            ):
                count += 1
                score = quality(rgb)
                if score < 0:
                    continue
                if index == source and (
                    frame == preferred if preferred is not None else score > best_score
                ):
                    best = (rgb, alpha, frame)
                    best_score = score
                if fusion:
                    im = scaled(rgb, 800)
                    valid = None
                    if alpha is not None and np.any(alpha < 128):
                        valid = cv.resize(
                            (alpha >= 128).astype(np.uint8),
                            im.shape[1::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                    candidates.append((score, View(index, frame, im, valid)))
        except (OSError, ValueError, cv.error, Image.DecompressionBombError):
            if index == source:
                raise ValueError("无法解码所选影像，请检查格式或分辨率")
        if best is None and preferred is not None:
            raise ValueError("无法重新读取所选视频帧，请重新预览影像")
        if best is None:
            raise ValueError("所选影像没有可用画面，请切换到清晰、曝光正常的影像")
        candidates.sort(key=lambda item: item[0], reverse=True)
        if index == source:
            candidates = [v for v in candidates if v[1].frame != best[2]]
        if candidates:
            per_file.append(candidates[0][1])
            extra.extend(candidates[1:])
            extra.sort(key=lambda item: item[0], reverse=True)
            del extra[10:]
    return *best, per_file + [v for _, v in extra[: max(0, 20 - len(per_file))]], count


def segment(rgb, alpha, mode):
    h, w = rgb.shape[:2]
    all_pixels = np.ones((h, w), np.uint8)
    if alpha is not None and np.any(alpha < 128):
        return (alpha >= 128).astype(np.uint8), "透明通道"
    if mode == "full":
        return all_pixels, "完整视野"
    # Remove only backgrounds supported by a uniform rim. Never infer tissue classes.
    small = scaled(rgb, 720)
    lab = cv.cvtColor(cv.GaussianBlur(small, (5, 5), 0), cv.COLOR_RGB2LAB).astype(
        np.float32
    )
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    center = np.median(border, axis=0)
    spread = np.linalg.norm(border - center, axis=1)
    if np.median(spread) > 23:
        return all_pixels, "背景复杂，保留完整视野"
    dist = np.linalg.norm(lab - center, axis=2)
    raw = (dist > max(16, np.median(spread) * 2.8)).astype(np.uint8)
    raw = cv.morphologyEx(
        raw, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    )
    contours, _ = cv.findContours(raw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv.contourArea)
        if 0.025 < cv.contourArea(largest) / raw.size < 0.96:
            mask = cv.drawContours(np.zeros_like(raw), [largest], -1, 1, cv.FILLED)
            return cv.resize(mask, (w, h), interpolation=cv.INTER_NEAREST), "前景轮廓"
    return all_pixels, "保留完整视野"


def depth_input(image, region):
    """Extend nearby colours for depth inference only. Never export the extension."""
    if region.all():
        return image
    distance, nearest = cv.distanceTransformWithLabels(
        (region == 0).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    colours = np.zeros((int(nearest.max()) + 1, 3), np.uint8)
    colours[nearest[region > 0]] = image[region > 0]
    fill = colours[nearest]
    smooth = cv.GaussianBlur(fill, (0, 0), 6)
    fill[distance > 4] = smooth[distance > 4]
    return fill


def infer(rgb, matches, mask, owner):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 5
    engine = ort.InferenceSession(
        str(WEIGHTS), options, providers=["CPUExecutionProvider"]
    )
    inp = engine.get_inputs()[0]

    def depth(im):
        h, w = im.shape[:2]
        if isinstance(inp.shape[-1], int):
            size = tuple(inp.shape[:1:-1])
        else:
            scale = min(518 / min(h, w), 868 / max(h, w))
            size = tuple(14 * max(2, round(d * scale / 14)) for d in (w, h))
        arr = (
            cv.resize(im, size, interpolation=cv.INTER_CUBIC).astype(np.float32) / 255.0
        )
        arr = (arr - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], np.float32)
        result = engine.run(None, {inp.name: x})[0].squeeze()
        return cv.resize(result, (w, h), interpolation=cv.INTER_CUBIC)

    ref = scaled(rgb, 800)
    h, w = ref.shape[:2]
    region = cv.resize(mask, (w, h), interpolation=cv.INTER_NEAREST) > 0
    if region.sum() < 50:
        raise ValueError("前景过小，请重新裁剪或使用完整视野")
    base = depth(depth_input(ref, region))
    combined = base.copy()
    weight = np.ones_like(base)
    provenance = cv.resize(owner, (w, h), interpolation=cv.INTER_NEAREST)
    for index, m in enumerate(matches, 1):
        # The composite already includes observed colour in newly visible areas.
        # Add independent depth evidence only on a consistent relative scale.
        good = m.support & region
        if good.sum() < max(100, region.sum() * 0.035) or base[good].std() < 1e-5:
            continue
        donor = m.view
        other = cv.remap(
            depth(depth_input(donor.rgb, donor.valid)), m.xy, None, cv.INTER_LINEAR
        )
        if (
            other[good].std() < 1e-5
            or np.corrcoef(other[good], base[good])[0, 1] < 0.60
        ):
            continue
        gain = base[good].std() / other[good].std()
        other = (other - other[good].mean()) * gain + base[good].mean()
        support = (good | (provenance == index)) & (
            np.abs(other - base) < 0.8 * base[good].std()
        )
        if support.sum() < max(80, good.sum() * 0.35):
            continue
        confidence = (
            cv.GaussianBlur(support.astype(np.float32), (0, 0), 2)
            * support
            * m.score
            * 0.7
        )
        if confidence.sum() < 10:
            continue
        combined += other * confidence
        weight += confidence
        m.record["depth"] = True
    relative = combined / weight
    a, b = np.percentile(relative[region], [2, 98])
    if not np.isfinite([a, b]).all() or b - a < 1e-6:
        raise ValueError("未估计出有效表面，请更换影像")
    return np.clip((relative - a) / (b - a), 0, 1)
