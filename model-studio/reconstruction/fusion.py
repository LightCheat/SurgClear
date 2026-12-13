"""Register observations in anchor coordinates and recover only supported occlusions."""

from dataclasses import dataclass
from hashlib import blake2b

import cv2 as cv
import numpy as np

from exclusions import disk


@dataclass
class View:
    index: int
    frame: int | None
    rgb: np.ndarray
    valid: np.ndarray | None = None


@dataclass
class Match:
    view: View
    xy: np.ndarray
    support: np.ndarray
    score: np.ndarray
    offset: np.ndarray
    record: dict


def features(image, mask):
    grey = cv.createCLAHE(2, (8, 8)).apply(cv.cvtColor(image, cv.COLOR_RGB2GRAY))
    valid = cv.erode(mask, disk(5), borderValue=0, borderType=cv.BORDER_CONSTANT)
    keypoints, desc = cv.SIFT_create(
        nfeatures=4000, contrastThreshold=0.01
    ).detectAndCompute(grey, valid)
    return grey, valid, np.float32([p.pt for p in keypoints]), desc


def initial_transform(anchor, donor):
    # Fit anchor -> source. Reject implausible scales and matches confined to a tiny patch.
    grey, _, a, d = anchor
    _, _, b, e = donor
    if min(len(a), len(b)) < 12:
        return
    pairs = [
        m
        for m, n in cv.BFMatcher().knnMatch(d, e, k=2)
        if m.distance < 0.79 * n.distance
    ]
    if len(pairs) < 12:
        return
    p = a[[m.queryIdx for m in pairs]]
    q = b[[m.trainIdx for m in pairs]]
    matrix, inliers = cv.estimateAffinePartial2D(
        p, q, ransacReprojThreshold=9, maxIters=3000
    )
    if matrix is None or not 0.52 < np.linalg.norm(matrix[0, :2]) < 1.95:
        return
    matched = p[inliers.ravel() > 0]
    if (
        len(np.unique(np.rint(matched), axis=0)) < 10
        or len(matched) < len(pairs) * 0.18
    ):
        return
    if cv.contourArea(cv.convexHull(matched)) < 0.025 * grey.size:
        return
    return matrix.astype(np.float32)


def track_field(anchor, donor, matrix):
    """Local residual displacement from forward/backward checked tissue tracks."""
    grey, valid, *_ = anchor
    other, keep, *_ = donor
    h, w = grey.shape
    pts = cv.goodFeaturesToTrack(grey, 1800, 0.003, 8, mask=valid, blockSize=7)
    if pts is None or len(pts) < 20:
        return
    predicted = cv.transform(pts, matrix)
    params = dict(winSize=(23, 23), maxLevel=2, flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    # LK requires equal pyramid dimensions. Pad to a common canvas without
    # changing either image coordinate system. The visibility test uses the
    # original unpadded mask so reflected pixels are never sampled for output.
    size = np.maximum(grey.shape, other.shape)

    def canvas(im):
        bottom, right = size - im.shape
        return cv.copyMakeBorder(
            im, 0, int(bottom), 0, int(right), cv.BORDER_REFLECT_101
        )

    first, second = canvas(grey), canvas(other)
    tracked, ok, err = cv.calcOpticalFlowPyrLK(
        first, second, pts, predicted.copy(), **params
    )
    back, rev, _ = cv.calcOpticalFlowPyrLK(second, first, tracked, pts.copy(), **params)
    legal = cv.remap(keep, tracked, None, cv.INTER_NEAREST) > 0
    residual = (tracked - predicted)[:, 0]
    good = (
        ((ok & rev & legal).ravel() > 0)
        & (err.ravel() < 24)
        & (np.linalg.norm((pts - back)[:, 0], axis=1) < 1.8)
        & (np.linalg.norm(residual, axis=1) < 32)
    )
    if good.sum() < 18:
        return
    # Smooth sparse tracks on a coarse lattice. High scatter means the tissues
    # moved independently. Never use optical flow measured on an instrument.
    grid = np.zeros(((h + 7) // 8, (w + 7) // 8, 4), np.float32)
    x, y = (pts[good, 0] / 8).astype(int).T
    vectors = residual[good]
    np.add.at(
        grid, (y, x), np.column_stack([vectors, (vectors**2).sum(1), np.ones(len(x))])
    )
    sums = cv.GaussianBlur(grid, (0, 0), 5, borderType=cv.BORDER_CONSTANT)
    density = sums[:, :, 3]
    mean = sums[:, :, :3] / np.maximum(density[:, :, None], 1e-7)
    scatter = np.maximum(mean[:, :, 2] - (mean[:, :, :2] ** 2).sum(2), 0)
    trust = np.clip(density / 0.045, 0, 1) * np.exp(-scatter / 68)
    coords = np.indices((h, w), np.float32)[::-1].transpose(1, 2, 0)
    xy = cv.transform(coords, matrix) + cv.resize(mean[:, :, :2], (w, h))
    return xy, cv.resize(trust, (w, h)), int(good.sum())


def register(ref, anchor, donor, record):
    other = features(donor.rgb, donor.valid)
    matrix = initial_transform(anchor, other)
    if matrix is None:
        record["reason"] = "缺少稳定的共同特征"
        return
    field = track_field(anchor, other, matrix)
    if field is None:
        record["reason"] = "局部位移不一致"
        return
    xy, trust, record["tracks"] = field
    visible = cv.remap(cv.erode(donor.valid, disk(3)), xy, None, cv.INTER_LINEAR) > 0
    warped = cv.remap(donor.rgb, xy, None, cv.INTER_LINEAR)
    delta = ref.astype(np.float32) - warped
    overlap = visible & (anchor[1] > 0) & (trust > 0.08)
    if overlap.sum() < max(1200, 0.04 * anchor[1].sum()):
        record["reason"] = "共同可见区域不足"
        return
    offset = np.clip(np.median(delta[overlap], axis=0), -24, 24)
    residual = np.abs(delta - offset).mean(axis=2)
    support = overlap & (residual < 26)
    if support.sum() < max(900, 0.45 * overlap.sum()):
        record["reason"] = "画面内容变化过大"
        return
    dist = cv.distanceTransform((~support).astype(np.uint8), cv.DIST_L2, 5)

    # Penalize high residuals near the hole, even for a plausible global fit.
    def blur(x):
        return cv.GaussianBlur(x.astype(np.float32), (0, 0), 22)

    local = blur(overlap)
    agreement = (blur(support) + 0.015) / (local + 0.03)
    score = (trust * visible * np.clip(1 - dist / 110, 0, 1) * agreement).astype(
        np.float32
    )
    # Smooth illumination across a seam without copying any occluder.
    bias = blur((delta - offset) * support[:, :, None]) / (
        blur(support)[:, :, None] + 0.015
    )
    offset = offset + np.clip(bias, -18, 18)
    score[warped.min(2) > 234] = 0
    return Match(donor, xy, support, score, offset, record)


def compose(rgb, visible, recoverable, matches):
    """Use one observed source per missing pixel. Never average across occluding edges."""
    h, w = visible.shape
    owner = np.zeros((h, w), np.uint8)
    best = np.full((h, w), 0.095, np.float32)
    for i, m in enumerate(matches, 1):
        score = cv.resize(m.score, (w, h))
        # Nearest-neighbour visibility prevents interpolation leaking through masks.
        valid = cv.remap(m.view.valid, m.xy, None, cv.INTER_NEAREST)
        available = cv.resize(valid, (w, h), interpolation=cv.INTER_NEAREST) > 0
        take = (score > best) & available & recoverable
        best[take] = score[take]
        owner[take] = i
    # Suppress isolated speckles. Do not close gaps where every view is blocked.
    _, ids, stats, _ = cv.connectedComponentsWithStats((owner > 0).astype(np.uint8))
    owner[stats[:, cv.CC_STAT_AREA][ids] < max(12, h * w * 0.00006)] = 0
    result = rgb.copy()
    for i, m in enumerate(matches, 1):
        chosen = owner == i
        if not chosen.any():
            continue
        xy = cv.resize(m.xy, (w, h))
        valid = cv.remap(cv.erode(m.view.valid, disk(2)), xy, None, cv.INTER_NEAREST)
        owner[chosen & (valid == 0)] = 0
        chosen = owner == i
        warped = cv.remap(m.view.rgb, xy, None, cv.INTER_LINEAR)
        # Match illumination where both images observe the SAME pixels next
        # to the seam. Reference pixels and fine texture are left unchanged.
        adjusted = warped.astype(np.float32) + cv.resize(m.offset, (w, h))
        overlap = (visible > 0) & (valid > 0)
        sigma = max(3, w / 112)
        delta = np.clip(rgb - adjusted, -48, 48) * overlap[:, :, None]
        size = (max(1, w // 3), max(1, h // 3))
        signal = cv.resize(
            np.dstack([delta, overlap]), size, interpolation=cv.INTER_AREA
        )
        signal = cv.GaussianBlur(signal, (0, 0), sigma / 3)
        bias = signal[:, :, :3] / (signal[:, :, 3:] + 0.045)
        adjusted[chosen] += cv.resize(bias, (w, h))[chosen]
        result[chosen] = np.clip(np.rint(adjusted[chosen]), 0, 255).astype(np.uint8)
    return result, visible | (owner > 0), owner


def recover(rgb, ref, views, detector, scene_mask, visible, recoverable):
    h, w = ref.shape[:2]
    matches = []
    reports = []
    anchor = features(
        ref, cv.resize(scene_mask, (w, h), interpolation=cv.INTER_NEAREST)
    )

    def fingerprint(im):
        return (im.shape, blake2b(im.tobytes(), digest_size=16).digest())

    seen = {fingerprint(ref)}
    for view in views:
        record = dict(index=view.index, frame=view.frame, pixels=0, depth=False)
        reports.append(record)
        key = fingerprint(view.rgb)
        if key in seen:
            record["reason"] = "重复画面"
            continue
        seen.add(key)
        keep = 1 - detector.detect(view.rgb)
        if view.valid is not None:
            keep &= view.valid
        view.valid = keep
        match = register(ref, anchor, view, record)
        if match is not None:
            matches.append(match)
    composite, mask, owner = compose(rgb, visible, recoverable, matches)
    return composite, mask, owner, matches, reports
