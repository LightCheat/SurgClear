"""Bounded visual edits in the source UV plane. No metric or anatomical inference."""

import cv2 as cv
import numpy as np
from scipy import ndimage

SHAPES = {"rounded", "sheet", "surface"}
BRUSHES = {"inflate", "press", "polish"}


def sculpt(front, uv, mask, border, operations, x, y, *, open_view=False):
    shape = "sheet" if open_view else "surface" if mask.all() else "rounded"
    scale = 1.0
    smooth = 0
    for op in operations:
        tool = op["tool"]
        if tool in SHAPES:
            shape = tool
        elif tool in ("fuller", "thinner"):
            scale *= 1.22 if tool == "fuller" else 0.82
        elif tool == "smooth":
            smooth += 1
    fallback = shape == "rounded" and (open_view or bool(mask.all()))
    if fallback:
        shape = "sheet" if open_view else "surface"
    scale = float(np.clip(scale, 0.6, 1.6))
    # Smooth the distance field on the sample lattice, keeping narrow branches narrow.
    cols, rows = int(x.max()) + 1, int(y.max()) + 1
    grid = np.zeros((rows, cols), np.float32)
    grid[y, x] = 1
    grid[y[border], x[border]] = 0
    distance = ndimage.distance_transform_edt(grid)
    radius = max(1.0, distance.max())
    d = cv.GaussianBlur(distance, (0, 0), max(1.0, radius * 0.09))[y, x]
    d = np.minimum(d, 1.20 * distance[y, x])
    dome = np.sqrt(np.clip(1 - (1 - d / radius) ** 2, 0, 1))

    # Use the same brush centre regardless of the grid resolution or cropped bounding box.
    def blur(values, sigma):
        canvas = np.zeros_like(grid)
        canvas[y, x] = values
        weights = np.zeros_like(grid)
        weights[y, x] = 1
        return (
            cv.GaussianBlur(canvas, (0, 0), sigma)[y, x]
            / cv.GaussianBlur(weights, (0, 0), sigma)[y, x]
        )

    depth = -front[:, 1]
    if smooth:
        depth = blur(depth, min(6.0, 1.25 * smooth))
    for op in operations:
        if op["tool"] not in BRUSHES:
            continue
        u, v, r = op["x"], op["y"], op["radius"]
        if not (0 <= u <= 1 and 0 <= v <= 1 and 0.03 <= r <= 0.45):
            raise ValueError("局部笔刷参数超出范围")
        dist = ((uv[:, 0] - u) ** 2 + (1 - uv[:, 1] - v) ** 2) / r**2
        influence = np.maximum(1.0 - dist, 0.0) ** 2
        if not influence.any():
            raise ValueError("笔刷未覆盖有效网格，请调整选区或重新规划")
        if op["tool"] == "polish":
            depth += influence * (
                blur(depth, max(2.0, min(cols, rows) * r * 0.25)) - depth
            )
        else:
            depth += influence * r * (0.35 if op["tool"] == "inflate" else -0.35)
    depth = np.clip(depth, 0.015, 0.95)
    back = front.copy()
    if shape == "rounded":
        # A soft closure, tapering to the outline. Image-based relief remains on the front.
        half = min(0.58, 1.48 * radius / max(cols, rows)) * scale
        front[:, 1] = -(depth * (0.22 + 0.52 * dome) + half * 0.68 * dome)
        back[:, 1] = -depth * 0.22 + 0.012 + half * 0.96 * dome
    elif shape == "sheet":
        front[:, 1] = -depth
        back[:, 1] = front[:, 1] + (0.022 + 0.042 * dome) * scale
    else:
        front[:, 1] = -depth * scale
        back[:, 1] = 0.045 * scale
    return back, {
        "shape": shape,
        "scale": scale,
        "fallback": fallback,
        "operations": operations,
    }


def closure_texture(texture, mask):
    """Fade a narrow rim to a synthetic colour, without mirroring the full front."""
    height, width = mask.shape
    distance = cv.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv.DIST_L2, 5)[
        1:-1, 1:-1
    ]
    # Low-frequency colour only on the unobserved surface.
    weights = mask.astype(np.float32)
    small_size = (max(1, width // 32), max(1, height // 32))

    def low_pass(values):
        small = cv.resize(values, small_size, interpolation=cv.INTER_AREA)
        return cv.resize(
            cv.GaussianBlur(small, (0, 0), 1.1),
            (width, height),
            interpolation=cv.INTER_LINEAR,
        )

    colour = (
        low_pass(texture * weights[:, :, None])
        / np.maximum(0.0001, low_pass(weights))[:, :, None]
    )
    fill = np.median(texture[mask > 0], axis=0).astype(np.float32) * 0.90

    def fade(span):
        x = np.clip(distance / span, 0, 1)
        return (x * x * (3 - 2 * x))[:, :, None]

    inwards = fade(max(4, distance.max() * 0.6))
    rim = fade(max(4, distance.max() * 0.16))
    base = colour * (1 - inwards) + fill * inwards
    return np.clip(texture * (1 - rim) + base * rim, 0, 255).astype(np.uint8)
