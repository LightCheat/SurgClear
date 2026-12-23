"""Generate RGB-D and visible blood labels by independent, seed-disjoint episodes."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from simulation.environment import film_camera, make_scenario, tissue_path

from ..camera_interface import Observation
from ..localization.camera_geometry import CameraParams
from .annotation import capture_frame


def write_json(path, values):
    Path(path).write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_annotation(folder, key, frame, truth):
    if frame.timestamp != truth.timestamp or truth.mask.shape != frame.depth.shape:
        raise ValueError("RGB-D 与标注不对应")
    Image.fromarray(frame.rgb).save(folder / "rgb" / f"{key}.png", compress_level=2)
    np.save(folder / "depth" / f"{key}.npy", frame.depth)
    Image.fromarray(truth.mask.astype(np.uint8) * 255).save(folder / "masks" / f"{key}.png")
    return {
        "timestamp": frame.timestamp,
        "camera": frame.params.to_dict(),
        "blood_pixels": int(truth.mask.sum()),
    }


def load_frame(folder, key):
    """RGB-D only. No access to labels or scenario configuration."""
    folder = Path(folder)
    info = json.loads((folder / "camera/camera_params.json").read_text())[key]
    with Image.open(folder / "rgb" / f"{key}.png") as image:
        rgb = np.asarray(image.convert("RGB"))
    return Observation(
        rgb,
        np.load(folder / "depth" / f"{key}.npy", allow_pickle=False),
        CameraParams.from_dict(info["camera"]),
        info["timestamp"],
    )


def examples(root, split):
    root = Path(root)
    scenes = (root / f"{split}.txt").read_text().splitlines()
    entries = []
    for name in scenes:
        folder = root / name
        keys = json.loads((folder / "camera/camera_params.json").read_text())
        if not keys or not (folder / "metadata.json").is_file():
            raise ValueError(f"场景采集未完成 {folder}")
        entries.extend((folder, key) for key in sorted(keys))
    return entries


def partitions(count, seed):
    if count < 3 or seed < 0:
        raise ValueError("需要至少 3 个场景和非负种子")
    n = max(1, round(0.15 * count))
    order = np.random.default_rng(seed).permutation(count)
    return {"train": order[2 * n :], "val": order[n : 2 * n], "test": order[:n]}


class Appearance:
    """Draw each episode relative to immutable defaults, never to the previous scene."""

    def __init__(self, scene):
        m = scene.model
        self.cam = m.camera("abdomen").id
        self.pos = m.cam_pos[self.cam].copy()
        self.lights = m.light_diffuse.copy()
        self.dirs = m.light_dir.copy()
        self.tint = np.ones(3)
        self.textures = {}
        for i in range(m.ntex):
            if m.texture(i).name.startswith("tissue_") and m.tex_nchannel[i] == 3:
                start = m.tex_adr[i]
                length = int(m.tex_height[i] * m.tex_width[i] * 3)
                buf = m.tex_data[start : start + length].reshape(-1, 3)
                self.textures[i] = buf, buf.copy()

    def apply(self, scene, camera, seed):
        import mujoco as mj

        m = scene.model
        rng = np.random.default_rng(seed)
        idx = self.cam
        angles = rng.uniform([-10, -10, -25], [10, 10, 25])
        rot = Rotation.from_euler("xyz", angles, degrees=True)
        # Orbit around the abdomen instead of rotating away from the tissue.
        distance = self.pos[2] - 0.17
        m.cam_pos[idx] = self.pos + rot.apply([0, 0, distance]) - [0, 0, distance]
        m.cam_quat[idx] = np.roll(rot.as_quat(), 1)
        m.cam_fovy[idx] = rng.uniform(32, 40)
        brightness = rng.uniform(0.72, 1.20)
        m.light_diffuse[:] = self.lights * brightness
        m.light_dir[:] = self.dirs + rng.uniform(-0.14, 0.14, self.dirs.shape)
        m.light_dir[:] /= np.linalg.norm(m.light_dir, axis=1, keepdims=True)
        self.tint[:] = rng.uniform([0.73, 0.72, 0.68], [1.18, 1.38, 1.26])
        context = camera.renderer
        if context._gl_context:
            context._gl_context.make_current()
        # Vary the albedo of each tissue atlas without changing any source files.
        gains = {}
        for i, (buf, base) in self.textures.items():
            gain = rng.uniform([0.82, 0.79, 0.78], [1.13, 1.16, 1.18])
            lut = np.clip(np.arange(256)[:, None] * gain, 0, 255).astype(np.uint8)
            cv2.LUT(base.reshape(1, -1, 3), lut[None], dst=buf.reshape(1, -1, 3))
            mj.mjr_uploadTexture(m, context._mjr_context, i)
            gains[str(i)] = gain.tolist()
        sources = scene.config["blood"]["sources"]
        occlude = bool(sources and rng.random() < 0.35)
        if occlude:
            xyz = np.array(sources[0]["position"]) * 1000 - scene.origin
            scene.command(*xyz[:2], z=xyz[2] + 8, pump=False)
        return dict(
            angles_deg=angles.tolist(),
            brightness=brightness,
            light_dirs=m.light_dir.tolist(),
            blood_gain=self.tint.tolist(),
            texture_gain=gains,
            tool_over_source=occlude,
        )


def collect(root, tissues=None, *, count=60, frames=5, seed=41, width=640, height=480):
    from collections import defaultdict

    root = Path(root)
    splits = partitions(count, seed)
    if frames < 1:
        raise ValueError("每个场景至少采集一帧")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} 非空，请指定新的数据集目录")
    root.mkdir(parents=True, exist_ok=True)
    jobs = defaultdict(list)
    paths = [tissue_path(p) for p in (tissues or [None])]
    for split, indices in splits.items():
        names = []
        for j, i in enumerate(indices):
            name = f"scene_{int(i) + 1:05d}"
            names.append(name)
            jobs[paths[j % len(paths)]].append((name, split, seed + int(i), j))
        (root / f"{split}.txt").write_text("\n".join(names) + "\n")
    for path, episodes in jobs.items():
        scene = make_scenario(path, seed)
        from scenario_generator.generator import Options

        appearance = Appearance(scene)
        with film_camera(scene, width, height, tint=appearance.tint) as camera:
            for name, split, episode_seed, j in episodes:
                kind = "clean" if j % 10 == 3 else "blood"
                difficulty = ("easy", "medium", "hard")[j % 3]
                options = Options(
                    kind=kind,
                    difficulty=difficulty,
                    seconds=5,
                    split={"train": "training", "val": "validation", "test": "testing"}[split],
                )
                config = scene.reset(episode_seed, options=options)
                appearance_info = appearance.apply(scene, camera, episode_seed)
                folder = root / name
                for sub in ("rgb", "depth", "masks", "camera"):
                    (folder / sub).mkdir(parents=True)
                params, counts = {}, []
                for k, t in enumerate(np.linspace(0.65, 5.0, frames) if frames > 1 else [5.0]):
                    scene.step(float(t - scene.elapsed))
                    frame, truth = capture_frame(camera)
                    key = f"{k + 1:06d}"
                    entry = save_annotation(folder, key, frame, truth)
                    counts.append(entry.pop("blood_pixels"))
                    params[key] = entry
                write_json(folder / "camera/camera_params.json", params)
                write_json(
                    folder / "metadata.json",
                    dict(
                        split=split,
                        config=config,
                        appearance=appearance_info,
                        blood_pixels=counts,
                        depth_unit="m",
                        depth_type="axial",
                    ),
                )
                print(name, split, kind, counts, flush=True)
