"""MuJoCo overlay and offline RGB-D inspection. Annotations never feed the network."""

import math
import queue
import time
from functools import lru_cache
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from blood_perception.dataset.blood_dataset import write_json
from simulation.environment import film_camera, make_scenario
from surgical_rua_harness import SurgicalRUAHarness


def save_frame(folder, frame):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame.rgb).save(folder / "rgb.png")
    np.save(folder / "depth.npy", frame.depth)
    write_json(
        folder / "camera_params.json",
        dict(
            timestamp=frame.timestamp,
            depth_unit="m",
            depth_type="axial",
            camera=frame.params.to_dict(),
        ),
    )


def mark_targets(scene, targets):
    for target in targets:
        if target["position_world"] is None or scene.ngeom + 2 > scene.maxgeom:
            continue
        pos = np.array(target["position_world"])
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.0019),
            pos,
            np.eye(3).ravel(),
            np.array([0.0, 0.95, 1.0, 1.0], "f"),
        )
        geom.emission = 0.7
        scene.ngeom += 1
        if target["surface_normal_world"] is not None:
            end = pos + np.array(target["surface_normal_world"]) * 0.009
            arrow = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                arrow,
                mj.mjtGeom.mjGEOM_ARROW,
                np.ones(3),
                pos,
                np.eye(3).ravel(),
                np.array([1.0, 0.85, 0.1, 1.0], "f"),
            )
            arrow.emission = 0.6
            mj.mjv_connector(arrow, mj.mjtGeom.mjGEOM_ARROW, 0.00052, pos, end)
            scene.ngeom += 1


def inspect_frame(camera, harness):
    harness.observe_scene()
    detected = harness.detect_blood()
    targets = [harness.localize_blood(r["id"], detected["frame_id"]) for r in detected["regions"]]
    state = harness.manager.perception_state
    mask = detected.pop("mask")
    # Draw into the render scene only after inference. Do not add bodies to physics.
    scene = camera.renderer.scene
    original_count = scene.ngeom
    try:
        mark_targets(scene, targets)
        marked = camera.renderer.render()
    finally:
        scene.ngeom = original_count
    contour, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked, contour, -1, (70, 255, 206), 1, cv2.LINE_AA)
    return state, {**detected, "targets": targets}, marked


_FONTS = Path("/usr/share/fonts/opentype/noto")
_ZH = all((_FONTS / f"NotoSansCJK-{style}.ttc").exists() for style in ("Regular", "Bold"))


@lru_cache(maxsize=12)
def font(size, bold=False):
    style = "Bold" if bold else "Regular"
    if _ZH:
        return ImageFont.truetype(str(_FONTS / f"NotoSansCJK-{style}.ttc"), size, index=2)
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def panel(frame, marked, report):
    h, w = frame.rgb.shape[:2]
    image = Image.new("RGB", (2 * w, h + 144), "#0f1d29")
    image.paste(Image.fromarray(frame.rgb), (0, 60))
    image.paste(Image.fromarray(marked), (w, 60))
    draw = ImageDraw.Draw(image)
    white, muted, green, cyan, gold = "#f3f9ff", "#a7bdcf", "#55f7c9", "#43dcff", "#ffdb55"

    def label(x, y, string, color=white, size=17, bold=False):
        draw.text((x, y), string, fill=color, font=font(size, bold), anchor="lm")

    label(22, 29, "Surgical-RUA", white, 22, True)
    label(205, 29, "腹腔相机  /  RGB" if _ZH else "Camera  /  RGB", muted)
    label(w - 100, 29, f"{frame.timestamp:05.2f} s", cyan)
    label(w + 22, 29, "血液感知" if _ZH else "Blood", white, 20, True)
    label(w + 120, 29, "U-Net", muted)
    for x, color, title in [
        (w + 247, green, "血液边界" if _ZH else "Contour"),
        (w + 382, cyan, "目标点" if _ZH else "Target"),
        (w + 500, gold, "表面法向" if _ZH else "Normal"),
    ]:
        draw.ellipse((x, 25, x + 9, 34), fill=color)
        label(x + 17, 29, title, color, 16)
    draw.line((w, 0, w, h + 60), fill="#253a49", width=2)
    y = h + 82
    for x, name, value in [
        (24, "血液区域" if _ZH else "Regions", str(report["region_count"])),
        (164, "画面覆盖率" if _ZH else "Coverage", f"{report['coverage_ratio'] * 100:.2f}%"),
    ]:
        label(x, y, name, muted, 15)
        label(x, y + 32, value, green, 23, True)
    target = next((t for t in report["targets"] if t["position_world"]), None)
    if target:
        x, v = target["target_uv"]
        x += w
        v += 60
        draw.ellipse((x - 7, v - 7, x + 7, v + 7), outline="#102130", width=3)
        draw.ellipse((x - 7, v - 7, x + 7, v + 7), outline=cyan, width=2)
        tx = x + 24 if x < 2 * w - 155 else x - 134
        ty = v - 41 if v > 115 else v + 41
        draw.line((x, v, tx + 55, ty), fill=cyan, width=1)
        draw.rounded_rectangle(
            (tx, ty - 15, tx + 110, ty + 15), radius=5, fill="#0f1d29", outline=cyan
        )
        label(tx + 11, ty - 1, target["target_id"], cyan, 16, True)
        label(350, y, "主目标  /  模型分数" if _ZH else "Target / score", muted, 15)
        label(350, y + 32, f"{target['target_id']}   {target['confidence']:.3f}", white, 19, True)
        label(650, y, "世界坐标  XYZ  (mm)" if _ZH else "World XYZ  (mm)", muted, 15)
        label(
            650,
            y + 32,
            "    ".join(f"{a * 1000:.1f}" for a in target["position_world"]),
            white,
            19,
            True,
        )
        label(985, y, "可见表面法向" if _ZH else "Surface normal", muted, 15)
        normal = target["surface_normal_world"]
        label(
            985, y + 32, "    ".join(f"{a:.2f}" for a in normal) if normal else "—", gold, 19, True
        )
    else:
        label(350, y + 14, "当前没有可定位区域" if _ZH else "No localizable region", muted)
    return np.asarray(image)


def offline(args, segmenter):
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    scene = make_scenario(args.tissue, args.seed, kind=args.kind, seconds=args.seconds)
    with film_camera(scene) as camera:
        tools = SurgicalRUAHarness(camera.capture, segmenter)
        writer = None
        count = 1
        if args.video:
            from imageio_ffmpeg import write_frames

            count = math.ceil(args.seconds * args.fps)
            writer = write_frames(
                str(folder / "demo.mp4"),
                (1280, 624),
                fps=args.fps,
                codec="libx264",
                quality=8,
                macro_block_size=1,
            )
            writer.send(None)
        try:
            for i in range(1, count + 1):
                scene.step(args.seconds * i / count - scene.elapsed)
                state, report, marked = inspect_frame(camera, tools)
                preview = panel(state.frame, marked, report)
                if writer:
                    writer.send(np.ascontiguousarray(preview))
        finally:
            if writer:
                writer.close()
        save_frame(folder, state.frame)
        np.save(folder / "probability.npy", state.segmentation.probability)
        Image.fromarray(state.segmentation.mask.astype("uint8") * 255).save(folder / "mask.png")
        np.save(folder / "labels.npy", state.segmentation.labels)
        clouds = {
            t["target_id"]: tools.manager.point_cloud(t["target_id"]) for t in report["targets"]
        }
        np.savez_compressed(folder / "clouds_world_m.npz", **clouds)
        report.update(
            seed=args.seed, camera_id=state.frame.params.camera_id, time_s=state.frame.timestamp
        )
        write_json(folder / "targets.json", report)
        Image.fromarray(preview).save(folder / "preview.png")
        print(
            f"{report['region_count']} 个区域，覆盖率 {report['coverage_ratio']:.2%}，结果位于 {folder}"
        )


def viewer(args, segmenter):
    import glfw
    import mujoco.viewer

    scene = make_scenario(args.tissue, args.seed, kind=args.kind, seconds=args.seconds)
    keys = queue.SimpleQueue()
    print(
        "蓝绿色球表示三维位置，黄色箭头表示可见表面法向。空格暂停，R 重播，N 换场景，Esc 自由视角。"
    )
    with (
        film_camera(scene) as camera,
        mujoco.viewer.launch_passive(
            scene.model, scene.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
        ) as window,
    ):
        tools = SurgicalRUAHarness(camera.capture, segmenter)
        with window.lock():
            window.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            window.cam.fixedcamid = camera.index
        paused = False
        while window.is_running():
            now = time.monotonic()
            while not keys.empty():
                key = keys.get()
                if key == glfw.KEY_SPACE:
                    paused = not paused
                if key in (glfw.KEY_R, glfw.KEY_N):
                    with window.lock():
                        scene.reset(scene.seed + (key == glfw.KEY_N))
                    paused = False
            if not paused and scene.elapsed < args.seconds:
                with window.lock():
                    scene.step(min(0.05, args.seconds - scene.elapsed))
                    tools.observe_scene()
                    targets = tools.manager.get_blood_targets()
                    window.user_scn.ngeom = 0
                    mark_targets(window.user_scn, targets)
                window.update_mesh(scene.mesh_id)
                window.update_texture(scene.texture_id)
            window.sync()
            time.sleep(max(0.0, 0.05 - (time.monotonic() - now)))
