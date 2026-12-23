"""One fixed integration check of the public atomic tools. No target search or retries."""

import json

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from demo import _ZH, font
from simulation.control import PiperController
from simulation.environment import film_camera
from surgical_rua_harness import SurgicalRUAHarness

WHITE, MUTE, CYAN, MINT, AMBER = "#f0f8fc", "#a6bbc9", "#50dafe", "#52efd0", "#ffbb62"
BG = "#0d1b29"


def label(canvas, x, y, text, size=18, fill=WHITE, bold=False):
    ImageDraw.Draw(canvas).text((x, y), text, font=font(size, bold), fill=fill, anchor="lm")


def preview(before, after, report):
    image = Image.new("RGB", (1280, 624), BG)
    for i, (observation, heading) in enumerate(
        [(before, "吸引前" if _ZH else "Before"), (after, "撤离复查" if _ZH else "After")]
    ):
        x = i * 640
        frame, mask, stamp = observation
        rgb = frame.copy()
        contours, _ = cv2.findContours(
            mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, contours, -1, (75, 255, 207), 1, cv2.LINE_AA)
        image.paste(Image.fromarray(rgb), (x, 60))
        label(image, x + 20, 29, heading, 21, WHITE, True)
        label(image, x + 210, 29, f"U-Net   {int(mask.sum()):,} px", 18, MINT)
        label(image, x + 510, 29, f"{stamp:.2f} s", 18, MUTE)
    label(image, 22, 580, "Surgical-RUA   /   PiPER", 21, WHITE, True)
    label(image, 391, 580, "实际吸走" if _ZH else "Removed", 17, MUTE)
    label(image, 500, 580, f"{report['removed_ml']:.4f} mL", 24, MINT, True)
    label(image, 765, 580, "最小保护间隙" if _ZH else "Min clearance", 17, MUTE)
    label(image, 928, 580, f"{1000 * report['min_clearance_m']:.2f} mm", 24, CYAN, True)
    return image


class Video:
    """Two views of the same simulation state. Never update the agent frame cache."""

    def __init__(self, controller, camera, path):
        from imageio_ffmpeg import write_frames
        from piper import viewpoint

        self.controller, self.camera = controller, camera
        self.index = 0
        self.fps = 12
        self.view = mj.MjvCamera()
        mj.mjv_defaultCamera(self.view)
        viewpoint(self.view, 2, 640 / 480)
        self.writer = write_frames(
            str(path), (1280, 624), fps=self.fps, codec="libx264", quality=8, macro_block_size=1
        )
        self.writer.send(None)
        self.stage = ""

    def frame(self):
        c = self.controller
        if c.d.time + 1e-9 < self.index / self.fps:
            return
        self.index += 1
        rgb = self.camera.capture().rgb
        renderer = self.camera.renderer
        renderer.update_scene(c.d, camera=self.view)
        wide = renderer.render()
        image = Image.new("RGB", (1280, 624), BG)
        image.paste(Image.fromarray(wide), (0, 60))
        image.paste(Image.fromarray(rgb), (640, 60))
        label(image, 20, 30, "Surgical-RUA", 22, WHITE, True)
        label(image, 215, 30, "PiPER   /   MuJoCo", 18, MUTE)
        label(image, 660, 30, "腹腔相机" if _ZH else "Abdominal view", 20, WHITE, True)
        label(image, 1160, 30, f"{c.d.time:05.2f} s", 18, CYAN)
        state = c.get_suction_state()
        tip = np.array(c.get_tcp_pose()["position_m"]) * 1000
        for x, key, value, color in [
            (20, "动作" if _ZH else "Action", self.stage, WHITE),
            (323, "TCP     X / Y / Z     mm", "   ".join(f"{a:.1f}" for a in tip), CYAN),
            (
                660,
                "泵状态" if _ZH else "Pump",
                "ON" if state["enabled"] else "OFF",
                MINT if state["enabled"] else MUTE,
            ),
            (816, "累计吸走" if _ZH else "Removed", f"{state['total_removed_ml']:.4f} mL", MINT),
            (
                1040,
                "保护间隙" if _ZH else "Clearance",
                f"{c.check_collision()['clearance_m'] * 1000:.2f} mm",
                AMBER,
            ),
        ]:
            label(image, x, 562, key, 15, MUTE)
            label(image, x, 594, value, 20, color, True)
        self.writer.send(np.asarray(image))

    def finish(self, image):
        for _ in range(self.fps * 2):
            self.writer.send(np.asarray(image))


def single_pass(tools, video=None):
    """Use a single visible region and one fixed suction interval to exercise the API."""
    actions = []

    def call(name, **args):
        if video:
            video.stage = name + "()"
        result = tools.call(name, **args)
        actions.append(dict(name=name, arguments=args, result=result))
        if not result["ok"]:
            raise RuntimeError(f"{name} 失败，{result['code']}。已停止演示，请检查目标与工作空间。")
        return result

    def snapshot():
        obs = tools.observe_scene()
        det = tools.detect_blood(frame_id=obs["frame_id"])
        return (obs["rgb"], det.pop("mask"), obs["timestamp"]), det

    call("get_robot_state")
    home = call("get_tcp_pose")["position_m"]
    call("wait", duration_s=3.5)
    before, first = snapshot()
    if not first["regions"]:
        raise RuntimeError("未检出血液，演示未启动吸引。")
    target = tools.localize_blood(first["regions"][0]["id"], frame_id=first["frame_id"])
    if target["status"] != "ok":
        raise RuntimeError("本帧目标缺少有效深度或法向，演示未启动吸引。")
    p = np.array(target["position_world"]) + 0.006 * np.array(target["surface_normal_world"])
    call("move_to_pose", position_m=[*p[:2].tolist(), home[2]], speed_m_s=0.075)
    actual = call("get_tcp_pose")["position_m"]
    descent = call("move_relative", delta_m=(p - actual).tolist(), speed_m_s=0.075)
    call("check_motion_status")
    call("check_collision")
    call("set_suction_level", level=0.8)
    call("set_suction", enabled=True)
    try:
        intake = call("wait", duration_s=1.1)
    finally:
        call("set_suction", enabled=False)
    call("retreat", speed_m_s=0.075)
    call("move_to_pose", position_m=home, speed_m_s=0.075)
    state = call("get_suction_state")
    after, last = snapshot()
    report = dict(
        before=first,
        after=last,
        target=target,
        removed_ml=intake["removed_ml"],
        position_error_m=descent["position_error_m"],
        pump=state["enabled"],
        min_clearance_m=min(
            e["result"]["min_clearance_m"] for e in actions if "min_clearance_m" in e["result"]
        ),
        actions=actions,
    )
    return report, before, after


def run(args, segmenter):
    path = args.output
    path.mkdir(parents=True, exist_ok=True)
    controller = PiperController(args.tissue, seed=args.seed, seconds=13, difficulty="easy")
    with film_camera(controller.scene) as camera:
        tools = SurgicalRUAHarness(camera.capture, segmenter, controller=controller)
        video = Video(controller, camera, path / "control.mp4") if args.video else None
        if video:
            controller.on_step = video.frame
        try:
            report, before, after = single_pass(tools, video)
            report["seed"] = args.seed
            report["tissue"] = str(controller.scene.tissue)
            image = preview(before, after, report)
            image.save(path / "comparison.png")
            (path / "feedback.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            )
            if video:
                video.finish(image)
        finally:
            controller.on_step = None
            if video:
                video.writer.close()
    print(
        f"吸走 {report['removed_ml']:.4f} mL，吸引前后检出 {before[1].sum()} → {after[1].sum()} 像素。结果位于 {path}"
    )
