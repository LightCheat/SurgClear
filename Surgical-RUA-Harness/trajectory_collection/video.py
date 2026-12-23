"""Render from verified tool replay, keeping evaluation overlays out of perception."""

from pathlib import Path

import numpy as np
from PIL import ImageDraw

from control_demo import BG, CYAN, MINT, MUTE, WHITE, Video, label, preview
from demo import _ZH


class Movie(Video):
    def __init__(self, c, camera, path, meta, stats):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        super().__init__(c, camera, self.path)
        self.stats = stats
        self.initial = None
        self.steps = 0
        self.review_net = None
        self.title = f"{meta['expert'].upper()}    /    {meta['policy']['strategy'].upper()}    /    {meta['seed']}"

    def begin_unobserved(self, net):
        # These verification overlays never enter the model's actual observations.
        self.review_net = net
        self.initial = self.review_frame()

    def review_frame(self):
        frame = self.camera.capture()
        return frame.rgb.copy(), self.review_net.predict(frame.rgb).mask, frame.timestamp

    def decision(self, cmd, result):
        if self.review_net is None:
            return
        from PIL import Image

        frame = self.camera.capture()
        renderer = self.camera.renderer
        renderer.update_scene(self.controller.d, camera=self.view)
        canvas = Image.new("RGB", (1280, 624), BG)
        canvas.paste(Image.fromarray(renderer.render()), (0, 60))
        canvas.paste(Image.fromarray(frame.rgb), (640, 60))
        label(canvas, 20, 30, self.title, 17, CYAN, True)
        label(canvas, 660, 30, "模型动作与反馈" if _ZH else "Action and feedback", 19, WHITE, True)
        label(canvas, 1150, 30, f"{frame.timestamp:.2f} s", 17, MUTE)
        label(canvas, 20, 562, "工具调用" if _ZH else "Tool", 14, MUTE)
        label(canvas, 20, 595, cmd["name"] + "()", 19, WHITE, True)
        label(canvas, 374, 562, "控制器状态" if _ZH else "Status", 14, MUTE)
        ok = result.get("ok", True)
        label(canvas, 374, 595, result.get("code", "ok"), 19, MINT if ok else "#ffac70", True)
        label(canvas, 725, 562, "TCP  (mm)", 14, MUTE)
        xyz = self.controller.get_tcp_pose()["position_m"]
        label(canvas, 725, 595, "   ".join(f"{1000 * x:.1f}" for x in xyz), 19, WHITE, True)
        label(canvas, 1100, 562, "泵" if _ZH else "Pump", 14, MUTE)
        label(canvas, 1100, 595, "ON" if self.controller.scene.pump else "OFF", 19, MINT, True)
        for _ in range(6 if ok else 12):
            self.writer.send(np.asarray(canvas))

    def observed(self, mask):
        frame = self.camera._last
        self.steps += 1
        self.latest = frame.rgb.copy(), mask.copy(), frame.timestamp
        if self.initial is None:
            self.initial = self.latest
        image = preview(
            self.initial,
            self.latest,
            dict(
                removed_ml=self.controller.get_suction_state()["total_removed_ml"],
                min_clearance_m=self.controller.check_collision()["clearance_m"],
            ),
        )
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 540, 1280, 624), fill=BG)
        draw.rectangle((650, 0, 840, 59), fill=BG)
        label(
            image,
            660,
            30,
            f"观测 {self.steps:02d}" if _ZH else f"Frame {self.steps}",
            21,
            WHITE,
            True,
        )
        label(image, 20, 580, self.title, 18, CYAN, True)
        label(image, 470, 580, "可见积血" if _ZH else "Blood area", 16, MUTE)
        label(image, 590, 580, f"{int(mask.sum()):,} px", 22, MINT, True)
        label(image, 855, 580, "累计吸走" if _ZH else "Removed", 16, MUTE)
        label(image, 985, 580, f"{self.controller.scene.film.sucked_ml:.4f} mL", 22, MINT, True)
        for _ in range(8):
            self.writer.send(np.asarray(image))

    def finish(self):
        if self.review_net:
            self.latest = self.review_frame()
        image = preview(self.initial, self.latest, self.stats)
        if self.review_net:
            ImageDraw.Draw(image).rectangle((650, 0, 840, 59), fill=BG)
            label(image, 660, 30, "终态离线核验" if _ZH else "Final review", 20, WHITE, True)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 540, 1280, 624), fill=BG)
        if not self.stats["safe_finish"] and not self.review_net:
            draw.rectangle((650, 0, 840, 59), fill=BG)
            label(image, 660, 30, "末次观测" if _ZH else "Last view", 21, WHITE, True)
        status = self.stats["reason"]
        if self.review_net:
            status = (
                ("达标" if _ZH else "PASS")
                if self.stats["success"]
                else ("未达标" if _ZH else "FAIL")
            )
        for x, k, v in [
            (20, "独立评价" if self.review_net and _ZH else "终止状态" if _ZH else "Stop", status),
            (355, "实际吸走占比" if _ZH else "Removed", f"{self.stats['clearance_ratio']:.2%}"),
            (610, "吸引次数" if _ZH else "Intakes", str(self.stats["suction_count"])),
            (830, "工具调用" if _ZH else "Calls", str(self.stats["tool_calls"])),
            (
                1040,
                "最小间隙" if _ZH else "Clearance",
                f"{self.stats['min_clearance_m'] * 1000:.2f} mm",
            ),
        ]:
            label(image, x, 561, k, 15, MUTE)
            label(image, x, 594, v, 22, MINT, True)
        image.save(self.path.with_suffix(".png"))
        super().finish(image)

    def close(self):
        self.writer.close()
