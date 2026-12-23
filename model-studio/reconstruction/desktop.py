"""Run in a new Blender GUI process, leaving the generated project open for editing."""

import json
import os
import sys
import traceback
from pathlib import Path

import bpy

base = Path(__file__).resolve().parent
job = Path(sys.argv[sys.argv.index("--") + 1])
config = json.loads((job / "request.json").read_text())
output = Path(config["output"])
os.umask(0o077)


def publish(stage, error=None):
    payload = {"stage": stage, "error": error, "version": bpy.app.version_string}
    temp = job / "state.tmp"
    temp.write_text(json.dumps(payload))
    temp.replace(job / "state.json")


def generate():
    if bpy.app.background:
        raise RuntimeError("需要可见的 Blender 桌面会话")
    if config["action"] == "open":
        if Path(bpy.data.filepath).resolve() != (output / "tissue.blend").resolve():
            raise RuntimeError("Blender 未能打开指定工程")
        return
    # --factory-startup in a separate process. Clear only its stock objects, before
    # the window can receive user events. Never reset a running editor.
    if bpy.data.filepath:
        raise RuntimeError("当前 Blender 已经打开其他文件，已停止建模")
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    scene.name = "Surgical-RUA"
    yield "starting"
    sys.path.insert(0, str(base))
    # Keep Blender's own bpy and NumPy first. Scientific extensions use the
    # compatible Python 3.11 environment already installed by setup.sh.
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("请使用内置 Python 3.11 的 Blender 4.5 LTS")
    sys.path.append(str(base / ".runtime/lib/python3.11/site-packages"))
    from build import build_steps

    steps = build_steps(output.parent, output, config["source"], config["mode"])
    while True:
        if bpy.context.scene != scene or bpy.data.filepath:
            raise RuntimeError("Blender 场景已切换，建模已停止")
        stage = next(steps, None)
        if stage is None:
            break
        yield stage
    if Path(bpy.data.filepath).resolve() != (output / "tissue.blend").resolve():
        raise RuntimeError("未保存 Blender 工程")


labels = {
    "starting": "Surgical-RUA  |  Preparing the modeling workspace",
    "filter": "Surgical-RUA  |  Masking instruments and screen overlays",
    "fusion": "Surgical-RUA  |  Aligning views and recovering occlusions",
    "depth": "Surgical-RUA  |  Reading reference and estimating depth",
    "mesh": "Surgical-RUA  |  Building surface geometry",
    "material": "Surgical-RUA  |  Applying UVs, textures and shape edits",
    "render": "Surgical-RUA  |  Rendering and checking three views",
    "export": "Surgical-RUA  |  Saving Blender project and GLB",
}
steps = generate()


def advance():
    try:
        if not job.exists():
            return None
        stage = next(steps, None)
        if stage is None:
            bpy.context.workspace.status_text_set(None)
            publish("ready")
            return None
        publish(stage)
        bpy.context.workspace.status_text_set(labels[stage])
        for area in bpy.context.screen.areas:
            area.tag_redraw()
        return 0.15
    except Exception as exc:
        traceback.print_exc()
        message = str(exc)
        if (
            not isinstance(exc, (ValueError, RuntimeError))
            or message.isascii()
            or len(message) > 120
        ):
            message = "Blender 桌面建模失败，请检查版本、依赖和影像内容"
        bpy.context.workspace.status_text_set(
            "Surgical-RUA  |  Build failed. See the web app."
        )
        if job.exists():
            publish("error", message)
        return None


bpy.context.preferences.view.show_splash = False
# Give the window its first draw and redraw between each stage.
if advance() is not None:
    bpy.app.timers.register(advance, first_interval=0.4)
