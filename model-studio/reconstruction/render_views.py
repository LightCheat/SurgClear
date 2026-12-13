"""Render linked copies of the actual Blender mesh in an isolated, disposable scene."""

import math

import numpy as np
from mathutils import Vector
from PIL import Image

SIZE = 352
ANGLES = (0, 50, 90)


def aim(obj, target):
    obj.rotation_euler = (
        (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


def render(obj, out):
    import bpy

    scene = bpy.data.scenes.new("Visual review")
    objects, lights = [], []
    camera = bpy.data.cameras.new("Review camera")
    world = bpy.data.worlds.new("Review world")
    temp = out / "review-render.png"

    def add(name, data, location):
        item = bpy.data.objects.new(name, data)
        objects.append(item)
        scene.collection.objects.link(item)
        item.location = location
        return item

    try:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 4
        scene.cycles.max_bounces = 2
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.render.threads_mode = "FIXED"
        scene.render.threads = 6
        scene.render.resolution_x = SIZE * len(ANGLES)
        scene.render.resolution_y = SIZE
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.filepath = str(temp.resolve())
        scene.view_settings.view_transform = "AgX"
        scene.world = world
        world.color = (0.40, 0.43, 0.50)
        verts = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", verts)
        verts = verts.reshape(-1, 3)
        middle = Vector((verts.max(axis=0) + verts.min(axis=0)) * 0.5)
        span = max(2.4, np.linalg.norm(np.ptp(verts[:, :2], axis=0)) * 1.13)
        camera.type = "ORTHO"
        camera.ortho_scale = span * 3
        scene.camera = add("Orthographic", camera, (0, -10, 0))
        aim(scene.camera, (0, 0, 0))
        for i, angle in enumerate(ANGLES):
            item = add("View", obj.data, ((i - 1) * span, 0, 0))
            item.rotation_euler.z = math.radians(angle)
            item.location -= item.rotation_euler.to_matrix() @ middle
        for pos, power, size in [
            ((-3, -4, 5), 540, 5),
            ((4, -3, 1), 240, 4),
            ((1, 3, 4), 650, 4),
        ]:
            area = bpy.data.lights.new("Softbox", "AREA")
            lights.append(area)
            area.energy, area.size = power, size
            aim(add("Softbox", area, pos), (0, 0, 0))
        bpy.ops.render.render(scene=scene.name, write_still=True)
        with Image.open(temp) as raw:
            rgba = raw.convert("RGBA")
        alpha = np.asarray(rgba)[:, :, 3] > 128
        spans = []
        for part in np.hsplit(alpha, 3):
            y, x = np.where(part)
            if (
                not len(x)
                or min(x.min(), y.min()) == 0
                or max(x.max(), y.max()) == SIZE - 1
            ):
                raise ValueError("多视角检查未通过，预览为空或超出画面")
            spans.append([int(np.ptp(x)) + 1, int(np.ptp(y)) + 1])
        rgb = Image.new("RGB", rgba.size, (12, 25, 36))
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return rgb, spans
    finally:
        temp.unlink(missing_ok=True)
        for item in objects:
            bpy.data.objects.remove(item, do_unlink=True)
        bpy.data.scenes.remove(scene)
        bpy.data.cameras.remove(camera)
        bpy.data.worlds.remove(world)
        for light in lights:
            bpy.data.lights.remove(light)


def inspect_views(obj, out, info):
    picture, spans = render(obj, out)
    ratio = spans[2][0] / max(spans[0])
    info.update(sideRatio=round(ratio, 4), renders=1, scaleCorrection=1.0)
    if info["shape"] == "rounded":
        # An artistic proportion guardrail, never a thickness measurement.
        aspect = min(spans[0]) / max(spans[0])
        target = min(0.55, 0.49 * aspect**0.65) * info["scale"]
        factor = float(np.clip(target / ratio, 0.78, 1.22))
        if abs(factor - 1) > 0.10:
            vertices = obj.data.vertices
            original = np.empty(len(vertices) * 3, dtype=np.float32)
            vertices.foreach_get("co", original)
            adjusted = original.copy()
            adjusted[1::3] *= factor
            vertices.foreach_set("co", adjusted)
            obj.data.update()
            second, check = render(obj, out)
            new_ratio = check[2][0] / max(check[0])
            info["renders"] = 2
            if abs(new_ratio - target) < abs(ratio - target):
                picture = second
                info.update(
                    beforeRatio=round(ratio, 4),
                    sideRatio=round(new_ratio, 4),
                    scaleCorrection=round(factor, 4),
                )
            else:
                vertices.foreach_set("co", original)
                obj.data.update()
    picture.save(out / "views.jpg", quality=92)
