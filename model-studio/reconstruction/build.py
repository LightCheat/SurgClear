"""Convert a saved local project to a UV-textured Blender scene."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy import ndimage

from exclusions import InstrumentFilter, select_target, tissue_mask, connected_surface
from fusion import recover
from imaging import infer, reference, segment, scaled
from sculpt import closure_texture, sculpt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.tools.quality import inspect_surface


def geometry(
    mask, depth, detail, amplitude, operations, *, filtered=False, open_view=False
):
    h, w = mask.shape
    x, y, bw, bh = cv.boundingRect(mask)
    if min(bw, bh) < 8:
        raise ValueError("轮廓太小，无法构建表面")
    size = 240 if detail else 156
    rows, cols = [max(6, round(size * d / max(bh, bw))) for d in (bh, bw)]
    # A cell grid lets both sides and every boundary wall share exactly the same vertices.
    crop = mask[y : y + bh, x : x + bw]
    if filtered:
        # Excluded cells must stay empty, including internal instruments and wires.
        cells = (
            cv.resize(
                crop.astype(np.float32), (cols, rows), interpolation=cv.INTER_AREA
            )
            > 0.98
        )
    else:
        cells = cv.resize(crop, (cols, rows), interpolation=cv.INTER_NEAREST) > 0
        cells = ndimage.binary_closing(np.pad(cells, 2))[2:-2, 2:-2]
    groups, count = ndimage.label(cells)
    if count == 0:
        raise ValueError("未找到可建模区域，请选择完整视野")
    cells = groups == (np.bincount(groups.ravel())[1:].argmax() + 1)
    if not filtered:
        cells = ndimage.binary_fill_holes(cells)
    # Close diagonally touching cells that could introduce a non-manifold vertex.
    diag = (
        (cells[:-1, :-1] == cells[1:, 1:])
        & (cells[:-1, 1:] == cells[1:, :-1])
        & (cells[:-1, :-1] != cells[1:, :-1])
    )
    cells[:-1, :-1][diag] = True
    cells[:-1, 1:][diag] = True
    a = np.flatnonzero(cells.ravel())
    a = a + a // cols
    quad = np.stack([a, a + cols + 1, a + cols + 2, a + 1], axis=1)
    ids, remap = np.unique(quad, return_inverse=True)
    quad = remap.reshape(-1, 4)
    n = len(ids)
    j, i = np.divmod(ids, cols + 1)
    u = (x + 0.5 + i * (bw - 1) / cols) / w
    v = (y + 0.5 + j * (bh - 1) / rows) / h
    uv = np.stack([u, 1 - v], axis=1)
    smooth = cv.GaussianBlur(depth, (0, 0), 1.25 if detail else 3.5)
    z = ndimage.map_coordinates(
        smooth,
        (v * depth.shape[0] - 0.5, u * depth.shape[1] - 0.5),
        order=1,
        mode="nearest",
    )
    length = max(bh, bw)
    xy = np.stack([(i / cols - 0.5) * bw, (0.5 - j / rows) * bh], axis=1) * 2 / length
    front = np.column_stack((xy[:, 0], -(0.055 + amplitude * z), xy[:, 1]))
    edges = np.vstack([quad[:, [k, (k + 1) % 4]] for k in range(4)])
    _, indices, freq = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    first, last = edges[indices[freq == 1]].T
    back, info = sculpt(front, uv, mask, first, operations, i, j, open_view=open_view)
    # Smooth the outline along its own tangent. Interior UV samples remain fixed.
    nxt = np.arange(n)
    prev = nxt.copy()
    nxt[first] = last
    prev[last] = first
    for _ in range(5):
        for shell in (front, back):
            shell[first] = 0.5 * shell[first] + 0.25 * (
                shell[nxt[first]] + shell[prev[first]]
            )
    back[:, [0, 2]] = front[:, [0, 2]]
    sides = np.stack([last, first, first + n, last + n], axis=1)
    faces = np.vstack([quad, quad[:, ::-1] + n, sides])
    return np.vstack([front, back]), faces, uv, len(quad), info


def export_steps(out, rgb, mask, mesh, roughness, evidence):
    import bpy

    if bpy.app.background:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    from render_views import inspect_views

    vertices, faces, uv, visible, info = mesh
    data = bpy.data.meshes.new("Tissue surface")
    data.from_pydata(vertices.tolist(), [], faces.tolist())
    data.update()
    obj = bpy.data.objects.new("Tissue • Relative depth", data)
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    obj["notice"] = (
        "Visible surface estimate only. Synthetic backing. No metric calibration. Not for clinical use."
    )
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    from mathutils import Vector

    # A slight oblique view makes surface relief visible as the mesh appears.
    rotation = Vector((0.48, -1.0, 0.18)).to_track_quat("Z", "Y")
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.region_3d.view_rotation = rotation
            space.region_3d.view_distance = 3.4
            space.region_3d.view_perspective = "ORTHO"
    yield "material"
    layer = data.uv_layers.new(name="Reference UV")
    coords = np.zeros((len(faces), 4, 2), dtype=np.float32)
    coords[:] = uv[faces % len(uv)]
    layer.data.foreach_set("uv", coords.ravel())
    front = bpy.data.materials.new("Surface | Source image")
    front.use_nodes = True
    nodes = front.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-520, 360)
    image = bpy.data.images.load(str(out / "texture.png"))
    image.pack()
    image.filepath = "//texture.png"
    tex.image = image
    front.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    backing = bpy.data.materials.new("Synthetic backing | No observed texture")
    backing.use_nodes = True
    fill = np.median(rgb[mask > 0], axis=0) / 255.0
    base_color = (*np.power(fill, 2.2) * 0.65, 1)
    backing.node_tree.nodes.get("Principled BSDF").inputs[
        "Base Color"
    ].default_value = base_color
    backing.diffuse_color = base_color
    if info["shape"] == "rounded":
        closure = backing.node_tree.nodes.new("ShaderNodeTexImage")
        closure.location = (-520, 360)
        closure.image = bpy.data.images.load(str(out / "closure.png"))
        closure.image.pack()
        closure.image.filepath = "//closure.png"
        shader = backing.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Roughness"].default_value = roughness
        backing.node_tree.links.new(
            closure.outputs["Color"], shader.inputs["Base Color"]
        )
    data.materials.append(front)
    data.materials.append(backing)
    data.polygons.foreach_set(
        "material_index", (np.arange(len(faces)) >= visible).astype("i")
    )
    data.polygons.foreach_set(
        "use_smooth",
        np.ones(len(faces), dtype=bool)
        if info["shape"] != "surface"
        else np.arange(len(faces)) < visible,
    )
    # Preserve the measured image boundary in UV while softening the grid staircase.
    modifier = obj.modifiers.new("Edge smoothing", "SMOOTH")
    modifier.factor = 0.65
    modifier.iterations = 8 if info["shape"] == "rounded" else 4
    modifier.use_y = info["shape"] != "surface"
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.shading.type = "SOLID"
            space.shading.light = "STUDIO"
            space.shading.color_type = "TEXTURE"
    if info["shape"] == "rounded":
        bevel = obj.modifiers.new("Blend closure", "SMOOTH")
        bevel.use_x, bevel.use_y, bevel.use_z = False, True, False
        bevel.factor = 0.68
        bevel.iterations = 8
        bpy.ops.object.modifier_apply(modifier=bevel.name)
    yield "render"
    inspect_views(obj, out, info)
    obj["illustrative_shape"] = info["shape"]
    quality = inspect_surface(obj, image, **evidence)
    if info["fallback"]:
        quality["warnings"].append(
            "没有独立轮廓，已保留可见表面。勾画选区后才能生成圆润示意体。"
        )
    if not quality["checks"]["closed"] or not quality["checks"]["positiveVolume"]:
        raise ValueError("网格封闭性或朝向检查未通过，请简化选区")
    yield "export"
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "tissue.blend"), compress=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out / "tissue.glb"), export_format="GLB", export_extras=True
    )
    return len(vertices), len(faces), quality


def build_steps(project, out, source, mode):
    manifest = json.loads((project / "project.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    params = plan["parameters"]
    detail, fusion = params["detail"], params["fusion"]
    amplitude, roughness = params["amplitude"], params["roughness"]
    if (
        type(detail) is not bool
        or type(fusion) is not bool
        or type(amplitude) not in (float, int)
        or not 0.05 <= amplitude <= 0.65
        or type(roughness) not in (float, int)
        or not 0.05 <= roughness <= 1
    ):
        raise ValueError("建模参数超出支持范围")
    yield "filter"
    rgb, alpha, frame, others, count = reference(
        project, manifest["files"], source, fusion, plan.get("vision", {}).get("frame")
    )
    base, label = segment(rgb, alpha, mode)
    vision = plan.get("vision", {})
    base, label = select_target(base, vision.get("outline", []), mode, label)
    detector = InstrumentFilter()
    excluded, margins = detector.detect(rgb, split=True)
    visible, exclusion = tissue_mask(
        base, excluded, vision.get("exclusions", []), defer_components=True
    )
    # Only recover occlusions inside the selected target. HUD margins, manual
    # cut-outs and transparent background are never enlarged by registration.
    recoverable = (base > 0) & (visible == 0) & (margins == 0)
    before = rgb.copy()
    before[visible == 0] = (12, 25, 36)
    thumbnail = Image.fromarray(before)
    thumbnail.thumbnail((960, 960))
    thumbnail.save(out / "before.jpg", quality=89)
    del before
    matches, reports = [], []
    mask = visible
    owner = np.zeros_like(mask)
    if others:
        yield "fusion"
        scene = 1 - excluded
        if alpha is not None:
            scene &= (alpha >= 128).astype(np.uint8)
        scene[(base > 0) & (visible == 0)] = 0
        rgb, mask, owner, matches, reports = recover(
            rgb, scaled(rgb, 800), others, detector, scene, visible, recoverable
        )
    mask = connected_surface(mask, base)
    owner[mask == 0] = 0
    exclusion["removedPixels"] = int(base.sum()) - int(mask.sum())
    exclusion["targeted"] = label == "视觉主体轮廓"
    filtered = exclusion["removedPixels"] > 0
    if filtered:
        label = "已排除非组织区域" if base.all() else label + " · 已排除非组织区域"
    Image.fromarray(mask * 255).save(out / "mask.png")
    yield "depth"
    depth = infer(rgb, matches, mask, owner)
    # Each colour denotes the original file and frame, not just a count of inputs.
    provenance = np.zeros_like(rgb)
    provenance[mask > 0] = [181, 194, 203]
    used = 1
    for i, match in enumerate(matches, 1):
        record = match.record
        pixels = int(np.count_nonzero(owner == i))
        record["pixels"] = pixels
        if pixels:
            color = cv.cvtColor(
                np.uint8([[[(i * 68 + 18) % 180, 190, 244]]]), cv.COLOR_HSV2RGB
            )[0, 0]
            record["color"] = "#" + bytes(color).hex()
            provenance[owner == i] = color
        if pixels or record["depth"]:
            used += 1
        else:
            record["reason"] = "无可靠的新增覆盖或深度"
    Image.fromarray(provenance).save(out / "sources.png")
    fusion_report = dict(
        enabled=fusion,
        candidates=reports,
        recoverable=int(recoverable.sum()),
        recovered=int(np.count_nonzero(owner)),
    )
    yield "mesh"
    model = geometry(
        mask,
        depth,
        detail,
        amplitude,
        plan.get("operations", []),
        filtered=filtered,
        open_view=filtered and bool(base.all()),
    )
    reference_image = rgb.copy()
    reference_image[mask == 0] = (12, 25, 36)
    thumbnail = Image.fromarray(reference_image)
    thumbnail.thumbnail((960, 960))
    thumbnail.save(out / "reference.jpg", quality=89)
    # Outside the extracted region, replace the source with a narrow edge bleed.
    safe = rgb.copy()
    if not mask.all():
        safe[mask == 0] = 0
        edge = cv.dilate(mask, np.ones((9, 9), np.uint8)) - mask
        safe = cv.inpaint(safe, edge, 3, cv.INPAINT_TELEA)
    Image.fromarray(safe).save(out / "texture.png")
    if model[-1]["shape"] == "rounded":
        Image.fromarray(closure_texture(safe, mask)).save(out / "closure.png")
    depth[cv.resize(mask, depth.shape[::-1], interpolation=cv.INTER_NEAREST) == 0] = 0
    Image.fromarray((depth * 255).astype("uint8")).save(out / "depth.png")
    evidence = {"used": used, "inspected": count, "label": label, "fusion": fusion}
    verts, faces, quality = yield from export_steps(
        out, rgb, mask, model, roughness, evidence
    )
    if exclusion["targeted"]:
        quality["warnings"].append("主体轮廓由视觉模型估计，请对照原图复核。")
    if filtered:
        quality["warnings"].append(
            "无法对齐或仍被遮挡的位置留空。请核对融合边界、器械残留与误删区域。"
        )
    result = {
        "exclusion": exclusion,
        "fusion": fusion_report,
        "plan": plan,
        "sculpt": model[-1],
        "quality": quality,
        "source": source,
        "mode": mode,
        "frame": frame,
        "inspected": count,
        "used": used,
        "region": label,
        "vertices": verts,
        "faces": faces,
        "roughness": roughness,
        "amplitude": amplitude,
        "detail": detail,
        "method": "Depth Anything V2 Small · relative depth",
        "notice": "表面深度为估算，背面为人工封底，无真实尺度。仅用于可视化，不能用于临床判断。",
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


def run(project, out, source, mode):
    for _ in build_steps(project, out, source, mode):
        pass


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    except ValueError as e:
        if str(e).isascii():
            raise
        print("INPUT_ERROR", str(e), flush=True)
        sys.exit(2)
