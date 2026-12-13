"""Deterministic checks on the Blender object, independent of model-generated text."""


def inspect_surface(obj, image, used, inspected, label, fusion):
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        closed = (
            bool(bm.faces)
            and all(e.is_manifold for e in bm.edges)
            and all(v.is_manifold for v in bm.verts)
        )
        positive = bm.calc_volume(signed=True) > 0
    finally:
        bm.free()
    uv = obj.data.uv_layers.active
    materials = obj.data.materials
    packed = bool(image.packed_file and image.packed_file.size > 0)
    linked = len(materials) == 2 and any(
        n.type == "TEX_IMAGE" and n.image == image and n.outputs["Color"].is_linked
        for n in materials[0].node_tree.nodes
    )
    checks = {
        "closed": closed,
        "positiveVolume": positive,
        "uv": bool(uv and len(uv.data) == len(obj.data.loops)),
        "packedTexture": packed,
        "linkedMaterial": linked,
    }
    warnings = []
    if not closed or not positive:
        warnings.append("网格存在封闭性或朝向问题，请检查边缘或重新勾画。")
    if not all((checks["uv"], packed, linked)):
        raise ValueError("未通过 UV 和材质检查，请重新生成。")
    if fusion and inspected > 1 and used == 1:
        warnings.append("辅助影像未达到融合条件，实际仅使用主画面。")
    if "背景复杂" in label:
        warnings.append("未能自动分离组织，请检查完整视野，必要时勾画选区。")
    return {"checks": checks, "warnings": warnings}
