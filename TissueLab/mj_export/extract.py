"""Read a TissueLab scene in background Blender without modifying its .blend."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def array(items, key, width, dtype=np.float32):
    result = np.empty(len(items) * width, dtype=dtype)
    items.foreach_get(key, result)
    return result.reshape(-1, width)


def extract(obj, mesh, scale, root, parts):
    mesh.calc_loop_triangles()
    if not mesh.loop_triangles:
        return
    world = np.asarray(obj.matrix_world, dtype='f')
    rotation = world[:3, :3]
    positions = (array(mesh.vertices, 'co', 3) @ rotation.T + world[:3, 3]) * scale
    normals = array(mesh.vertices, 'normal', 3) @ np.linalg.inv(rotation)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    faces = array(mesh.loop_triangles, 'vertices', 3, np.int32)
    slots = array(mesh.loop_triangles, 'material_index', 1, np.int32).ravel()
    if np.linalg.det(rotation) < 0:
        faces = faces[:, ::-1]
    colors = None
    attr = mesh.color_attributes.get('Tissue')
    if attr is not None and attr.domain == 'POINT':
        rgb = array(attr.data, 'color_srgb', 4)[:, :3]
        colors = np.rint(np.clip(rgb, 0, 1) * 255).astype('uint8')
    for slot in np.unique(slots):
        mat = mesh.materials[slot] if slot < len(mesh.materials) else None
        linear = np.clip(mat.diffuse_color[:3] if mat else [.5]*3, 0, 1)
        rgb = np.where(linear <= .0031308, linear*12.92, 1.055*linear**(1/2.4)-.055)
        key = ('vessel' if obj.type == 'CURVE' else 'tissue') + f'_{len(parts)+1:03d}'
        section = faces[slots == slot]
        data = dict(vertices=positions, normals=normals, faces=section)
        if colors is not None:
            data['colors'] = colors
        np.savez(root / (key + '.npz'), **data)
        parts.append(dict(key=key, name=obj.name, material=mat.name if mat else '',
                          rgb=rgb.tolist(), textured=colors is not None))


def main(root):
    scene = bpy.context.scene
    scene.frame_set(1)
    graph = bpy.context.evaluated_depsgraph_get()
    scale = scene.unit_settings.scale_length
    parts = []
    for source in sorted(scene.objects, key=lambda ob: (ob.type != 'MESH', ob.name)):
        if source.hide_render or source.type not in {'MESH', 'CURVE'}:
            continue
        obj = source.evaluated_get(graph)
        try:
            mesh = obj.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
            extract(obj, mesh, scale, root, parts)
        finally:
            obj.to_mesh_clear()
    if not parts:
        raise ValueError('No renderable tissue in scene')
    camera = scene.camera
    ratio = scene.render.resolution_x / scene.render.resolution_y
    meta = dict(meters_per_unit=scale, parts=parts, aspect=ratio)
    if camera and camera.data.type == 'PERSP':
        m = camera.matrix_world
        meta['camera'] = dict(pos=list(m.translation * scale), quat=list(m.to_quaternion()),
                              fovy=float(np.degrees(2*np.arctan(camera.data.sensor_width /
                                         (2*camera.data.lens*ratio)))))
    (root/'geometry.json').write_text(json.dumps(meta, ensure_ascii=False), 'utf8')


main(Path(sys.argv[sys.argv.index('--')+1]))
