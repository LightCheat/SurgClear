"""Build a standalone MJCF scene and validate it in an isolated MuJoCo process."""
import json
import math
import os
import sys
import traceback
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image


def numbers(values):
    return ' '.join(f'{v:.9g}' for v in values)


def atlas(colors, path):
    """Give each triangle a padded 2x2 patch. Bilinear sampling interpolates
    A, B, C exactly when the fourth texel is B+C-A (within the RGB range).
    This preserves both sides of overlapping organs without projecting photos.
    """
    count = len(colors)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    patches = np.zeros((rows*cols, 2, 2, 3), dtype=np.uint8)
    patches[:count, 0, 0] = colors[:, 0]
    patches[:count, 0, 1] = colors[:, 1]
    patches[:count, 1, 0] = colors[:, 2]
    fourth = colors[:, 1].astype(np.int16) + colors[:, 2] - colors[:, 0]
    patches[:count, 1, 1] = np.clip(fourth, 0, 255)
    image = patches.reshape(rows, cols, 2, 2, 3).transpose(0, 2, 1, 3, 4)
    image = image.reshape(rows*2, cols*2, 3).repeat(2, axis=0).repeat(2, axis=1)
    Image.fromarray(image).save(path, compress_level=1)
    idx = np.arange(count)
    uv = np.empty((count, 3, 2), dtype='f')
    uv[:, :, 0] = ((idx % cols)[:, None]*4 + [1.5, 2.5, 1.5]) / (cols*4)
    # MuJoCo MSH texture coordinates start at the top of the PNG.
    uv[:, :, 1] = ((idx // cols)[:, None]*4 + [1.5, 1.5, 2.5]) / (rows*4)
    return uv.reshape(-1, 2)


def write_mesh(folder, part, data):
    key = part['key']
    vertices, normals, faces = data['vertices'], data['normals'], data['faces']
    if not np.isfinite(vertices).all() or not np.isfinite(normals).all():
        raise ValueError('Non-finite vertex or normal')
    uv = np.empty((0, 2), 'f')
    if part['textured']:
        uv = atlas(data['colors'][faces], folder/'textures'/f'{key}.png')
        # MSH uses a single index for position, normal and UV. Split UV seams
        # without changing the smooth normals or reducing the triangle count.
        indices = faces.ravel()
        faces = np.arange(len(indices), dtype=np.int32).reshape(-1, 3)
    else:
        indices, faces = np.unique(faces.ravel(), return_inverse=True)
        faces = faces.reshape(-1, 3)
    vertices = vertices[indices]
    with (folder/'meshes'/f'{key}.msh').open('wb') as stream:
        np.array([len(vertices), len(vertices), len(uv), len(faces)], '<i4').tofile(stream)
        vertices.astype('<f4', copy=False).tofile(stream)
        normals[indices].astype('<f4', copy=False).tofile(stream)
        uv.astype('<f4', copy=False).tofile(stream)
        faces.astype('<i4', copy=False).tofile(stream)
    part['triangles'] = len(faces)
    return vertices.min(axis=0), vertices.max(axis=0)


def build(root, out):
    meta = json.loads((root/'geometry.json').read_text('utf8'))
    (out/'meshes').mkdir(parents=True, exist_ok=True)
    (out/'textures').mkdir(exist_ok=True)
    scene = ET.Element('mujoco', model='TissueLab')
    add = ET.SubElement
    add(scene, 'compiler', angle='radian', autolimits='true')
    stat = add(scene, 'statistic')
    visual = add(scene, 'visual')
    add(visual, 'global', azimuth='90', elevation='-89', fovy='35', offwidth='1280', offheight='1280')
    add(visual, 'headlight', ambient='.255 .185 .185', diffuse='.51 .50 .49', specular='.48 .48 .48')
    assets = add(scene, 'asset')
    world = add(scene, 'worldbody')
    add(world, 'light', type='directional', pos='0 0 1', dir='.11 .24 -1',
        diffuse='.39 .35 .345', specular='.83 .83 .83', castshadow='false')
    if 'camera' in meta:
        cam = meta['camera']
        add(world, 'camera', name='scope', pos=numbers(cam['pos']),
            quat=numbers(cam['quat']), fovy=str(cam['fovy']))
    body = add(world, 'body', name='tissuelab')
    bounds = []
    for part in meta['parts']:
        key = part['key']
        with np.load(root/f'{key}.npz') as data:
            bounds.append(write_mesh(out, part, data))
        add(assets, 'mesh', name=key, file=f'meshes/{key}.msh', inertia='shell')
        if part['textured']:
            add(assets, 'texture', name=key, type='2d', file=f'textures/{key}.png')
            material = dict(texture=key, rgba='1 1 1 1')
        else:
            material = dict(rgba=numbers([*part['rgb'], 1]))
        add(assets, 'material', name=key, specular='.46', shininess='.83', **material)
        add(body, 'geom', type='mesh', name=key, mesh=key, material=key,
            contype='0', conaffinity='0', mass='0')
    lo = np.min(bounds, axis=(0, 1))
    hi = np.max(bounds, axis=(0, 1))
    stat.set('center', numbers((hi+lo)/2))
    stat.set('extent', str(float(max(hi-lo)*1.12)))
    meta['size_m'] = (hi-lo).tolist()
    ET.indent(scene)
    ET.ElementTree(scene).write(out/'scene.xml', encoding='utf-8', xml_declaration=True)
    return meta


def validate(out, meta):
    import mujoco as mj
    model = mj.MjModel.from_xml_path(str(out/'scene.xml'))
    data = mj.MjData(model)
    mj.mj_step(model, data)
    ntex = sum(p['textured'] for p in meta['parts'])
    if (model.nmesh != len(meta['parts']) or model.ntex != ntex or
            model.nmeshface != sum(p['triangles'] for p in meta['parts'])):
        raise ValueError('Mesh or texture count mismatch')
    meta.update(mujoco=mj.__version__, meshes=model.nmesh, textures=ntex,
                triangles=model.nmeshface, visual_only=True)
    (out/'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), 'utf8')
    # A desktop without a working offscreen GL context can still load the MJCF.
    try:
        preview(out, meta, model, data, mj)
    except Exception:
        traceback.print_exc()


def preview(out, meta, model, data, mj):
    width = min(1280, round(1080 * meta['aspect']))
    height = round(width / meta['aspect'])
    with mj.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera='scope' if model.ncam else -1)
        Image.fromarray(renderer.render()).save(out.parent/'preview.png')
        (out.parent/'preview.png').rename(out/'preview.png')


if __name__ == '__main__':
    if sys.platform.startswith('linux'):
        os.environ.setdefault('MUJOCO_GL', 'egl')
    root = Path(sys.argv[1])
    out = root/'mujoco'
    meta = build(root, out)
    print('MJCF written', flush=True)
    validate(out, meta)
