"""Regression tests for the post-generation MuJoCo workflow."""
import hashlib
import io
import json
import time
import zipfile

import numpy as np
from PIL import Image

import history
import mj_export
from mj_export.build import atlas
from test_agent import app, get, post, URL


def test_texture_patch_uses_correct_png_row(tmp_path):
    colors = np.arange(45, dtype=np.uint8).reshape(-1, 3, 3)
    path = tmp_path/'atlas.png'
    uv = atlas(colors, path)
    pixels = np.asarray(Image.open(path))
    y, x = (uv[:, ::-1] * pixels.shape[:2]).astype(int).T
    np.testing.assert_array_equal(pixels[y, x], colors.reshape(-1, 3))


def test_conversion_access(app, tmp_path):
    client = app.test_client()
    folder = history.reserve(app.assets)
    tag = folder.name
    path = '/api/jobs/' + tag + '/mujoco'
    source = folder/'示例.blend'
    source.touch()
    info = dict(owner='someone-else', tag=tag, main='图.png', created='2026',
                settings={}, status=dict(state='done'), filename=source.name)
    history.save_json(folder/'history.json', info)
    assert get(client, path).status_code == 404
    assert post(client, path, {}).status_code == 404
    assert get(client, path+'/download.zip').status_code == 404
    assert post(client, path+'/open', {}).status_code == 404
    info.update(owner='', status=dict(state='running'))
    history.save_json(folder/'history.json', info)
    assert post(client, path, {}).status_code == 404
    info.update(status=dict(state='done'))
    history.save_json(folder/'history.json', info)
    assert client.post(path, base_url=URL).status_code == 403
    assert get(client, path).json == dict(state='idle')
    assert post(client, path+'/open', {}).status_code == 404
    source.unlink()
    source.symlink_to(folder/'history.json')
    assert post(client, path, {}).status_code == 404


def check_export(app, client, tag, source, metrics):
    """Called by both real Blender integration tests."""
    import mujoco as mj
    digest = hashlib.sha256(source.read_bytes()).digest()
    route = '/api/jobs/' + tag + '/mujoco'
    assert post(client, route, {}).status_code == 202
    assert post(client, route, {}).json['state'] in ('running', 'done')
    for _ in range(200):
        state = get(client, route).json
        if state['state'] != 'running':
            break
        time.sleep(.2)
    assert state['state'] == 'done', state
    assert state['textures'] == metrics['objects']
    assert state['meshes'] > metrics['objects']
    assert state['triangles'] > metrics['faces']
    assert hashlib.sha256(source.read_bytes()).digest() == digest
    assert get(app.test_client(), route+'/download.zip').status_code == 404
    assert get(client, route+'/mujoco.log').status_code == 404
    assert post(client, route, {}).status_code == 200
    if state['preview']:
        assert get(client, route+'/preview.png').data.startswith(b'\x89PNG')
    package = get(client, route+'/download.zip')
    dest = source.parent/'解压'
    with zipfile.ZipFile(io.BytesIO(package.data)) as z:
        assert all(f in ('scene.xml', 'manifest.json', 'preview.png') or
                   f.startswith(('meshes/', 'textures/')) for f in z.namelist())
        meta = json.loads(z.read('manifest.json'))
        z.extractall(dest)
    model = mj.MjModel.from_xml_path(str(dest/'scene.xml'))
    mj.mj_step(model, mj.MjData(model))
    assert model.ntex == state['textures'] and model.nmesh == state['meshes']
    assert not model.geom_contype.any() and not model.geom_conaffinity.any()
    assert 0 < max(meta['size_m']) < 1
    saved = post(client, '/api/jobs/'+tag+'/save', {}).json['saved']
    assert saved['mujoco']
    with zipfile.ZipFile(source.parent/saved['filename']) as combined:
        assert set(combined.namelist()) == {source.name} | {'mujoco/'+f for f in z.namelist()}
        assert combined.read(source.name) == source.read_bytes()
        assert combined.read('mujoco/scene.xml') == (dest/'scene.xml').read_bytes()
    source.touch()
    assert get(client, route).json['state'] == 'idle'
