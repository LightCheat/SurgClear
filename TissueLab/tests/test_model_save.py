import zipfile

import history
import model_save
from test_agent import app, get, post, URL


def test_save_models_in_place(app, monkeypatch):
    client = app.test_client()
    folder = history.reserve(app.assets)
    route = '/api/jobs/' + folder.name
    source = folder/'组织.blend'
    source.write_bytes(b'first')
    (folder/'images'/'private.png').touch()
    metadata = dict(owner='private', filename=source.name, tag=folder.name, main='图.png',
                    created='2026', settings={}, status=dict(state='done'))
    history.save_json(folder/'history.json', metadata)
    assert post(client, route+'/save', {}).status_code == 404
    assert post(client, route+'/folder', {}).status_code == 404
    metadata['owner'] = ''
    history.save_json(folder/'history.json', metadata)
    assert client.post(route+'/save', base_url=URL).status_code == 403
    assert get(client, route).json['saved'] is None
    saved = post(client, route+'/save', {}).json['saved']
    assert saved['mujoco'] is False
    path = folder/saved['filename']
    assert get(client, route).json['saved'] == saved
    assert get(client, '/api/history').json['records'][0]['saved'] == saved
    with zipfile.ZipFile(path) as package:
        assert package.namelist() == [source.name]
        assert package.read(source.name) == b'first'
    source.write_bytes(b'edited')
    assert post(client, route+'/save', {}).status_code == 200
    assert list(app.assets.iterdir()) == [folder]
    assert list(folder.glob('*.zip')) == [path]
    with zipfile.ZipFile(path) as package:
        assert package.read(source.name) == b'edited'
    opened = []
    monkeypatch.setattr(model_save, 'open_folder', opened.append)
    assert post(client, route+'/folder', {'path': '/'}).status_code == 200
    assert opened == [folder]
    before = path.read_bytes()
    (folder/'mujoco').mkdir()
    assert post(client, route+'/save', {}).status_code == 400
    assert path.read_bytes() == before
    source.unlink()
    source.symlink_to(folder/'history.json')
    assert post(client, route+'/save', {}).status_code == 404
