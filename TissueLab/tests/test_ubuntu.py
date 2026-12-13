"""Local Ubuntu launcher, filename and service checks."""
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import history
import pipeline
import server


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux executable discovery')
def test_local_blender(tmp_path, monkeypatch):
    monkeypatch.setenv('PATH', '')
    monkeypatch.setenv('HOME', str(tmp_path))
    target = tmp_path / 'Blender 4.5' / 'blender'
    target.parent.mkdir()
    target.touch(mode=0o700)
    link = tmp_path / '.local/bin/blender'
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    override = tmp_path / 'override'
    override.touch(mode=0o600)
    monkeypatch.setenv('BLENDER_EXE', '~/override')
    assert pipeline.find_blender() == str(link)
    override.chmod(0o700)
    assert pipeline.find_blender() == str(override)


@pytest.mark.parametrize('body, expected', [
    (dict(app='TissueLab', version=2, ready=True), True),
    (dict(app='Other', version=2, ready=True), False),
    (dict(app='TissueLab', version=2, ready=False), False),
    (None, False),
])
def test_duplicate_launch(monkeypatch, body, expected):
    conn = Mock()
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps(body).encode()
    monkeypatch.setattr(server.http.client, 'HTTPConnection', lambda *a, **kw: conn)
    assert server.existing(8744) is expected
    conn.close.assert_called_once()


def test_long_utf8_source(tmp_path):
    name = history.clean_name('腹腔镜📷' * 24 + '.png')
    assert name.endswith('.png')
    assert len(name.encode()) <= 255
    (tmp_path / name).touch()
    (tmp_path / (Path(name).stem + '_20261214_000000_9999.blend')).touch()
