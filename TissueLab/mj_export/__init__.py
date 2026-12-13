"""One local, read-only Blender conversion at a time. Publish only validated results."""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from pathlib import Path

from connection import Problem

HERE = Path(__file__).resolve().parent
ARCHIVE = 'TissueLab_MuJoCo.zip'


def fingerprint(source):
    stat = source.stat()
    return [stat.st_size, stat.st_mtime_ns]


def ready(source):
    bundle = validated_export(source)
    return bundle[0] if bundle else None


def validated_export(source):
    """Return the status and the exact scene assets safe to include in a save."""
    folder = source.parent/'mujoco'
    try:
        if folder.is_symlink() or not folder.is_dir():
            return None
        files = ['scene.xml', 'manifest.json']
        if any((folder/d).is_symlink() for d in ('meshes', 'textures')):
            return None
        if (folder/'manifest.json').is_symlink() or (folder/'.source.json').is_symlink():
            return None
        if json.loads((folder/'.source.json').read_text()) != fingerprint(source):
            return None
        meta = json.loads((folder/'manifest.json').read_text('utf8'))
        for part in meta['parts']:
            if not re.fullmatch(r'(?:tissue|vessel)_[0-9]+', part['key']):
                return None
            files.append("meshes/" + part['key'] + ".msh")
            if part['textured']:
                files.append("textures/" + part['key'] + ".png")
        if any((folder/f).is_symlink() or not (folder/f).is_file() for f in files + [ARCHIVE]):
            return None
        preview = folder/'preview.png'
        if preview.is_file() and not preview.is_symlink():
            files.append('preview.png')
        return dict(state='done', preview='preview.png' in files,
                    meshes=meta['meshes'], textures=meta['textures'], triangles=meta['triangles'],
                    size=(folder/ARCHIVE).stat().st_size), [folder/f for f in files]
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Conversion:
    def __init__(self, source, blender):
        self.source = source
        self.blender = blender
        self.status = dict(state='running', message='准备读取 Blender 工程', progress=5)

    def run(self):
        folder = self.source.parent
        try:
            stamp = fingerprint(self.source)
            with tempfile.TemporaryDirectory(dir=folder, prefix='.mj-') as temp, \
                    (folder/'mujoco.log').open('w', encoding='utf8') as log:
                root = Path(temp)
                def run(args, progress, message):
                    self.status = dict(state='running', message=message, progress=progress)
                    subprocess.run(args, cwd=HERE, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)

                run([self.blender, '-b', '--factory-startup', '--disable-autoexec', str(self.source),
                     '-t', '8', '--python-exit-code', '1', '-P', str(HERE/'extract.py'), '--', temp],
                    15, '读取组织网格、顶点色和血管曲线')
                run([sys.executable, '-I', str(HERE/'build.py'), temp],
                    48, '烘焙贴图并用 MuJoCo 加载场景')
                self.status = dict(state='running', message='打包网格、材质与场景', progress=85)
                out = root/'mujoco'
                with zipfile.ZipFile(root/ARCHIVE, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as package:
                    for f in sorted(out.rglob('*')):
                        if f.is_file():
                            package.write(f, f.relative_to(out))
                (root/ARCHIVE).rename(out/ARCHIVE)
                if fingerprint(self.source) != stamp:
                    raise Problem('转换期间 Blender 工程有更新，请重新转换。')
                (out/'.source.json').write_text(json.dumps(stamp))
                target = folder/'mujoco'
                # Keep any earlier or manually edited output when the source changes.
                if target.exists() or target.is_symlink():
                    target.rename(folder/f'mujoco-backup-{time.time_ns()}')
                out.rename(target)
            self.status = dict(state='done')
        except Exception as exc:
            message = str(exc) if isinstance(exc, Problem) else '转换失败，请检查工程目录中的 mujoco.log 后重试。'
            try:
                with (folder/'mujoco.log').open('a', encoding='utf8') as log:
                    traceback.print_exc(file=log)
            except OSError:
                message = '无法写入工程目录，请检查目录权限或可用空间。'
            self.status = dict(state='error', message=message)


def open_viewer(source):
    if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
        raise Problem('未检测到本机桌面，请下载 ZIP 后用 MuJoCo 打开。')
    scene = source.parent/'mujoco'/'scene.xml'
    simulator = HERE.parents[1]/'mujoco-sim'/'simulate.py'
    args = [sys.executable, '-I']
    if simulator.is_file():
        args.extend([str(simulator), '--scene', str(scene)])
    else:
        args.extend(['-m', 'mujoco.viewer', '--mjcf=' + str(scene)])
    with (source.parent/'mujoco.log').open('a') as log:
        proc = subprocess.Popen(args, cwd=HERE, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    try:
        if proc.wait(timeout=.5):
            raise Problem('MuJoCo 窗口启动失败，请检查 mujoco.log。')
    except subprocess.TimeoutExpired:
        threading.Thread(target=proc.wait, daemon=True).start()
