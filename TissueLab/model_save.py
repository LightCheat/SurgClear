"""Save an editable snapshot alongside the original history without touching inputs."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import zipfile

from connection import Problem
from mj_export import fingerprint, validated_export


def archive_path(folder):
    return folder / f'TissueLab_{folder.name}_models.zip'


def saved_models(folder):
    path = archive_path(folder)
    if path.is_symlink() or not path.is_file():
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            has_scene = 'mujoco/scene.xml' in archive.namelist()
        saved = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
        return dict(filename=path.name, mujoco=has_scene, savedAt=saved.isoformat(timespec='seconds'))
    except (OSError, zipfile.BadZipFile):
        return None


def save_models(source):
    folder = source.parent
    target = archive_path(folder)
    if target.is_symlink():
        raise Problem('保存路径异常，请检查历史目录。')
    try:
        stamp = fingerprint(source)
        export = validated_export(source)
        if not export and ((folder/'mujoco').exists() or (folder/'mujoco').is_symlink()):
            raise Problem('MuJoCo 文件不完整或与当前工程不匹配，请重新转换后保存。')
        # Write to the same filesystem so a failed save cannot damage an earlier one.
        with tempfile.TemporaryDirectory(dir=folder, prefix='.save-') as temp:
            pending = Path(temp)/target.name
            with zipfile.ZipFile(pending, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                archive.write(source, source.name, compress_type=zipfile.ZIP_STORED)
                if export:
                    for asset in export[1]:
                        archive.write(asset, asset.relative_to(folder))
            if fingerprint(source) != stamp:
                raise Problem('保存期间 Blender 工程发生变化，请重新保存。')
            os.replace(pending, target)
        return saved_models(folder)
    except OSError as exc:
        raise Problem('未能保存模型，请检查磁盘空间和历史目录的写入权限。') from exc


def open_folder(folder):
    try:
        if os.name == 'nt':
            os.startfile(str(folder))
            return
        command = 'open' if sys.platform == 'darwin' else 'xdg-open'
        proc = subprocess.Popen([command, str(folder)], stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if proc.wait(timeout=.6):
                raise OSError
        except subprocess.TimeoutExpired:
            threading.Thread(target=proc.wait, daemon=True).start()
    except OSError as exc:
        raise Problem('无法打开文件管理器，请按页面显示的路径查看。') from exc
