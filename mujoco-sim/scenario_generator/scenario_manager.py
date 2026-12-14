"""Dataset history. A scenario is immutable and can have many independent runs."""

import json
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

from suction_capture import Capture

from .generator import ROOT, SPLITS, events

DEFAULT_DATASET = ROOT / 'mujoco-sim/scenario_dataset'


def load_config(path):
    file = Path(path)
    if file.is_dir():
        file /= 'config.yaml'
    try:
        doc = yaml.safe_load(file.read_text(encoding='utf-8'))
        if not isinstance(doc['environment']['tissue_model'], str) or not isinstance(
            doc['scenario'], dict
        ):
            raise TypeError('场景模型路径或参数无效。')
        return doc
    except (KeyError, TypeError, yaml.YAMLError) as e:
        raise ValueError(f'无法读取场景配置 {file}，请检查 YAML 格式。') from e


def save_json(path, data):
    with NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as tmp:
        json.dump(
            data,
            tmp,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda obj: obj.item() if isinstance(obj, np.generic) else str(obj),
        )
    Path(tmp.name).replace(path)


class Dataset:
    def __init__(self, root=DEFAULT_DATASET):
        self.root = Path(root).expanduser()
        self.log = self.run = self.folder = None
        for split in SPLITS:
            (self.root / split).mkdir(mode=0o700, exist_ok=True, parents=True)

    def register(self, scene):
        import mujoco

        cfg = scene.config
        meta = cfg['scenario']
        folder = self.root / meta['split'] / meta['id']
        folder.mkdir(mode=0o700, exist_ok=True)
        self.folder = folder
        config_path = folder / 'config.yaml'
        if config_path.exists():
            if load_config(config_path) != cfg:
                raise ValueError(f'历史配置已被外部修改，禁止覆盖 {config_path}')
        else:
            config_path.write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8'
            )
        if not (folder / 'metadata.json').exists():
            save_json(
                folder / 'metadata.json',
                dict(
                    **meta,
                    **cfg['environment'],
                    created=datetime.now().astimezone().isoformat(),
                    mujoco=mujoco.__version__,
                    numpy=np.__version__,
                    registry=scene.surface.registry,
                    timeline=[
                        {k: e[k] for k in ('id', 'organ', 'start_time', 'duration')}
                        for e in sorted(events(cfg), key=lambda e: e['start_time'])
                    ],
                ),
            )
        return folder

    def begin(self, scene):
        if self.log:
            raise RuntimeError('上一轮尚未结束。')
        folder = self.register(scene)
        self.run = folder / 'runs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.run.mkdir(parents=True, mode=0o700)
        self.log = Capture(scene, csv_path=self.run / 'steps.csv')
        self.log.save(scene)

    def finish(self, scene):
        if self.log:
            self.log.close()
            self.log = None
            result = dict(scene.result(), run=self.run.name)
            save_json(self.run / 'result.json', result)
            save_json(self.folder / 'result.json', result)

    def history(self):
        files = list(self.root.glob('*/scenario_*/config.yaml'))
        return sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)
