"""Surgical-RUA surgical scenario generator, dataset replay and visual editor."""

import argparse
import math
import zipfile
from pathlib import Path

import numpy as np

from scenario_generator.generator import LEVELS, ROOT, SPLITS, TYPES, Options
from scenario_generator.scenario_manager import DEFAULT_DATASET, Dataset, load_config
from scenario_generator.scene import ScenarioScene
from simulate import preview_path
from smoke_simulator.renderer import configure_gl


def parser():
    p = argparse.ArgumentParser(description='手术场景生成、预览和重播')
    p.add_argument('--tissue', type=Path, help='TissueLab 历史目录、导出目录、XML 或 ZIP')
    p.add_argument('--config', type=Path, help='重播指定 YAML 或场景目录')
    p.add_argument('--piper', action='store_true', help='将电刀和吸引器安装在双 PiPER 上')
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET, help='输出目录')
    p.add_argument('--type', choices=TYPES, dest='kind', help='场景类型，默认 mixed')
    p.add_argument('--difficulty', choices=LEVELS, help='难度，默认 medium')
    p.add_argument('--level', type=int, choices=range(1, 5), help='课程等级，自动选择类型、难度和数量')
    p.add_argument('--seed', type=int, help='初始种子，批量生成时逐轮加一')
    p.add_argument('--split', choices=SPLITS, help='训练、验证或测试分区，默认 training')
    p.add_argument('--seconds', type=float, help='每轮时长 4 至 600 秒，默认 15 秒')
    p.add_argument('--episodes', type=int, default=1, help='离线批量生成轮数')
    p.add_argument('--auto', action='store_true', help='开启自动吸引示范，默认关闭')
    for k, title in [('blood', '出血'), ('smoke', '烟雾')]:
        p.add_argument('--' + k + '-count', type=int, help=title + '事件数，最多 3 个')
        p.add_argument('--' + k + '-rate', type=float, help=title + '速率，分别以 mL/s 和 U/s 计')
        p.add_argument('--' + k + '-organ', help=title + '所在的组织 geom 名称')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--generate-only', action='store_true', help='仅生成并校验配置')
    mode.add_argument('--headless', action='store_true', help='离线执行并保存逐步指标')
    mode.add_argument('--preview', type=Path, help='导出 MP4、WebP 动画或 PNG 末帧')
    mode.add_argument('--list-organs', action='store_true', help='列出固定模型的组织编号和可见网格数量')
    return p


def offline(s, db, args):
    from scenario_generator.view import View
    from smoke_simulator.output import export

    view = View(s, export=True) if args.preview else None
    try:
        for i in range(args.episodes):
            if i:
                s.reset()
            print(db.register(s) / 'config.yaml')
            if args.generate_only:
                continue
            db.begin(s)

            def frames():
                count = math.ceil(s.duration * 20)
                for frame in range(count + 1):
                    if frame:
                        s.step(min(frame / 20, s.duration) - s.elapsed)
                        db.log.save(s)
                    if view and (args.preview.suffix.lower() != '.png' or frame == count):
                        yield np.asarray(view.draw(s))

            try:
                if view:
                    path = preview_path(args.preview, 'piper' if args.piper else 'scenarios')
                    export(frames(), path, 20)
                    print(f'已保存 {path}')
                else:
                    for _ in frames():
                        pass
            finally:
                db.finish(s)
            print(
                f"完成 {s.film.time:g} s，累计液量 {s.film.emitted_ml:.4f} mL，产烟 {s.smoke.generated:.4f} U"
            )
    finally:
        if view:
            view.close()


def main():
    p = parser()
    a = p.parse_args()
    if a.episodes < 1 or (a.episodes != 1 and not (a.generate_only or a.headless)):
        p.error('批量模式请使用 --generate-only 或 --headless，轮数必须为正整数。')
    if a.preview and a.preview.suffix.lower() not in ('.mp4', '.webp', '.png'):
        p.error('预览格式应为 MP4、WebP 或 PNG。')
    params = {k: getattr(a, k) for k in Options.__annotations__ if getattr(a, k) is not None}
    if a.config and (a.seed is not None or params != {'auto': False} or a.episodes != 1):
        p.error('重播使用 YAML 中的参数。请移除额外的生成选项。')
    if a.level and any(x is not None for x in (a.kind, a.difficulty, a.blood_count, a.smoke_count)):
        p.error('课程等级会指定类型、难度和事件数，请勿同时指定这些参数。')
    if not (a.list_organs or a.generate_only or a.headless):
        configure_gl(True)
    try:
        cfg = load_config(a.config) if a.config else None
        tissue = a.tissue
        if tissue is None and cfg:
            tissue = ROOT / cfg['environment']['tissue_model']
        if tissue is None:
            available = sorted((ROOT / 'TissueLab/asset').glob('*/mujoco/scene.xml'))
            if not available:
                p.error('没有找到组织模型，请指定 --tissue。')
            tissue = available[-1].parent.parent
        options = Options(kind='clean') if a.list_organs else Options(**params)
        s = ScenarioScene(tissue, seed=a.seed, options=options, config=cfg, piper=a.piper)
        if a.list_organs:
            print('geom_id  mesh_id  可见格数   组织标识和名称')
            for key, o in s.surface.registry.items():
                print(
                    f"{o['geom_id']:>7}  {o['mesh_id']:>7}  {o['visible_cells']:>7}   {key}  {o['name']}"
                )
            return
        db = Dataset(a.dataset)
        if a.generate_only or a.headless or a.preview:
            offline(s, db, a)
        else:
            from scenario_generator.editor import Editor

            Editor(s, db).run()
    except (ValueError, RuntimeError, OSError, zipfile.BadZipFile) as e:
        p.error(str(e))


if __name__ == '__main__':
    main()
