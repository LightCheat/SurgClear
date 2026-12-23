"""Shared CLI, interactive controls and headless recording for suction scenes."""
from contextlib import nullcontext
import os
from pathlib import Path
import queue
import time
import zipfile

import numpy as np

from bleeding_demo import demo_parser, positive, render_frame
from simulate import preview_path
from suction_capture import Capture, labels, render_hud


CONTROL_DT = .05


def offline(s, args, capture):
    import mujoco as mj
    from PIL import Image

    animated = args.preview and args.preview.suffix.lower() == '.webp'
    camera = -1 if args.overview else 'abdomen'
    needs_images = args.preview or capture.folder
    if args.preview:
        args.preview = preview_path(args.preview, 'suction')
        size = (960, 600) if animated else (1280, 800)
    else:
        size = (640, 400)
    context = mj.Renderer(s.model, width=size[0], height=size[1]) if needs_images else nullcontext()
    with context as renderer:
        def frames():
            n = int(np.ceil(args.seconds/CONTROL_DT))
            for index in range((n+1)*args.episodes):
                i = index % (n+1)
                if i == 0 and index:
                    s.report()
                    s.reset()
                    capture.episode += 1
                if i:
                    s.step(min(i*CONTROL_DT, args.seconds)-s.elapsed)
                preview = animated or (i == n and args.preview and capture.episode+1 == args.episodes)
                rgb = render_frame(s, renderer, camera) if preview or capture.folder else None
                if preview and not args.no_hud:
                    display = render_hud(renderer, s)
                else:
                    display = rgb
                capture.save(s, renderer, rgb)
                if preview:
                    yield Image.fromarray(display)

        images = frames()
        if animated:
            first = next(images)
            first.save(args.preview, save_all=True, append_images=images, loop=0,
                       duration=round(1000*CONTROL_DT), quality=90, method=3)
        elif args.preview:
            next(images).save(args.preview)
        else:
            for _ in images:
                pass
    if args.preview:
        print(f'已保存 {args.preview}')


def handle_key(s, key):
    import glfw
    steps = {glfw.KEY_LEFT: (-4., 0.), glfw.KEY_RIGHT: (4., 0.),
             glfw.KEY_UP: (0., 4.), glfw.KEY_DOWN: (0., -4.)}
    if key == glfw.KEY_A:
        s.auto = not s.auto
        s.stop_time = None
        s.fixed_z = None
        s.target = s.tip[:2].copy()
    elif key in steps or key in (glfw.KEY_S, glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN):
        if key in (glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN):
            s.gap = np.clip(s.gap+(2 if key == glfw.KEY_PAGE_UP else -2), .5, 80.)
        xy = s.tip[:2]+steps.get(key, (0., 0.))
        s.command(*xy, pump=not s.pump if key == glfw.KEY_S else s.pump)
    elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
        s.stop_time = None
        s.bleeding = not s.bleeding
    else:
        return
    print(f"吸口 {s.tip.round(1)} mm  间距 {s.gap:.1f} mm  "
          f"{'自动' if s.auto else '手动'}  吸引{'开' if s.pump else '关'}  "
          f"出血{'开' if s.bleeding else '关'}")


def interactive(s, args, capture):
    import glfw
    import mujoco as mj
    import mujoco.viewer
    keys = queue.SimpleQueue()
    print('方向键移动吸口，PageUp / PageDown 调整高度，S 开关吸引，A 自动或手动。')
    print('Enter 开关出血，空格暂停，Backspace 重置。橙色表示待机，青色表示吸引。')
    if s.episodes:
        print('Backspace 随机重置，R 重播当前种子。')
    camera = -1 if args.overview else 'abdomen'
    context = mj.Renderer(s.model, width=640, height=400) if capture.folder else nullcontext()
    with context as renderer, mj.viewer.launch_passive(
        s.model, s.data, show_left_ui=False, show_right_ui=False, key_callback=keys.put,
    ) as viewer:
        with viewer.lock():
            mj.mjv_defaultFreeCamera(s.model, viewer.cam)
            if not args.overview:
                viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = s.model.camera('abdomen').id
        paused, initial = False, True
        while viewer.is_running():
            begin = time.monotonic()
            with viewer.lock():
                while not keys.empty():
                    key = keys.get()
                    if key == glfw.KEY_SPACE:
                        paused = not paused
                    elif key == glfw.KEY_BACKSPACE or (key == glfw.KEY_R and s.episodes):
                        s.reset(seed=s.episodes.seed if key == glfw.KEY_R else None)
                        capture.episode += 1
                        initial = True
                    else:
                        handle_key(s, key)
                refresh = initial or not paused
                if refresh:
                    if not initial:
                        s.step(CONTROL_DT)
                    initial = False
                    if renderer is not None:
                        rgb = render_frame(s, renderer, camera)
                    else:
                        s.update_mesh()
                        rgb = None
                    capture.save(s, renderer, rgb)
            if refresh:
                viewer.update_mesh(s.mesh_id)
                viewer.update_texture(s.texture_id)
            if not args.no_hud:
                viewer.set_texts(labels(s, paused))
            viewer.sync()
            time.sleep(max(0., CONTROL_DT-(time.monotonic()-begin)))


def run(scene_type, name):
    parser = demo_parser(f'Surgical-RUA 吸引演示 · {name}', None)
    parser.set_defaults(seconds=8.)
    parser.add_argument('--randomize', action='store_true', help='启用随机出血，PBF 和 SPH 默认启用')
    parser.add_argument('--seed', type=int, help='首轮随机种子，后续每轮加 1')
    parser.add_argument('--volume', type=positive, help='指定每轮出血总量上限，单位 mL')
    parser.add_argument('--ramp', type=positive, help='从零到峰值的秒数，随机模式默认 1.6')
    parser.add_argument('--episodes', type=int, default=1, help='离线连续运行的轮数')
    parser.add_argument('--radius', type=positive, default=14., help='吸引半径，默认 14 mm')
    parser.add_argument('--flow', type=positive, help='最大吸引流量，随机模式默认 0.6 mL/s')
    parser.add_argument('--gap', type=positive, default=1.5, help='吸口与液面间距，默认 1.5 mm')
    parser.add_argument('--tip', nargs=2, type=float, metavar=('X', 'Y'), help='固定吸口平面坐标，mm')
    parser.add_argument('--manual', action='store_true', help='手动模式，初始出血开启，吸引关闭')
    parser.add_argument('--start', type=float, help='自动模式开始吸引的秒数，随机模式默认 4')
    parser.add_argument('--stop', type=positive, help='自动模式提前停止出血的秒数')
    parser.add_argument('--continuous', action='store_true', help='持续出血，忽略 --stop')
    parser.add_argument('--no-hud', action='store_true', help='隐藏预览统计')
    parser.add_argument('--headless', action='store_true', help='无窗口运行指定秒数，默认 8 秒')
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument('--record', type=Path, help='新建时间戳子目录，保存每帧图像、标签和 CSV')
    storage.add_argument('--csv', type=Path, help='仅保存每步指标到新 CSV 文件')
    args = parser.parse_args()
    if args.preview and args.preview.suffix.lower() not in {'.webp', '.png'}:
        parser.error('预览文件请使用 .webp 或 .png。')
    if args.seed is not None and args.seed < 0:
        parser.error('种子不能为负数。')
    if args.episodes < 1 or (args.episodes > 1 and not (args.headless or args.preview)):
        parser.error('--episodes 需要正整数，多轮运行请指定 --headless 或 --preview。')
    if args.start is not None and (args.start < 0 or not np.isfinite(args.start)):
        parser.error('开始时间应为非负有限数值。')
    for p in (args.source, args.tip):
        if p and not np.isfinite(p).all():
            parser.error('坐标应为有限数值。')
    headless = args.preview or args.headless
    os.environ['MUJOCO_GL'] = 'egl' if headless else 'glfw'
    try:
        options = {} if args.stop is None else {'stop': args.stop}
        s = scene_type(args.tissue, args.source, args.rate, radius=args.radius, flow=args.flow,
                       gap=args.gap, start=args.start,
                       manual=args.manual, tip=args.tip, continuous=args.continuous,
                       randomize=args.randomize or args.ramp is not None, seed=args.seed,
                       ramp=args.ramp or 1.6, volume=args.volume, **options)
        capture = Capture(s, args.record, args.csv)
        try:
            (offline if headless else interactive)(s, args, capture)
        finally:
            capture.close()
        s.report()
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
