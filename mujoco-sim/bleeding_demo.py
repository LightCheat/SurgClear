"""Shared MuJoCo setup, controls and preview rendering for bleeding demos."""
import argparse
import os
from pathlib import Path
import queue
import time
import zipfile

import numpy as np

from simulate import preview_path, table_spec


GRID = 181


def sample_surface(model, data, axis, source):
    """Sample only the first visible surface along gravity. +x points to feet."""
    import mujoco as mj

    center = data.site('table_center').xpos
    bed = np.empty((GRID, GRID))
    hit = np.empty(1, dtype=np.int32)
    tissue = np.full(bed.shape, -1, dtype=np.int32)
    organ = model.body('tissuelab').id
    start = center + [0., 0., .30]
    down = np.array([0., 0., -1.])
    groups = np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8)
    for row, y in enumerate(axis):
        start[1] = center[1]+y
        for col, x in enumerate(axis):
            start[0] = center[0]+x
            distance = mj.mj_ray(model, data, start, down, groups, True, -1, hit)
            if distance < 0:
                raise ValueError('腹腔表面采样失败，请检查组织与内壁。')
            bed[row, col] = (start[2]-distance)*1000
            if (model.geom_bodyid[hit[0]] == organ and
                    model.geom_type[hit[0]] == mj.mjtGeom.mjGEOM_MESH):
                tissue[row, col] = hit[0]
    if not (tissue >= 0).any():
        raise ValueError('没有可见的组织表面。')
    if source is None:
        pos = np.unravel_index(np.where(tissue >= 0, bed, -np.inf).argmax(), bed.shape)
    else:
        pos = tuple(np.argmin(abs(axis*1000-v)) for v in reversed(source))
        if max(abs(v) for v in source) > axis[-1]*1000 or tissue[pos] < 0:
            raise ValueError('出血点未落在可见组织上。坐标单位为毫米，可省略 --source 自动选择。')
    return bed, pos, tissue


class DemoScene:
    """Shared stationary anatomy, camera and simulation clock for both effects."""

    mesh_id = None
    texture_id = None

    def __init__(self, tissue, source=None, rate=.85):
        import mujoco as mj
        from mannequin import DECK

        spec = table_spec(Path(tissue))
        half = spec.geom('insert_floor').size[0]
        self.axis = np.linspace(-half, half, GRID, endpoint=False)+half/GRID
        self.rate = rate
        self.add_effect(spec)
        model = self.model = spec.compile()
        data = self.data = mj.MjData(model)
        model.light_castshadow[:] = 0
        model.vis.headlight.diffuse[:] = [.20, .20, .20]
        mj.mj_forward(model, data)
        bed, pos, self.tissue_hits = sample_surface(model, data, self.axis, source)
        if not getattr(self, 'randomize', False):
            print(f'出血点 x={self.axis[pos[1]]*1000:.1f} mm，y={self.axis[pos[0]]*1000:.1f} mm')
        self.rim = data.site('table_center').xpos[2]*1000+DECK
        self.elapsed = 0.
        self.bleeding = True
        self.setup(bed, pos)

    def reset(self):
        import mujoco as mj
        mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.elapsed = 0.
        self.bleeding = True
        self.clear_effect()

    def step(self, dt):
        self.elapsed += dt
        step = self.model.opt.timestep
        n = round((self.elapsed-self.data.time)/step)
        if n > 0:
            self.advance(n)


def render_frame(scene, renderer, camera='abdomen'):
    """Upload the changing film into this offscreen context before rendering."""
    import mujoco as mj

    if scene.mesh_id is not None:
        scene.update_mesh()
        # Renderer has no public update_mesh method, unlike the passive viewer.
        if renderer._gl_context is not None:
            renderer._gl_context.make_current()
        mj.mjr_uploadMesh(scene.model, renderer._mjr_context, scene.mesh_id)
        if scene.texture_id is not None:
            mj.mjr_uploadTexture(scene.model, renderer._mjr_context, scene.texture_id)
    renderer.update_scene(scene.data, camera=camera)
    return renderer.render()


def preview(scene, path, seconds, overview):
    import mujoco as mj
    from PIL import Image

    animated = path.suffix.lower() == '.webp'
    width, height = (960, 600) if animated else (1280, 800)
    camera = -1 if overview else 'abdomen'
    with mj.Renderer(scene.model, height=height, width=width) as renderer:
        if animated:
            count = max(1, round(seconds*10))

            def frames():
                for _ in range(count):
                    scene.step(seconds/count)
                    yield Image.fromarray(render_frame(scene, renderer, camera))

            first = Image.fromarray(render_frame(scene, renderer, camera))
            first.save(path, save_all=True, append_images=frames(), loop=0,
                       duration=max(1, round(1000*seconds/count)), quality=88)
        else:
            scene.step(seconds)
            Image.fromarray(render_frame(scene, renderer, camera)).save(path)
    scene.report()
    print(f'已保存 {path}')


def interactive(scene, overview):
    import glfw
    import mujoco as mj
    import mujoco.viewer

    keys = queue.SimpleQueue()
    print('Enter 开关出血，空格暂停或继续，Backspace 重置，Esc 切换自由视角。')
    with mj.viewer.launch_passive(
        scene.model, scene.data, show_left_ui=False, show_right_ui=False,
        key_callback=keys.put,
    ) as viewer:
        with viewer.lock():
            mj.mjv_defaultFreeCamera(scene.model, viewer.cam)
            if not overview:
                viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = scene.model.camera('abdomen').id
        paused = False
        last = time.monotonic()
        while viewer.is_running():
            now = time.monotonic()
            dt = min(now-last, .1)
            last = now
            refresh = False
            with viewer.lock():
                while not keys.empty():
                    key = keys.get()
                    if key == glfw.KEY_SPACE:
                        paused = not paused
                        print('已暂停' if paused else '继续仿真')
                    elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                        scene.bleeding = not scene.bleeding
                        print('开始出血' if scene.bleeding else '停止出血，已有液体继续流动')
                    elif key == glfw.KEY_BACKSPACE:
                        scene.reset()
                        refresh = True
                    else:
                        continue
                    scene.report()
                if not paused:
                    scene.step(dt)
                    if scene.mesh_id is not None:
                        scene.update_mesh()
                    refresh = True
            if refresh and scene.mesh_id is not None:
                viewer.update_mesh(scene.mesh_id)
            viewer.sync()
            time.sleep(max(0., 1/30-(time.monotonic()-now)))
    scene.report()


def positive(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('请指定大于零的有限数值。')
    return value


def demo_parser(description, default_rate):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--tissue', type=Path, required=True, metavar='PATH',
                        help='TissueLab 导出的 scene.xml、目录、历史目录或 ZIP')
    parser.add_argument('--source', nargs=2, type=float, metavar=('X', 'Y'),
                        help='相对开口中心的毫米坐标，随机模式默认从可见组织表面采样，其余模式默认取最高点')
    parser.add_argument('--rate', type=positive, default=default_rate,
                        help=('出血峰值流量，随机模式默认 0.12～0.22 mL/s'
                              if default_rate is None else '出血速率，默认 %(default)s mL/s'))
    parser.add_argument('--overview', action='store_true', help='从手术台全景开始')
    parser.add_argument('--preview', type=Path, help='离线保存 PNG 单帧或 WebP 动画后退出')
    parser.add_argument('--seconds', type=positive, default=6, help='离线模拟时长，默认 %(default)s 秒')
    return parser


def run_demo(parser, scene_class, *options):
    args = parser.parse_args()
    if args.preview and args.preview.suffix.lower() not in ('.png', '.webp'):
        parser.error('预览文件扩展名应为 .png 或 .webp。')
    if args.source and not np.isfinite(args.source).all():
        parser.error('出血点坐标应为有限数值。')
    os.environ['MUJOCO_GL'] = 'egl' if args.preview else 'glfw'
    try:
        extra = {key: getattr(args, key) for key in options}
        scene = scene_class(args.tissue, args.source, args.rate, **extra)
        if args.preview:
            preview(scene, preview_path(args.preview, 'bleeding'), args.seconds, args.overview)
        else:
            interactive(scene, args.overview)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
