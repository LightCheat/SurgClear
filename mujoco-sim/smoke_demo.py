"""Interactive smoke/suction demo, also usable for offline rollouts and RGB-D data."""
import argparse
from pathlib import Path
import time
import zipfile

import numpy as np

from bleeding_demo import positive
from simulate import preview_path
from smoke_simulator.output import BAR_HEIGHT, SmokeCapture, export
from smoke_simulator.overview import Overview, SIDE
from smoke_simulator.renderer import Camera, configure_gl
from smoke_simulator.scene import SmokeScene


WIDTH, HEIGHT, FPS = 960, 600, 20


def parameters():
    p = argparse.ArgumentParser(description='Surgical-RUA · 组织接触产烟、蒸汽及三维吸引演示')
    p.add_argument('--tissue', type=Path, help='TissueLab 历史目录、导出目录、XML 或 ZIP')
    p.add_argument('--kind', choices=['cut', 'coag', 'steam'], default='cut', help='切割、凝血或血液受热')
    p.add_argument('--blood', action='store_true', help='同时启用液膜出血，steam 自动启用')
    p.add_argument('--source', nargs=2, type=float, metavar=('X', 'Y'), help='电刀接触区域中心，mm')
    p.add_argument('--extra-source', action='append', nargs=2, type=float, default=[],
                   metavar=('X','Y'), help='附加固定烟源，可重复指定')
    p.add_argument('--fixed', action='store_true', help='保持电刀水平位置固定')
    p.add_argument('--seed', type=int, help='指定初始种子，默认随机')
    p.add_argument('--rate', type=positive, help='切割基准烟量 U/s，默认按种子随机')
    p.add_argument('--wind', nargs=2, type=float, metavar=('VX','VY'), help='水平气流，mm/s')
    p.add_argument('--intensity', type=positive, default=1., help='光学厚度倍率')
    p.add_argument('--manual', action='store_true', help='不自动吸引，手动开关电刀')
    p.add_argument('--tip', nargs=2, type=float, metavar=('X','Y'), help='指定吸口的水平目标，mm')
    p.add_argument('--gap', type=positive, default=37., help='吸口距离组织的高度，mm')
    p.add_argument('--reach', type=positive, default=68., help='吸引距离，mm')
    p.add_argument('--angle', type=positive, default=54., help='吸引锥半角，度')
    p.add_argument('--start', type=float, default=3.4, help='自动吸引开始时间，s')
    p.add_argument('--end', type=positive, default=6.4, help='自动加热结束时间，s')
    p.add_argument('--overhead', action='store_true', help='使用原腹部俯视相机')
    p.add_argument('--piper', action='store_true', help='由两台 PiPER 持械，启动时显示全景')
    p.add_argument('--arm-view', type=int, choices=(1,2,3), help='PiPER 视角 1 全景、2 双腕、3 立柱')
    p.add_argument('--global', dest='wide', action='store_true', help='全景、同步术野近景和器械末端轨迹')
    p.add_argument('--no-hud', action='store_true', help='只显示主相机，隐藏标注、轨迹和统计')
    p.add_argument('--headless', action='store_true', help='无窗口运行，默认不渲染')
    p.add_argument('--preview', type=Path, help='导出 MP4、WebP 或 PNG 后退出')
    p.add_argument('--seconds', type=positive, default=10., help='离线单轮时长，s')
    p.add_argument('--episodes', type=int, default=1, help='离线连续运行轮数')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--record', type=Path, help='在目录中新建时间戳子目录，保存每帧数据与 CSV')
    group.add_argument('--csv', type=Path, help='只保存逐步指标到新文件')
    args = p.parse_args()
    if args.arm_view:
        args.piper = True
    if args.piper and not args.overhead:
        args.wide = True
    if args.piper and args.tissue is None:
        folders = sorted((Path(__file__).resolve().parents[1]/'TissueLab/asset').glob('*/mujoco/scene.xml'))
        if folders:
            args.tissue = folders[-1].parent.parent
    if args.tissue is None:
        p.error('请使用 --tissue 指定已导出的组织模型。')
    if args.preview and args.preview.suffix.lower() not in ('.png','.webp','.mp4'):
        p.error('预览扩展名须为 .mp4、.webp 或 .png。')
    if not 0 < args.angle < 90 or not 0 <= args.start < np.inf or args.end <= .4:
        p.error('半角应在 0 和 90 度之间，吸引开始时间须非负，加热结束时间应大于 0.4 秒。')
    if args.seed is not None and args.seed < 0:
        p.error('种子应为非负整数。')
    for xy in [args.wind, args.source, args.tip, *args.extra_source]:
        if xy is not None and not np.isfinite(xy).all():
            p.error('坐标和气流应为有限数值。')
    if args.episodes < 1 or (args.episodes > 1 and not (args.headless or args.preview)):
        p.error('轮数应为正数。多轮请使用 --headless 或 --preview。')
    return p, args


def offline(s, args, capture):
    import mujoco as mj
    gl = cam = None
    if args.preview or args.record:
        gl = mj.GLContext(WIDTH, HEIGHT)
        gl.make_current()
    try:
        if gl:
            cam = Camera(s, WIDTH, HEIGHT, args.overhead)

        def frames():
            count = int(np.ceil(args.seconds*FPS))
            for episode in range(args.episodes):
                display = Overview(FPS)
                if episode:
                    capture.log.episode += 1
                    s.reset()
                    if cam:
                        cam.reset(s, args.overhead)
                for step in range(count+1):
                    if step:
                        s.step(min(args.seconds, step/FPS)-s.elapsed)
                    preview = args.preview and (args.preview.suffix.lower() != '.png' or step == count)
                    obs = None
                    if args.wide and args.preview and not args.no_hud:
                        display.update(s)
                    if preview or args.record:
                        obs, image = display.frame(s, cam, args.wide, preview and not args.no_hud)
                    capture.save(s, obs)
                    if preview:
                        yield image
                s.report()

        if args.preview:
            path = preview_path(args.preview, 'piper' if args.piper else 'smoke')
            export(frames(), path, FPS)
            print(f'已保存 {path}')
        else:
            for _ in frames():
                pass
    finally:
        if cam:
            cam.close()
        if gl:
            gl.free()


def control(s, key):
    import glfw as g
    arrows = {g.KEY_LEFT: (-4,0,0), g.KEY_RIGHT: (4,0,0), g.KEY_UP: (0,4,0),
              g.KEY_DOWN: (0,-4,0), g.KEY_PAGE_UP: (0,0,4), g.KEY_PAGE_DOWN: (0,0,-4)}
    move = {g.KEY_I: (0,2), g.KEY_K: (0,-2), g.KEY_J: (-2,0), g.KEY_L: (2,0)}
    if key in arrows or key == g.KEY_S:
        tip = s.tip+arrows.get(key, (0,0,0))
        try:
            s.command(*tip, pump=not s.pump if key == g.KEY_S else s.pump)
        except ValueError as e:
            print(e)
    elif key == g.KEY_A:
        s.auto = not s.auto
        s.fixed_z = None if s.auto else s.tip[2]
    elif key in move or key in (g.KEY_ENTER, g.KEY_U):
        p = s.contact[:2]+move.get(key, (0,0))
        lifted = (0. if s.lift > 0 else 12.) if key == g.KEY_U else s.lift
        try:
            s.command_cautery(*p, lift=lifted, powered=not s.heating if key == g.KEY_ENTER else s.heating)
        except ValueError as e:
            print(e)
    elif key == g.KEY_B and s.with_blood:
        s.bleeding = not s.bleeding


def interactive(s, args, capture):
    import glfw as g
    import mujoco as mj
    from OpenGL import GL as gl

    if not g.init():
        raise RuntimeError('窗口初始化失败，可使用 --preview 导出动画。')
    height = HEIGHT if args.no_hud else HEIGHT+BAR_HEIGHT
    wide = args.wide
    width = WIDTH+SIDE if wide and not args.no_hud else WIDTH
    display = Overview(FPS)
    g.window_hint(g.RESIZABLE, False)
    window = g.create_window(width, height, 'Surgical-RUA  /  Surgical smoke', None, None)
    if not window:
        g.terminate()
        raise RuntimeError('无法创建 GLFW 窗口。')
    g.make_context_current(window)
    cam = None
    try:
        cam = Camera(s, WIDTH, HEIGHT, args.overhead)
        paused, initial = False, True
        cursor = g.get_cursor_pos(window)

        def on_key(win, key, scan, action, mods):
            nonlocal paused, initial, wide, width
            repeating = (g.KEY_LEFT,g.KEY_RIGHT,g.KEY_UP,g.KEY_DOWN,g.KEY_PAGE_UP,g.KEY_PAGE_DOWN,
                         g.KEY_I,g.KEY_J,g.KEY_K,g.KEY_L)
            if action != g.PRESS and not (action == g.REPEAT and key in repeating):
                return
            if key == g.KEY_ESCAPE:
                g.set_window_should_close(win, True)
            elif key == g.KEY_SPACE:
                paused = not paused
            elif key in (g.KEY_R, g.KEY_BACKSPACE):
                s.reset(seed=s.episodes.seed if key == g.KEY_R else None)
                initial = True
                capture.log.episode += 1
                cam.reset(s, args.overhead)
                display.trail.clear()
            elif key == g.KEY_G:
                wide = not wide
                width = WIDTH+SIDE if wide and not args.no_hud else WIDTH
                g.set_window_size(win, width, height)
            elif key == g.KEY_HOME:
                cam.reset(s, args.overhead)
            elif s.piper and key in (g.KEY_1, g.KEY_2, g.KEY_3):
                s.arm_view = key-g.KEY_0
                cam.home(s)
                if not wide:
                    wide = True
                    width = WIDTH if args.no_hud else WIDTH+SIDE
                    g.set_window_size(win, width, height)
            elif key == g.KEY_V:
                cam.set_detail(s, not cam.overhead)
            else:
                control(s, key)

        def mouse(win, x, y):
            nonlocal cursor
            dx, dy = x-cursor[0], y-cursor[1]
            cursor = (x, y)
            if g.get_mouse_button(win, g.MOUSE_BUTTON_LEFT):
                motion = mj.mjtMouse.mjMOUSE_ROTATE_H
            elif g.get_mouse_button(win, g.MOUSE_BUTTON_RIGHT):
                motion = mj.mjtMouse.mjMOUSE_MOVE_V
            else:
                return
            if x < WIDTH and y < HEIGHT and (wide or not cam.overhead):
                mj.mjv_moveCamera(s.model, motion, dx/HEIGHT, dy/HEIGHT, cam.view,
                                  cam.wide if wide else cam.camera)

        def scroll(win, x, y):
            if wide or not cam.overhead:
                mj.mjv_moveCamera(s.model, mj.mjtMouse.mjMOUSE_ZOOM, 0, -.05*y, cam.view,
                                  cam.wide if wide else cam.camera)

        g.set_key_callback(window, on_key)
        g.set_cursor_pos_callback(window, mouse)
        g.set_scroll_callback(window, scroll)
        print('S 开关吸引，A 自动或手动，方向键和 PageUp / PageDown 移动吸口。')
        print('Enter 开关加热，U 抬起或落下电刀，I/J/K/L 移动电刀。')
        print('G 开关全景，V 切换术野视角，Home 恢复相机。左键旋转、右键平移、滚轮缩放。')
        if s.piper:
            print('PiPER 双臂   1 手术台全景   2 双腕近景   3 铝型材立柱')
        print('空格暂停，Backspace 换种子，R 重播，Esc 退出。')
        while not g.window_should_close(window):
            t = time.monotonic()
            g.poll_events()
            if not paused and not initial:
                s.step(1/FPS)
            display.update(s)
            obs, image = display.frame(s, cam, wide, not args.no_hud, paused)
            if initial or not paused:
                capture.save(s, obs)
            initial = False
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, cam.ctx)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
            gl.glDrawBuffer(gl.GL_BACK)
            gl.glReadBuffer(gl.GL_BACK)
            gl.glViewport(0, 0, width, height)
            gl.glDisable(gl.GL_DEPTH_TEST)
            gl.glDisable(gl.GL_SCISSOR_TEST)
            gl.glDisable(gl.GL_BLEND)
            gl.glWindowPos2i(0, 0)
            gl.glDrawPixels(width, height, gl.GL_RGB, gl.GL_UNSIGNED_BYTE,
                            np.ascontiguousarray(image[::-1]))
            g.swap_buffers(window)
            time.sleep(max(0., 1/FPS-(time.monotonic()-t)))
        s.report()
    finally:
        if cam:
            cam.close()
        g.destroy_window(window)
        g.terminate()


def main():
    parser, args = parameters()
    headless = bool(args.headless or args.preview)
    if args.record or args.preview or not headless:
        configure_gl(headless)
    try:
        s = SmokeScene(args.tissue, seed=args.seed, source=args.source, kind=args.kind,
                       rate=args.rate, wind=args.wind, fixed=args.fixed, extra=args.extra_source,
                       manual=args.manual, blood=args.blood, start=args.start, end=args.end,
                       reach=args.reach, angle=args.angle, intensity=args.intensity,
                       gap=args.gap, tip=args.tip, piper=args.piper)
        s.arm_view = args.arm_view or 1
        capture = SmokeCapture(s, args.record, args.csv)
        try:
            (offline if headless else interactive)(s, args, capture)
        finally:
            capture.close()
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as e:
        parser.error(str(e))


if __name__ == '__main__':
    main()
