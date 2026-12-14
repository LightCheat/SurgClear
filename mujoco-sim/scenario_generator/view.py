"""Calibrated top view with display-only event markers and a synchronous timeline."""

import numpy as np
from PIL import Image, ImageDraw

from smoke_simulator.output import CJK, _font
from smoke_simulator.renderer import Camera, project

from .generator import events

SIZE, PANEL = 600, 420
BLOOD, SMOKE = '#ff697a', '#55d9ec'
INK, DIM, WHITE = '#101d2b', '#a5b8cc', '#f3f7fa'
CN = CJK.exists()
KINDS = {'clean': '干净场景', 'blood': '出血场景', 'smoke': '烟雾场景', 'mixed': '混合场景'}
LEVELS = {'easy': '简单', 'medium': '中等', 'hard': '困难'}


def order(scene):
    return sorted(events(scene.config), key=lambda e: e['start_time'])


def label(event):
    return ('B' if event['id'].startswith('blood') else 'S') + event['id'][-1]


def active(e, t):
    return e['start_time'] <= t < e['start_time'] + e['duration']


def timeline(s, selected=None):
    im = Image.new('RGB', (PANEL, SIZE), INK)
    d = ImageDraw.Draw(im)
    meta = s.config['scenario']
    t = round(s.film.time, 6)
    kind = KINDS[meta['type']] if CN else meta['type'].upper()
    level = LEVELS[meta['difficulty']] if CN else meta['difficulty']
    d.text((20, 24), f'{kind}   /   {level}', WHITE, _font(18), anchor='lm')
    d.text((400, 24), f'#{s.seed}', DIM, _font(14), anchor='rm')
    d.text((20, 61), f'{t:05.2f}  /  {s.duration:g} s', WHITE, _font(20), anchor='lm')
    d.text((400, 61), '事件时间表' if CN else 'Event schedule', DIM, _font(15), anchor='rm')
    d.line((20, 87, 400, 87), '#405267', 4)
    d.line((20, 87, 20 + 380 * t / s.duration, 87), '#5de3be', 4)
    for i, e in enumerate(order(s)):
        y = 101 + i * 62
        c = BLOOD if 'rate' in e else SMOKE
        if e['id'] == selected or active(e, t):
            d.rounded_rectangle(
                (9, y, 410, y + 59), 6, '#21394e', outline=c if e['id'] == selected else None
            )
        d.text((20, y + 15), label(e), c, _font(16), anchor='lm')
        if 'rate' in e:
            desc = f"{e['rate']:.3f} mL/s"
        else:
            desc = f"{e['mode']}  {e['power'] * e['emission_rate']:.2f} U/s"
        d.text((59, y + 15), e['organ'], WHITE, _font(14), anchor='lm')
        d.text((398, y + 15), desc, WHITE, _font(14), anchor='rm')
        start, end = e['start_time'], e['start_time'] + e['duration']
        d.text((20, y + 40), f'{start:.2f} – {end:.2f} s', DIM, _font(13), anchor='lm')
        a, b = 154, 397
        scale = (b - a) / s.duration
        d.line((a, y + 40, b, y + 40), '#395369', 5)
        d.line((a + scale * start, y + 40, a + scale * end, y + 40), c, 6)
        d.line((a + scale * t, y + 32, a + scale * t, y + 48), WHITE, 2)
    if not order(s):
        d.text((210, 240), '本轮无出血或烟雾事件' if CN else 'No events', DIM, _font(17), anchor='mm')
    d.line((20, 484, 400, 484), '#405267')
    stats = [
        ('场内血量', 'Blood', s.film.volume_ml, 'mL', BLOOD),
        ('场内烟量', 'Smoke', s.smoke.mass, 'U', SMOKE),
        ('已吸血液', 'Removed', s.film.sucked_ml, 'mL', WHITE),
        ('已吸烟雾', 'Removed', s.smoke.removed, 'U', WHITE),
    ]
    for i, (cn, en, val, unit, c) in enumerate(stats):
        x, y = 20 + 198 * (i % 2), 517 + 48 * (i // 2)
        d.text((x, y), cn if CN else en, DIM, _font(14), anchor='lm')
        d.text((x + 180, y), f'{val:.3f} {unit}', c, _font(16), anchor='rm')
    return im


class View:
    def __init__(self, scene, *, export=False):
        import mujoco as mj

        self.wide = bool(scene.piper)
        self.width = 960 if self.wide and export else SIZE
        self.context = mj.GLContext(self.width, SIZE)
        self.context.make_current()
        self.cam = Camera(scene, self.width, SIZE, True)

    def draw(self, scene, selected=None, markers=True):
        self.context.make_current()
        picture = Image.fromarray(self.cam.observe(scene, wide=self.wide)['rgb'])
        if self.wide:
            d = ImageDraw.Draw(picture)
            d.text((18,24),'PiPER    /    '+('双臂工作站' if CN else 'Dual arms'),INK,_font(17),anchor='lm')
        elif markers:
            d = ImageDraw.Draw(picture)
            for e in events(scene.config):
                p = np.array(e['position'])[None, :]
                ((x, y, _),) = project(self.cam.eye, p, SIZE, SIZE)[0]
                y = SIZE - y
                c = BLOOD if 'rate' in e else SMOKE
                if active(e, round(scene.film.time, 6)) or selected == e['id']:
                    d.ellipse((x - 11, y - 11, x + 11, y + 11), outline=WHITE, width=2)
                sign = -1 if 'rate' in e else 1
                cx, cy = np.clip(x + sign * 23, 18, SIZE - 18), np.clip(y - 23, 14, SIZE - 14)
                d.line((x, y, cx, cy), c, 2)
                d.ellipse((x - 5, y - 5, x + 5, y + 5), c, INK, 2)
                d.rounded_rectangle((cx - 15, cy - 11, cx + 15, cy + 11), 5, INK, outline=c)
                d.text((cx, cy), label(e), c, _font(13), anchor='mm')
        image = Image.new('RGB', (self.width + PANEL, SIZE))
        image.paste(picture)
        image.paste(timeline(scene, selected), (self.width, 0))
        return image

    def pick(self, scene, x, y):
        cam = self.cam.eye
        focal = SIZE * cam.frustum_near / (cam.frustum_top - cam.frustum_bottom)
        ray = (
            cam.forward
            + (x - SIZE / 2) * np.cross(cam.forward, cam.up) / focal
            + (SIZE / 2 - y) * cam.up / focal
        )
        return scene.surface.pick(cam.pos, ray / np.linalg.norm(ray))

    def close(self):
        self.context.make_current()
        self.cam.close()
        self.context.free()
