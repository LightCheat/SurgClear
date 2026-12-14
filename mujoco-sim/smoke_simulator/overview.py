"""Global demonstration view. All annotations stay outside recorded RGB-D data."""
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

from .output import CJK, _font, with_panel
from .renderer import project


SIDE = 480
COLORS = ('#ffb359', '#57e2ce')
LABELS = ('电刀', '吸引器') if CJK.exists() else ('Cautery', 'Suction')
MUTED, WHITE = '#a5b8ca', '#f2f7fa'


def _labels(image, scene, eye):
    """Attach labels to the rendered handles in the current free camera."""
    if scene.piper:
        handles = np.array([scene.data.body(name).xpos for name in ('left_link3','right_link3')])
    else:
        handles = np.array([scene.data.geom(name).xpos for name in ('cautery_handle', 'suction_handle')])
    points, _ = project(eye, handles, *image.size)
    draw = ImageDraw.Draw(image)
    for i, (x, y, depth) in enumerate(points):
        y = image.height-y
        if not (eye.frustum_near < depth < eye.frustum_far and
                0 <= x < image.width and 0 <= y < image.height):
            continue
        color = COLORS[i]
        sign = -1 if i == np.argmin(points[:, 0]) else 1
        cx = np.clip(x+sign*101, 57, image.width-57)
        cy = (y+25 if y < image.height-50 else y-25) if scene.piper else (y-49 if y>76 else y+49)
        draw.line([(x,y), (x+sign*26,cy), (cx,cy)], fill='#142434', width=2)
        draw.ellipse((x-4,y-4,x+4,y+4), color, outline='#142434')
        draw.rounded_rectangle((cx-48,cy-17,cx+48,cy+17), radius=7, fill='#142434')
        label = LABELS[i]
        if scene.piper and CJK.exists():
            label = ('左臂 · 电刀','右臂 · 吸引')[i]
        draw.text((cx,cy), label, color, _font(16), anchor='mm')


def _plot(tracks, vertical):
    """Orthographic XY or XZ, same scale along both axes, grid every 10 mm."""
    w, h = 432, 260  # draw at double resolution
    lo = np.minimum(tracks.min(axis=(0, 1)), [-20., -35., -10.])
    hi = np.maximum(tracks.max(axis=(0, 1)), [60., 15., 45.])
    lo, hi = np.floor(lo/5)*5, np.ceil(hi/5)*5
    span = hi-lo
    scale = min((w-32)/span[0], (h-32)/max(span[1:]))
    origin = np.array([w/2,h/2])-(lo+hi)[[0,vertical]]*.5*[scale,-scale]
    chart = Image.new('RGB', (w,h), '#0e1a29')
    draw = ImageDraw.Draw(chart)
    for x in np.arange(origin[0] % (10*scale), w, 10*scale):
        draw.line((x,0,x,h), '#26384a', width=2)
    for y in np.arange(origin[1] % (10*scale), h, 10*scale):
        draw.line((0,y,w,y), '#26384a', width=2)
    draw.line((origin[0],0,origin[0],h), '#617587', width=2)
    draw.line((0,origin[1],w,origin[1]), '#617587', width=2)
    for i, color in enumerate(COLORS):
        path = tracks[:,i,:][:,[0,vertical]]*[scale,-scale]+origin
        draw.line(list(map(tuple, path)), color, width=5, joint='curve')
        x, y = path[0]
        draw.ellipse((x-6,y-6,x+6,y+6), '#0e1a29', color, width=3)
        x, y = path[-1]
        draw.ellipse((x-10,y-10,x+10,y+10), color, '#0e1a29', width=3)
    return chart.resize((w//2,h//2), Image.Resampling.LANCZOS)


class Overview:
    """Track the two real tips once per simulation frame, including for PNG exports."""

    def __init__(self, fps):
        self.trail = deque(maxlen=10*fps+1)

    def update(self, scene):
        time = scene.smoke.time
        if self.trail and time < self.trail[-1][0]:
            self.trail.clear()
        if self.trail and time == self.trail[-1][0]:
            self.trail.pop()
        self.trail.append((time, np.stack([scene.torch, scene.tip])-scene.anchor))

    def panel(self, detail):
        cn = CJK.exists()
        image = Image.new('RGB', (SIDE,600), '#172737')
        image.paste(Image.fromarray(detail).resize((SIDE,300), Image.Resampling.BILINEAR))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((14,13,112,44), 6, '#142434')
        draw.text((63,28), '术野近景' if cn else 'Close-up', WHITE, _font(16), anchor='mm')
        draw.text((17,322), '末端轨迹' if cn else 'Tip paths', WHITE, _font(17), anchor='lm')
        draw.text((SIDE-18,322), '最近 10 秒    /    每格 10 mm' if cn else 'Last 10 s    /    10 mm grid',
                  MUTED, _font(14), anchor='rm')
        tracks = np.array([sample for _,sample in self.trail])
        for axis, x, label in [(1,16,'XY'), (2,248,'XZ')]:
            image.paste(_plot(tracks, axis), (x,343))
            draw.text((x+9,356), label, WHITE, _font(13), anchor='lm')
        draw.text((17,495), '相对目标点  (mm)' if cn else 'From target (mm)',
                  MUTED, _font(14), anchor='lm')
        for x, axis in zip([238,339,451], 'XYZ'):
            draw.text((x,495), axis, MUTED, _font(14), anchor='rm')
        draw.line((16,512,SIDE-16,512), '#374658')
        for i, (name, color) in enumerate(zip(LABELS, COLORS)):
            y = 534+39*i
            draw.ellipse((19,y-5,29,y+5), color)
            draw.text((40,y), name, color, _font(17), anchor='lm')
            for x, value in zip([238,339,451], tracks[-1,i]):
                draw.text((x,y), f'{value:+.1f}', WHITE, _font(19), anchor='rm')
        return np.asarray(image)

    def frame(self, scene, cam, wide, hud, paused=False):
        """Render two views of a single state, uploading the liquid mesh only once."""
        detail = cam.observe(scene)['rgb'] if wide and hud else None
        obs = cam.observe(scene, wide=wide, upload=detail is None)
        rgb = obs['rgb']
        if not hud:
            return obs, rgb
        if wide:
            main = Image.fromarray(rgb)
            _labels(main, scene, cam.eye)
            rgb = np.hstack((np.asarray(main), self.panel(detail)))
        return obs, with_panel(rgb, scene, paused)
