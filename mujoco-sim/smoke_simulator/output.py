"""Data acquisition and a separate display strip for the smoke demo."""
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from suction_capture import Capture


class SmokeCapture:
    def __init__(self, s, root, csv_path):
        self.folder = None
        if root:
            name = datetime.now().strftime('Smoke_%Y%m%d_%H%M%S_%f')
            self.folder = Path(root)/name
            self.folder.mkdir(mode=0o700, parents=True)
            print(f'采集目录 {self.folder}')
            csv_path = self.folder/'steps.csv'
            np.savez_compressed(self.folder/'surface.npz', bed_mm=s.film.bed,
                                axis_mm=s.film.axis, tissue_geom_id=s.tissue_hits,
                                world_offset_mm=s.origin, cone_half_angle_deg=s.angle,
                                range_mm=s.reach, mouth_mm=s.smoke.mouth)
        self.log = Capture(s, csv_path=csv_path)

    def save(self, s, observation):
        if self.folder:
            np.savez_compressed(self.folder/f'{self.log.index:06d}.npz', **observation,
                                **s.smoke.snapshot(), **s.film.snapshot(),
                                episode=self.log.episode, time_s=s.smoke.time, seed=s.episodes.seed,
                                tip_world_m=s.data.site('suction_tip').xpos,
                                nozzle_quat=s.data.body('suction_tool').xquat,
                                cautery_world_m=s.data.site('electrode').xpos,
                                **(dict(piper_qpos=s.data.qpos, piper_ctrl=s.data.ctrl) if s.piper else {}),
                                target_mm=s.anchor, emitters_mm=[e.position for e in s.emitters],
                                source_on=[e.enabled for e in s.emitters])
        self.log.save(s)

    def close(self):
        self.log.close()


BAR_HEIGHT = 104
CJK = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc')


@lru_cache(maxsize=8)
def _font(size):
    if CJK.exists():
        return ImageFont.truetype(str(CJK), size, index=2)
    return ImageFont.truetype('DejaVuSans.ttf', size)


def with_panel(rgb, s, paused=False):
    """Append the telemetry panel below the viewport. Raw observations stay unchanged."""
    width = rgb.shape[1]
    bar = Image.new('RGB', (width, BAR_HEIGHT), '#101c29')
    draw = ImageDraw.Draw(bar)
    teal, white, mute = '#57e2ce', '#f2f7fa', '#a5b8ca'
    cn = CJK.exists()
    kind = {'cut': '切割烟雾', 'coag': '凝血烟雾', 'steam': '血液蒸汽'}[s.kind] if cn else s.kind.upper()
    phase = ('暂停' if cn else 'PAUSE') if paused else ('自动' if cn else 'AUTO') if s.auto else ('手动' if cn else 'MANUAL')
    draw.text((22, 10), f'{kind}   /   {phase}', white, font=_font(17))
    draw.text((22, 42), f'{s.smoke.time:05.2f} s    #{s.episodes.seed}', mute, font=_font(14))
    for x, on, name in [(22, s.emitters[0].enabled, '产烟' if cn else 'HEAT'),
                        (108, s.pump, '吸引' if cn else 'PUMP')]:
        color = (teal if s.pump and x == 108 else '#ffb359') if on else '#53677b'
        draw.ellipse((x, 78, x+8, 86), fill=color)
        draw.text((x+14, 70), name, white if on else mute, font=_font(14))
    draw.line((212, 16, 212, 87), '#374658')
    draw.text((236, 10), '目标可见度' if cn else 'Visibility', mute, font=_font(15))
    draw.text((236, 32), f'{s.visibility:.0%}', teal, font=_font(26))
    draw.rounded_rectangle((236, 78, 387, 83), radius=2, fill='#35495b')
    draw.rounded_rectangle((236, 78, 236+151*s.visibility, 83), radius=2, fill=teal)
    titles = ('累计产烟','吸引清除','自然消散','场内剩余') if cn else ('Generated','Suction','Dissipated','Remaining')
    for i, value in enumerate((s.smoke.generated, s.smoke.removed, s.smoke.expired, s.smoke.mass)):
        x = 411 + int(i*(width-411)/4)
        draw.line((x, 16, x, 87), '#374658')
        draw.text((x+19, 10), titles[i], mute, font=_font(15))
        draw.text((x+19, 38), f'{value:.2f}', teal if i == 1 else white, font=_font(25))
        draw.text((x+19, 72), 'U', mute, font=_font(12))
    return np.vstack((rgb, np.asarray(bar)))


def export(frames, path, fps):
    first = next(frames)
    if path.suffix.lower() == '.png':
        for image in frames:
            first = image
        Image.fromarray(first).save(path)
    elif path.suffix.lower() == '.webp':
        Image.fromarray(first).save(path, save_all=True, loop=0, quality=88, method=3,
                                    duration=round(1000/fps),
                                    append_images=(Image.fromarray(frame) for frame in frames))
    else:
        try:
            from imageio_ffmpeg import write_frames
        except ImportError as exc:
            raise ValueError('MP4 需要 imageio-ffmpeg。可用 surgclear 环境，或改为 .webp。') from exc
        writer = write_frames(str(path), first.shape[1::-1], fps=fps, codec='libx264',
                              macro_block_size=2, quality=8, output_params=['-movflags', '+faststart'])
        writer.send(None)
        try:
            writer.send(first)
            for frame in frames:
                writer.send(frame)
        finally:
            writer.close()
