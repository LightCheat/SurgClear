"""Synchronized camera observations, simulation labels and action logs."""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from bleeding import NAME


def labels(scene, paused=False):
    import mujoco as mj
    m = scene.metrics
    mode = 'AUTO' if scene.auto else 'MANUAL'
    name = getattr(scene, 'label', 'GRID' if scene.__class__.__name__ == 'GridScene' else 'VIRTUAL')
    def switch(on):
        return 'ON' if on else 'OFF'

    status = 'PAUSED' if paused else f"{m['time_s']:.2f} s"
    text = [
        (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
         f"{name}   {mode}\nSource\nSuction",
         f"{status}\n{switch(scene.bleeding)}\n{switch(scene.pump)}"),
        (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
         'Emitted\nRemoved\nRemaining',
         f"{m['emitted_ml']:.3f} mL\n{m['suction_ml']:.3f} mL\n{m['remaining_ml']:.3f} mL"),
        (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMRIGHT,
         'Last step\nReturn', f"{m['suction_step_ml']:.4f} mL\n{m['total_reward']:+.3f}"),
    ]
    if scene.episodes:
        e = scene.episodes
        limit = 'OPEN' if e.limit is None else f'{e.limit:.3f} mL'
        text.append((mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPRIGHT,
                     'Seed\nRate\nTarget',
                     f"{e.seed}\n{m['rate_ml_s']:.3f} mL/s\n{limit}"))
    return text


def render_hud(renderer, scene):
    """Overlay metrics only on the preview, never on training RGB frames."""
    import mujoco as mj
    context = renderer._mjr_context
    rect = mj.MjrRect(0, 0, renderer.width, renderer.height)
    for font, pos, key, value in labels(scene):
        mj.mjr_overlay(font, pos, rect, key, value, context)
    image = np.empty((renderer.height, renderer.width, 3), np.uint8)
    mj.mjr_readPixels(image, None, rect, context)
    return image[::-1].copy()


class Capture:
    def __init__(self, scene, root=None, csv_path=None):
        self.index = 0
        self.episode = 0
        self.folder = None
        self.file = None
        if root is not None:
            tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            self.folder = Path(root)/f'{scene.__class__.__name__}_{tag}'
            self.folder.mkdir(mode=0o700, parents=True)
            csv_path = self.folder/'steps.csv'
            surface = scene.film.grid_data()
            if scene.episodes:
                del surface['source_mm']  # the source can change on every reset
                surface['tissue_geom_id'] = scene.tissue_hits
            else:
                surface['bleed_ml_s'] = scene.rate
            np.savez_compressed(self.folder/'surface.npz', **surface,
                                world_offset_mm=scene.origin, radius_mm=scene.radius,
                                flow_ml_s=scene.flow)
            print(f'采集目录 {self.folder}')
        if csv_path is not None:
            Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            self.file = Path(csv_path).open('x', newline='', encoding='utf-8')
            self.writer = csv.DictWriter(self.file, fieldnames=['frame', 'episode', *scene.metrics])
            self.writer.writeheader()

    def save(self, scene, renderer=None, rgb=None):
        if self.folder:
            import mujoco as mj
            episode = {}
            if scene.episodes:
                f = scene.film
                episode = dict(source_mm=np.r_[f.source_xy, f.source_z],
                               source_geom_id=scene.episodes.geom_id, episode=self.episode)
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            mask = ((seg[:, :, 0] == scene.model.geom(NAME).id)
                    & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM))
            np.savez_compressed(self.folder/f'{self.index:06d}.npz', rgb=rgb, depth_m=depth,
                                blood_mask=mask, tip_world_m=scene.data.mocap_pos[scene.tool_id],
                                time_s=scene.film.time, **episode, **scene.film.snapshot())
        if self.file:
            self.writer.writerow(dict(frame=self.index, episode=self.episode, **scene.metrics))
            self.file.flush()
        self.index += 1

    def close(self):
        if self.file:
            self.file.close()
