"""MuJoCo integration. Generation and replay share the same event scheduler."""

import secrets
from copy import deepcopy

import numpy as np

from bleeding_demo import DemoScene
from smoke_simulator.particles import Emitter, Smoke
from smoke_simulator.scene import SmokeScene
from suction_scene import SuctionScene

from .event_scheduler import Schedule, cumulative
from .generator import Options, generate, validate
from .surface_sampler import SurfaceSampler


class ScenarioScene(SmokeScene):
    def __init__(self, tissue, *, seed=None, options=None, config=None, piper=False):
        self.tissue, self.options = tissue, options or Options()
        self.seed = secrets.randbits(32) if seed is None else seed
        self.pending = deepcopy(config)
        self.surface = None
        super().__init__(tissue, seed=self.seed, manual=True, start=0.0, piper=piper)

    def setup(self, bed, pos):
        self.episodes = None  # replace the single inlet when the grid and origin exist
        super().setup(bed, pos)

    def reset(self, seed=None, *, options=None, config=None):
        """Default to the next seed. Explicit replay uses saved coordinates directly."""
        seed = self.seed + 1 if seed is None else seed
        self.pending = (
            generate(self.surface, self.tissue, seed, options or self.options)
            if config is None
            else validate(deepcopy(config), self.surface)
        )
        if options is not None:
            self.options = options
        DemoScene.reset(self)
        return self.config

    def clear_effect(self):
        if self.surface is None:
            self.surface = SurfaceSampler(self, self.tissue)
            self.electrode_geoms = self.model.geom_bodyid == self.model.body('cautery').id
            self.colors = self.model.geom_rgba[self.electrode_geoms].copy()
        self.config = (
            generate(self.surface, self.tissue, self.seed, self.options)
            if self.pending is None
            else validate(self.pending, self.surface)
        )
        self.pending = None
        meta = self.config['scenario']
        self.seed, self.duration = meta['seed'], meta['duration']
        self.episodes = plan = Schedule(self.config, self.surface)
        self.initial_manual = not meta['auto_suction']
        self.with_blood = False  # suppress the single-source banner during shared setup
        SuctionScene.clear_effect(self)
        self.with_blood = bool(plan.blood)
        plan.prime()
        self.bleeding = self.with_blood
        self.tip[:] = [self.film.half * 0.6, -self.film.half * 0.45, self.rim + 25.0]
        self.fixed_z = self.tip[2]
        self.previous = self.tip.copy()
        self._place_tool()
        self._metrics(0.0, 0.0, 0.0, 0.0, False)
        self.anchor = (
            plan.points[0].copy() if plan.points else np.r_[self.film.source_xy, self.film.source_z]
        )
        self.contact = self.anchor.copy()
        self.smoke = Smoke(meta['physics_seed'], self.config['smoke']['wind_mm_s'])
        self.model.geom_rgba[self.electrode_geoms] = self.colors
        self.torch = self.contact + [0, 0, 22.0]
        self.emitters = [Emitter(self.contact, rate=0.0, enabled=False)]
        self.kind = 'none'
        if plan.smoke:
            self._pose(0.0)
        self._sync_torch()
        self.visibility = 1.0
        self.smoke_return = self.blood_return = 0.0
        self._smoke_metrics(0.0, 0.0, 0.0, 1.0)
        self.update_mesh()

    def _sync_torch(self):
        super()._sync_torch()
        if not self.episodes.smoke:
            self.model.geom_rgba[self.electrode_geoms, 3] = 0.0

    def _pose(self, time):
        plan = self.episodes
        index, self.torch = plan.electrode(round(time, 9))
        self.contact = plan.points[index]
        self.emitters[0] = plan.emitters[index]
        self.kind = self.emitters[0].kind
        return index

    def advance_auxiliary(self, dt, inside):
        p, smoke = self.episodes, self.smoke
        before = smoke.generated
        if p.smoke:
            idx = self._pose(self.film.time - dt)
        smoke.step(dt, p.emitters, self.tip, self.pump and not inside, terrain=self.film)
        if p.smoke:
            p.smoke_u[p.smoke[idx]['id']] += smoke.generated - before
            self._pose(self.film.time)

    def _autopilot(self, dt):
        if self.emitters[0].enabled:
            self.gap = 30.0
            SmokeScene._autopilot(self, dt)
        elif self.film.volume_ml > 0.001:
            self.gap = 1.5
            SuctionScene._autopilot(self, dt)
        else:
            self.pump = False

    def _smoke_metrics(self, *values):
        super()._smoke_metrics(*values)
        p = self.episodes
        self.metrics.update(
            scenario_id=self.config['scenario']['id'],
            bleeding=int(self.film.bleeding and self.film.rate > 0 and self.film.time > 0),
            initial_ml=sum(e['initial_blood_volume'] for e in p.blood),
            target_ml=sum(e['initial_blood_volume'] + cumulative(e, self.duration) for e in p.blood),
        )
        for key, value in p.blood_ml.items():
            self.metrics[key + '_ml'] = value
        for key, value in p.smoke_u.items():
            self.metrics[key + '_u'] = value

    def step(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('时间步必须大于零。')
        if self.elapsed < self.duration:
            super().step(min(dt, self.duration - self.elapsed))
        return self.metrics

    def result(self):
        return {
            'scenario_id': self.config['scenario']['id'],
            'seed': self.seed,
            'complete': self.film.time >= self.duration - 1e-7,
            'time_s': self.film.time,
            'by_source_ml': self.episodes.blood_ml.copy(),
            'by_contact_u': self.episodes.smoke_u.copy(),
            'metrics': self.metrics.copy(),
        }
