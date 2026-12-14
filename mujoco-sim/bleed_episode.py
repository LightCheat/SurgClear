"""Reproducible surface-anchored bleeding episodes. Lengths mm, volumes mL."""
import secrets

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter


class BleedEpisodes:
    def __init__(self, seed=None, rate=None, volume=None, ramp=1.6, continuous=False):
        self.next_seed = secrets.randbits(32) if seed is None else seed
        self.fixed_rate = rate
        self.fixed_volume = volume
        self.ramp = ramp
        self.continuous = continuous
        if continuous and volume is not None:
            raise ValueError('持续出血和指定总量不能同时启用。')
        for v in (rate, volume, ramp):
            if v is not None and (v <= 0 or not np.isfinite(v)):
                raise ValueError('出血速率、总量和渐增时间须为正的有限数值。')

    def bind(self, bed, hits, dx, fixed_pos=None):
        self.bed, self.hits, self.dx = bed, hits, dx
        if fixed_pos is not None:
            if hits[fixed_pos] < 0:
                raise ValueError('指定位置没有命中组织表面。')
            self.candidates = np.array([fixed_pos])
            return
        # Each candidate must lie on a single contiguous visible mesh, not at
        # a cliff between two organs. Relax the footprint only for tiny inserts.
        for width in (5, 3):
            low = minimum_filter(hits, width, mode='constant', cval=-1)
            high = maximum_filter(hits, width)
            relief = maximum_filter(bed, width)-minimum_filter(bed, width)
            valid = (low >= 0) & (low == high) & (relief <= (width-1)*dx*1.1)
            self.candidates = np.argwhere(valid)
            if len(self.candidates):
                break
        else:
            raise ValueError('找不到连续的可见组织表面，无法安全放置随机出血点。')

    def draw(self):
        seed = self.next_seed
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError('随机种子须为非负整数。')
        self.seed = int(seed)
        self.next_seed = self.seed+1
        rng = np.random.default_rng(self.seed)
        self.pos = tuple(self.candidates[rng.integers(len(self.candidates))])
        self.geom_id = int(self.hits[self.pos])
        self.peak = self.fixed_rate or rng.uniform(.12, .22)
        self.limit = None if self.continuous else self.fixed_volume or rng.uniform(.38, .65)
        self.clock = self.current_rate = 0.

        # Use actual ray hits even for points off the centre of the emitter.
        # A vertical jitter or interpolation across a rim would create floating sources.
        y, x = self.pos
        i, j = np.ogrid[:len(self.bed), :len(self.bed)]
        radius2 = ((i-y)**2+(j-x)**2)*self.dx**2
        patch = ((radius2 <= 1.9**2) & (self.hits == self.geom_id) &
                 (np.abs(self.bed-self.bed[self.pos]) <= 1.65))
        rows, cols = np.nonzero(patch)
        order = rng.permutation(len(rows))
        k = np.flatnonzero((rows[order] == y) & (cols[order] == x))[0]
        order[0], order[k] = order[k], order[0]
        self.patch = rows[order], cols[order]
        return self.pos

    def attach(self, film):
        rows, cols = self.patch
        if hasattr(film, 'source'):
            # Preserve the grid emitter's Gaussian profile, clipped to this patch.
            weights = film.source[self.patch]
            film.source.fill(0.)
            film.source[self.patch] = weights/weights.sum()
        else:
            film.emit_sites = np.column_stack((film.axis[cols], film.axis[rows], self.bed[self.patch]))

    def _integral(self, t):
        # Primitive of smoothstep. Integrate over the actual step duration,
        # including steps spanning the end of the ramp.
        if t >= self.ramp:
            return t-.5*self.ramp
        u = t/self.ramp
        return self.ramp*u**3*(1-.5*u)

    def step_rate(self, dt, enabled, emitted):
        if not enabled:
            self.clock = self.current_rate = 0.
            return 0.
        amount = self.peak*(self._integral(self.clock+dt)-self._integral(self.clock))
        self.clock += dt
        if self.limit is not None:
            amount = min(amount, max(0., self.limit-emitted))
        self.current_rate = amount/dt
        return self.current_rate
