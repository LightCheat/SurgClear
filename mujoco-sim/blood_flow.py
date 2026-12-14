"""Visual surface-film approximation. Lengths are mm, time s, volumes mL."""
import math
import numpy as np


class SurfaceFilm:
    """Transfer volume down the free surface on a closed, square height grid."""

    def __init__(self, bed, spacing, source, rate, rim):
        self.bed = np.asarray(bed, dtype=float)
        self.dx = float(spacing)
        self.capacity = np.full_like(self.bed, np.inf)
        # Only liquid reaching the outer perimeter may spill from the opening.
        for edge in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
            self.capacity[edge] = np.maximum(0, rim-self.bed[edge])
        self.rate = float(rate)
        self.cell_ml = self.dx**2 / 1000
        self.dt = 1/(10*max(6, math.ceil(6.5/self.dx)))
        # A small distributed emitter avoids a single tall column of fluid.
        y, x = np.indices(self.bed.shape)
        sigma = max(.85, 1.45/self.dx)
        r2 = ((y-source[0])**2 + (x-source[1])**2) / sigma**2
        self.source = np.where(r2 <= 9, np.exp(-.5*r2), 0)
        self.source /= self.source.sum()
        self.depth = np.zeros_like(self.bed)
        self.trace = np.zeros_like(self.bed)
        self.reset()

    def reset(self):
        self.depth.fill(0)
        self.trace.fill(0)
        self.time = self.emitted_ml = self.overflow_ml = self.remainder = 0.
        self.bleeding = True

    @property
    def volume_ml(self):
        return self.depth.sum()*self.cell_ml

    def advance(self, seconds):
        """Fixed substeps keep spreading independent of camera frame rate."""
        self.time += seconds
        while seconds > 0:
            # Account for a switch partway through a transport step immediately.
            interval = min(seconds, self.dt-self.remainder)
            if self.bleeding:
                amount = self.rate*interval
                self.depth += self.source*(amount/self.cell_ml)
                self.emitted_ml += amount
            self.remainder += interval
            seconds -= interval
            if self.remainder >= self.dt-1e-12:
                self._step()
                self.remainder = 0.

    def _step(self):
        water = self.depth
        # Process each shared edge once. A diagonal has half the conductance.
        # A receiving cell can fill until its water surface reaches a saddle.
        level = self.bed + water
        outward = np.zeros_like(water)
        fluxes = []
        for a, b, weight in (
            (np.s_[:-1, :], np.s_[1:, :], 1.),
            (np.s_[:, :-1], np.s_[:, 1:], 1.),
            (np.s_[:-1, :-1], np.s_[1:, 1:], .5),
            (np.s_[:-1, 1:], np.s_[1:, :-1], .5),
        ):
            difference = level[a]-level[b]
            # Limit the equalising flux both by head and by available film.
            flux = np.clip(.14*difference, -.60*water[b], .60*water[a])*weight
            outward[a] += np.maximum(flux, 0)
            outward[b] -= np.minimum(flux, 0)
            fluxes.append((a, b, flux))
        # All outgoing fluxes of one donor share the same limiter.
        scale = np.minimum(1., .85*water/np.maximum(outward, 1e-15))
        for a, b, flux in fluxes:
            moved = flux*np.where(flux > 0, scale[a], scale[b])
            water[a] -= moved
            water[b] += moved
        excess = np.maximum(water - self.capacity, 0)
        self.overflow_ml += excess.sum()*self.cell_ml
        water -= excess
        # Residual colour is visual only and never counts as available volume.
        np.maximum(water, self.trace*math.exp(-self.dt/1.4), out=self.trace)
