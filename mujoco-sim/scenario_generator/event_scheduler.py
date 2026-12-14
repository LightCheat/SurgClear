"""Translate timed events into the existing GridBlood inlet and Smoke emitters."""

import numpy as np

from smoke_simulator.particles import Emitter


def cumulative(e, time):
    """Integral of a smooth ramp followed by a constant rate over the event."""
    t = np.clip(time - e['start_time'], 0.0, e['duration'])
    r = e['ramp']
    return e['rate'] * (t - r / 2 if t >= r else t**3 / r**2 * (1 - 0.5 * t / r))


class Schedule:
    limit = None

    def __init__(self, config, surface):
        self.bed, self.dx = surface.bed, surface.axis[1] - surface.axis[0]
        self.seed = config['scenario']['seed']
        self.blood = config['blood']['sources']
        self.smoke = config['smoke']['events']
        first = (self.blood or self.smoke or [None])[0]
        if first:
            self.pos = surface.cell(first['position'])
        else:
            self.pos = tuple(
                np.unravel_index(
                    np.argmax(np.where(surface.hits >= 0, surface.bed, -np.inf)), surface.bed.shape
                )
            )
        self.geom_id = int(surface.hits[self.pos])
        self.peak = sum(e['rate'] for e in self.blood)
        self.ramp = max((e['ramp'] for e in self.blood), default=0.0)
        self.blood_ml = {e['id']: e['initial_blood_volume'] for e in self.blood}
        self.smoke_u = {e['id']: 0.0 for e in self.smoke}
        self.points = [np.array(e['position']) * 1000 - surface.origin for e in self.smoke]
        self.emitters = [
            Emitter(
                np.array(e['emission_position']) * 1000 - surface.origin,
                e['mode'],
                e['power'] * e['emission_rate'],
                False,
            )
            for e in self.smoke
        ]
        self.patches = []
        for e in self.blood:
            x, y, z = np.array(e['position']) * 1000 - surface.origin
            r2 = (surface.axis[None, :] - x) ** 2 + (surface.axis[:, None] - y) ** 2
            mask = (
                (surface.hits == e['geom_id'])
                & (abs(surface.bed - z) <= 1.65)
                & (r2 <= max(2.4, surface.axis[1] - surface.axis[0]) ** 2)
            )
            weights = np.exp(-r2[mask] / (2 * 1.25**2))
            self.patches.append((mask.nonzero(), weights / weights.sum()))

    def draw(self):
        return self.pos

    def attach(self, film):
        self.film = film
        film.source.fill(0.0)

    def prime(self):
        for e, (indices, weights) in zip(self.blood, self.patches):
            self.film.depth[indices] += weights * e['initial_blood_volume'] / self.film.cell_ml
        self.film.emitted_ml = sum(self.blood_ml.values())

    def step_rate(self, dt, enabled, emitted):
        """Blend per-source flow weights into one conservative inlet before transport."""
        f = self.film
        if not enabled:
            return 0.0
        total = 0.0
        f.source.fill(0.0)
        for e, (indices, weights) in zip(self.blood, self.patches):
            amount = cumulative(e, f.time + dt) - cumulative(e, f.time)
            if amount > 0:
                f.source[indices] += weights * amount
                self.blood_ml[e['id']] += amount
                total += amount
        if total:
            f.source /= total
        return total / dt

    def electrode(self, time):
        """One virtual tip. Between contacts, raise it before moving to the next site."""
        for emitter in self.emitters:
            emitter.enabled = False
        for i, event in enumerate(self.smoke):
            start = event['start_time']
            point = self.points[i]
            if time < start:
                if i == 0:
                    return i, point + [0, 0, min(22.0, (start - time) * 65)]
                prev, prev_point = self.smoke[i - 1], self.points[i - 1]
                end = prev['start_time'] + prev['duration']
                u = (time - end) / (start - end)
                h = self.film.bed.max() + 20.0
                if u < 0.25:
                    return i - 1, prev_point + [0, 0, (h - prev_point[2]) * 4 * u]
                if u > 0.75:
                    return i, point + [0, 0, (h - point[2]) * 4 * (1 - u)]
                pos = prev_point + (point - prev_point) * (u - 0.25) * 2
                pos[2] = h
                return i, pos
            if time < round(start + event['duration'], 2):
                self.emitters[i].enabled = True
                return i, point.copy()
        elapsed = time - self.smoke[-1]['start_time'] - self.smoke[-1]['duration']
        return len(self.smoke) - 1, self.points[-1] + [0, 0, min(22.0, elapsed * 65)]
