"""Three-dimensional buoyant smoke parcels. Units: mm, seconds, simulated mass U."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Emitter:
    position: np.ndarray
    kind: str = 'cut'
    rate: float = 1.
    enabled: bool = True
    credit: float = 0.


# Relative source strength, buoyant speed, expansion speed, lifetime.
PROFILES = {'cut': (1., 37., 6.3, 4.6),
            'coag': (.64, 29., 7.2, 4.1),
            'steam': (1.2, 52., 8.1, 2.9)}


class Smoke:
    """Mass remains on each parcel until it expires or crosses the nozzle mouth."""

    unit = 1/128.

    def __init__(self, seed, wind=None, strength=1., reach=68., angle=54., mouth=4.2):
        if not (0. < angle < 90. and min(strength, reach, mouth) > 0.
                and np.isfinite([strength, reach, mouth]).all()):
            raise ValueError('请检查半角、光学强度、吸引距离和吸口半径。')
        self.rng = rng = np.random.default_rng(seed)
        self.wind = np.array(wind if wind is not None else rng.uniform([-13, -6], [13, 6]))
        if self.wind.shape != (2,) or not np.isfinite(self.wind).all():
            raise ValueError('水平气流应为两个有限数值。')
        self.strength = strength
        self.reach = reach
        self.cos_half_angle = np.cos(np.deg2rad(angle))
        self.mouth = mouth
        self.time = self.generated = self.removed = self.expired = 0.
        # Curl of a sum of smooth plane waves. Every mode is transverse to k.
        k = rng.normal(size=(12, 3))
        k /= np.linalg.norm(k, axis=1)[:, None]
        a = np.cross(k, rng.normal(size=k.shape))
        a /= np.linalg.norm(a, axis=1)[:, None]
        self.k = (k*np.geomspace(.063, .64, len(k))[:, None]).T
        self.amplitude = a*np.linspace(12., 3., len(k))[:, None]
        self.phase = rng.uniform(0., 2*np.pi, len(k))
        self.omega = rng.uniform(-2.8, 2.8, len(k))-self.k[2]*12
        # Active arrays are compacted after removal, with stable particle IDs.
        self.serial = 0
        self.ids = np.empty(0, np.int64)
        self.xyz = np.empty((0, 3))
        self.velocity = np.empty((0, 3))
        self.age = np.empty(0)
        self.lifetime = np.empty(0)
        self.rise = np.empty(0)
        self.growth = np.empty(0)
        self.rotation = np.empty(0)
        self.spin = np.empty(0)

    @property
    def mass(self):
        return self.unit*len(self.ids)

    @property
    def size(self):
        return 2.25+self.growth*(self.age+.6*np.sqrt(self.age))

    @property
    def optical_depth(self):
        # Integrating a Gaussian gives a footprint proportional to radius squared.
        fade = (1.-(self.age/self.lifetime)**2)**2
        return self.strength*fade*11./(self.size**2+150.)

    def _emit(self, e, dt, index):
        if not e.enabled or e.rate <= 0.:
            return
        rate, rise, growth, life = PROFILES[e.kind]
        modulation = 1+.19*np.sin(7*self.time+index)+.12*np.sin(14.3*self.time)
        if e.kind == 'coag':
            modulation *= 1.8 if self.time % .85 < .36 else .18
        e.credit += dt*rate*e.rate*modulation/self.unit
        count = int(e.credit)
        if not count:
            return
        e.credit -= count
        rng = self.rng
        self.ids = np.r_[self.ids, self.serial+np.arange(count)]
        self.serial += count
        self.generated += count*self.unit
        self.xyz = np.vstack((self.xyz, np.tile(e.position, (count, 1))))
        self.velocity = np.vstack((self.velocity, rng.normal([0, 0, rise*.72], [6, 6, 5], (count, 3))))
        self.age = np.r_[self.age, np.zeros(count)]
        self.lifetime = np.r_[self.lifetime, life*rng.uniform(.8, 1.18, count)]
        self.rise = np.r_[self.rise, rise*rng.uniform(.76, 1.24, count)]
        self.growth = np.r_[self.growth, growth*rng.uniform(.72, 1.2, count)]
        self.rotation = np.r_[self.rotation, rng.uniform(0, 6.28, count)]
        self.spin = np.r_[self.spin, rng.uniform(-.72, .72, count)]

    def suction_field(self, tip, axis, terrain=None):
        """Downstream cone, weakened at the edge, blocked by solid surfaces."""
        direction = np.asarray(axis, dtype=float)
        length = np.linalg.norm(direction)
        if direction.shape != (3,) or not np.isfinite(length) or length <= 1e-9:
            raise ValueError('吸引方向须为非零三维向量。')
        direction = direction/length
        offset = self.xyz-tip
        dist = np.linalg.norm(offset, axis=1)
        cosine = (offset@direction)/np.maximum(dist, 1e-9)
        eligible = ((cosine >= self.cos_half_angle) | (dist <= 1e-9)) & (dist < self.reach)
        indices = np.flatnonzero(eligible)
        if terrain is not None and len(indices):
            # Test the ray segment to the intake, excluding its endpoints.
            steps = max(2, int(np.ceil(np.abs(offset[indices, :2]).max()/terrain.dx)))
            t = np.arange(1, steps)/steps
            rays = tip+offset[indices, None, :]*t[None, :, None]
            walls = terrain.sample(terrain.bed, rays[:, :, :2].reshape(-1, 2))
            blocked = (walls.reshape(len(indices), -1) > rays[:, :, 2]+.1).any(axis=1)
            eligible[indices[blocked]] = False
        angular = np.clip((cosine-self.cos_half_angle)/(1-self.cos_half_angle), 0., 1.)
        weight = eligible*(1-dist/self.reach)**2*(.35+.65*angular)
        pull = -offset*(weight/np.maximum(dist, .01))[:, None]
        return pull, eligible

    def step(self, dt, emitters, tip, pump, terrain=None, axis=(0., 0., -1.)):
        """Integrate one small step. Return the mass actually captured this step."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('步长必须为正的有限数值。')
        self.time += dt
        for j, source in enumerate(emitters):
            self._emit(source, dt, j)
        if not len(self.ids):
            return 0.
        self.age += dt
        self.rotation += self.spin*dt
        curl = np.sin(self.xyz@self.k+self.phase+self.omega*self.time)@self.amplitude
        drift = curl*(.68+.52*np.minimum(self.age, 1))[:, None]
        drift[:, :2] += self.wind
        drift[:, 2] += self.rise*np.exp(-.29*self.age)
        acceleration = 4.6*(drift-self.velocity)
        captured = np.zeros(len(self.ids), dtype=bool)
        if pump:
            pull, eligible = self.suction_field(tip, axis, terrain)
            acceleration += pull*2050.
        self.velocity += acceleration*dt
        self.velocity += self.rng.normal(size=self.velocity.shape)*(10*np.sqrt(dt))
        step = self.velocity*dt
        if pump:
            # Swept distance prevents fast parcels from passing through the mouth.
            offset = tip-self.xyz
            fraction = np.clip((offset*step).sum(1)/np.maximum((step*step).sum(1), 1e-12), 0, 1)
            distance = np.linalg.norm(offset-step*fraction[:, None], axis=1)
            captured = eligible & (distance <= self.mouth)
        self.xyz += step
        if terrain is not None:
            bottom = terrain.sample(terrain.bed, self.xyz[:, :2])
            below = self.xyz[:, 2] < bottom
            self.xyz[below, :2] -= step[below, :2]
            self.xyz[below, 2] = np.maximum(self.xyz[below, 2],
                                           terrain.sample(terrain.bed, self.xyz[below, :2]))
            self.velocity[below, 2] = np.abs(self.velocity[below, 2])*.4
        expired = (self.age >= self.lifetime) & ~captured
        keep = ~(expired | captured)
        removed = captured.sum()*self.unit
        self.removed += removed
        self.expired += expired.sum()*self.unit
        if not keep.all():
            for key in ('ids', 'xyz', 'velocity', 'age', 'lifetime', 'rise', 'growth',
                        'spin', 'rotation'):
                setattr(self, key, getattr(self, key)[keep])
        return removed

    def visibility(self, target, radius=17.):
        """Mean transmittance of vertical rays from a fixed disk on the tissue.

        This camera-independent target score excludes occlusion by the tool.
        It uses the smooth optical kernel without high-frequency texture noise.
        """
        if not len(self.ids):
            return 1.
        x, y = np.meshgrid(*([np.linspace(-radius, radius, 13)]*2))
        disk = x*x+y*y <= radius**2
        x, y = x[disk]+target[0], y[disk]+target[1]
        z = self.xyz[:, 2]
        above = z >= target[2]
        d2 = (x[:, None]-self.xyz[above, 0])**2+(y[:, None]-self.xyz[above, 1])**2
        tau = np.exp(-3.4*d2/self.size[above]**2)@self.optical_depth[above]
        return float(np.exp(-tau).mean())

    def snapshot(self):
        return dict(smoke_id=self.ids.copy(), smoke_xyz_mm=self.xyz.copy(),
                    smoke_velocity_mm_s=self.velocity.copy(), smoke_age_s=self.age.copy(),
                    smoke_lifetime_s=self.lifetime.copy(), smoke_size_mm=self.size,
                    smoke_opacity=1.-np.exp(-self.optical_depth),
                    smoke_unit_mass=self.unit, smoke_wind_mm_s=self.wind.copy())
