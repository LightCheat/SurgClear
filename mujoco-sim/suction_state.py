"""Discrete blood states and suction. Internal units: mm, s, mL.

X/Y are relative to the opening, Z is the MuJoCo world elevation. Both states
supply the same depth map to the renderer. Only the source state is debited.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from blood_flow import SurfaceFilm


def withdraw(volume, weights, budget):
    """Capped proportional distribution, redistributing unused flow in range."""
    take = np.zeros_like(volume, dtype=float)
    valid = (volume > 0) & (weights > 0)
    if budget <= 0 or not valid.any():
        return take
    v, w = volume[valid], weights[valid]
    if v.sum() <= budget:
        take[valid] = v
        return take
    # Find the water-filling threshold k where sum(min(V_i, k*w_i)) = budget.
    order = np.argsort(v/w)
    v_sorted, w_sorted = v[order], w[order]
    remaining = budget - np.r_[0., np.cumsum(v_sorted[:-1])]
    scale = remaining / np.cumsum(w_sorted[::-1])[::-1]
    take[valid] = np.minimum(v, w*scale.max())
    return take


class Terrain:
    """Static height field, with a downward-facing intake and line-of-sight checks."""

    def __init__(self, bed, spacing, source):
        self.bed = np.asarray(bed, dtype=float)
        self.dx = spacing
        self.cell_ml = spacing**2/1000
        self.half = (len(bed)-1)*spacing/2
        self.axis = np.linspace(-self.half, self.half, len(bed))
        self.source_xy = self.axis[list(reversed(source))]
        self.source_z = self.bed[source]
        self.sucked_ml = 0.

    def indices(self, xy):
        return np.clip(np.rint((xy+self.half)/self.dx).astype(int), 0, len(self.bed)-1)

    def sample(self, array, xy):
        return map_coordinates(array, ((xy+self.half)/self.dx).T[::-1],
                               order=1, mode='nearest')

    def weights(self, tip, xyz, radius):
        """3-D distance, downward facing hemisphere and occlusion by sampled tissue."""
        delta = xyz-tip
        d = np.linalg.norm(delta, axis=1)
        w = np.where((delta[:, 2] <= 0) & (d < radius), 1-d/radius, 0.)
        valid = np.flatnonzero(w > 0)
        if not len(valid):
            return w
        segment = delta[valid]
        steps = math.ceil(np.abs(segment[:, :2]).max()/self.dx)
        if steps > 1:
            t = np.arange(1, steps)/steps
            ray = tip + segment[:, None, :]*t[None, :, None]
            terrain = self.sample(self.bed, ray[:, :, :2].reshape(-1, 2)).reshape(len(valid), -1)
            blocked = np.any(terrain > ray[:, :, 2]+.12, axis=1)
            w[valid[blocked]] = 0.
        return w

    def height_at(self, xy):
        col, row = self.indices(xy)
        return self.bed[row, col]+self.depth[row, col]

    def grid_data(self):
        x, y = np.meshgrid(self.axis, self.axis)
        gy, gx = np.gradient(self.bed, self.dx)
        normal = np.stack((-gx, -gy, np.ones_like(gx)), axis=-1)
        length = np.linalg.norm(normal, axis=2)
        return dict(surface_mm=np.dstack((x, y, self.bed)), normal=normal/length[:, :, None],
                    area_mm2=length*self.dx**2, projected_cell_mm2=self.dx**2,
                    source_mm=np.r_[self.source_xy, self.source_z])

    def snapshot(self):
        return dict(volume_ml=self.depth*self.cell_ml, height_mm=self.depth.copy())


class GridBlood(SurfaceFilm, Terrain):
    """One vertical fluid column per projected grid cell."""

    def __init__(self, bed, spacing, source, rate, rim):
        Terrain.__init__(self, bed, spacing, source)
        super().__init__(bed, spacing, source, rate, rim)

    def reset(self):
        super().reset()
        self.sucked_ml = 0.

    def advance(self, seconds):
        super().advance(seconds)
        # In the acquisition demos, visible blood should follow the current
        # state. Do not leave the original bleeding demo's residual dye.
        self.trace.fill(0.)

    def suction(self, tip, radius, budget):
        col, row = self.indices(tip[:2])
        span = math.ceil(radius/self.dx)
        left, bottom = max(0, col-span), max(0, row-span)
        patch = self.depth[bottom:row+span+1, left:col+span+1]
        i, j = np.nonzero(patch > 1e-10)
        if not len(i):
            return 0.
        i += bottom
        j += left
        z = self.bed[i, j]+self.depth[i, j]
        # A submerged tip can also withdraw from the column around its mouth.
        z = np.maximum(self.bed[i, j], np.minimum(z, tip[2]))
        xyz = np.column_stack((self.axis[j], self.axis[i], z))
        volume = self.depth[i, j]*self.cell_ml
        take = withdraw(volume, self.weights(tip, xyz, radius), budget)
        self.depth[i, j] = (volume-take)/self.cell_ml
        amount = take.sum()
        self.sucked_ml += amount
        return amount


class VirtualBlood(Terrain):
    """Lagrangian parcels. No MuJoCo rigid bodies or sphere geoms are added."""

    def __init__(self, bed, spacing, source, rate, rim, parcel_ml=.00125):
        super().__init__(bed, spacing, source)
        self.rate, self.rim, self.parcel_ml = rate, rim, parcel_ml
        self.depth = np.zeros_like(self.bed)
        self.trace = np.zeros_like(self.bed)
        self.xyz = np.zeros((4096, 3))
        self.velocity = np.zeros_like(self.xyz)
        self.volumes = np.zeros(len(self.xyz))
        self.reset()

    def reset(self):
        self.time = self.emitted_ml = self.overflow_ml = self.sucked_ml = 0.
        self.serial = 0
        self.bleeding = True
        for array in (self.volumes, self.xyz, self.velocity, self.depth, self.trace):
            array.fill(0)

    @property
    def active(self):
        return self.volumes > 0

    @property
    def volume_ml(self):
        return self.volumes.sum()

    def emit(self, dt):
        amount = self.rate*dt
        count = math.ceil(amount/self.parcel_ml)
        free = np.flatnonzero(~self.active)
        if free.size < count:
            n = max(len(self.xyz), count-free.size)
            free = np.r_[free, len(self.xyz)+np.arange(n)]
            self.xyz = np.pad(self.xyz, ((0, n), (0, 0)))
            self.velocity = np.pad(self.velocity, ((0, n), (0, 0)))
            self.volumes = np.pad(self.volumes, (0, n))
        ids = free[:count]
        k = self.serial+np.arange(count)
        if hasattr(self, 'emit_sites'):
            # All random-episode births start exactly at a verified mesh hit.
            self.xyz[ids] = self.emit_sites[k % len(self.emit_sites)]
            self.velocity[ids] = 0.
        else:
            angle = k*2.39996323
            direction = np.column_stack((np.cos(angle), np.sin(angle)))
            r = 2.2*np.sqrt((k*.754877666 % 1)+.01)
            xy = np.clip(self.source_xy+r[:, None]*direction, -self.half, self.half)
            self.xyz[ids, :2] = xy
            self.xyz[ids, 2] = self.sample(self.bed+self.depth, xy)+.1
            self.velocity[ids, :2] = direction*22
            self.velocity[ids, 2] = 0
        self.volumes[ids] = amount/count
        self.serial += count
        self.emitted_ml += amount

    def rasterize(self):
        """Deposit by bilinear weights, then smooth with a volume-preserving kernel."""
        live = self.active
        xy = self.xyz[live, :2]
        uv = np.clip((xy+self.half)/self.dx, 0., len(self.bed)-1)
        base = np.minimum(uv.astype(int), len(self.bed)-2)
        sx, sy = (uv-base).T
        index = base[:, 1]*len(self.bed)+base[:, 0]
        vol = self.volumes[live]/self.cell_ml
        weights = np.array([(1-sx)*(1-sy), sx*(1-sy), (1-sx)*sy, sx*sy])
        pixels = index+np.array([0, 1, len(self.bed), len(self.bed)+1])[:, None]
        image = np.bincount(pixels.ravel(), (weights*vol).ravel(), minlength=self.bed.size)
        gaussian_filter(image.reshape(self.bed.shape), sigma=max(.8, 1.25/self.dx),
                        output=self.depth, mode='reflect', truncate=3.)

    def advance(self, dt):
        self.time += dt
        if self.bleeding:
            self.emit(dt)
        if not self.active.any():
            return
        ids = np.flatnonzero(self.active)
        xyz, v = self.xyz[ids], self.velocity[ids]
        xy = xyz[:, :2]
        surface = self.bed+self.depth
        # Pressure from neighbouring parcels spreads pools. On the surface
        # downhill acceleration is damped. Over a drop gravity takes over.
        gy, gx = np.gradient(surface, self.dx)
        grad = np.column_stack((self.sample(gx, xy), self.sample(gy, xy)))
        slope = np.linalg.norm(grad, axis=1)
        on_surface = xyz[:, 2] <= self.sample(surface, xy)+.6
        downhill = -grad/np.maximum(.65, slope[:, None])
        target = 78*downhill[on_surface]
        v[on_surface, :2] += (target-v[on_surface, :2])*(1-math.exp(-dt*34))
        v[:, 2] -= 9810*dt
        v[on_surface, 2] = -9810*dt
        previous_z = xyz[:, 2].copy()
        xyz += v*dt
        boundary = np.any(np.abs(xy) >= self.half, axis=1)
        np.clip(xy, -self.half, self.half, out=xy)
        floor = self.sample(surface, xy)
        # Prevent inertia from carrying a parcel through a steep tissue edge.
        blocked = self.sample(self.bed, xy) > previous_z+.35
        if blocked.any():
            xy[blocked] = self.xyz[ids[blocked], :2]
            floor[blocked] = self.sample(surface, xy[blocked])
            v[blocked, :2] = 0
        grounded = xyz[:, 2] <= floor
        xyz[grounded, 2] = floor[grounded]
        v[grounded, 2] = 0
        v[boundary, :2] = 0
        spilled = ids[boundary & (xyz[:, 2] > self.rim)]
        self.overflow_ml += self.volumes[spilled].sum()
        self.volumes[spilled] = 0.
        self.xyz[ids], self.velocity[ids] = xyz, v
        self.rasterize()

    def suction(self, tip, radius, budget):
        ids = np.flatnonzero(self.active)
        d = np.abs(self.xyz[ids]-tip)
        ids = ids[np.all(d < radius, axis=1)]
        if not len(ids):
            return 0.
        take = withdraw(self.volumes[ids], self.weights(tip, self.xyz[ids], radius), budget)
        self.volumes[ids] -= take
        amount = take.sum()
        if amount > 0:
            self.sucked_ml += amount
            self.rasterize()
        return amount

    def snapshot(self):
        ids = np.flatnonzero(self.active)
        return dict(**super().snapshot(), particle_slots=ids, particle_xyz_mm=self.xyz[ids],
                    particle_velocity_mm_s=self.velocity[ids], particle_volume_ml=self.volumes[ids])
