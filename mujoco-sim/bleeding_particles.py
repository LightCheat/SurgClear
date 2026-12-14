"""MuJoCo rigid blood droplets on a sampled TissueLab abdominal surface."""
import math

import numpy as np

from bleeding_demo import DemoScene, GRID, demo_parser, positive, run_demo


DENSITY = 1060.  # kg/m³, illustrative value
MASK = 4        # isolate contacts from the table's default collision group
STRIDE = 3      # subsample the visual height map for the collision surface


class ParticleScene(DemoScene):
    def __init__(self, tissue, source=None, rate=.85, radius=1.35, count=1000):
        if not .5 <= radius <= 1.5:
            raise ValueError('粒子半径应在 0.5 至 1.5 mm 之间。')
        if not 1 <= count <= 5000:
            raise ValueError('粒子数量应在 1 至 5000 之间。')
        self.radius = radius/1000.
        self.drop_ml = 4*math.pi*radius**3/3000.
        self.count = count
        super().__init__(tissue, source, rate)

    def add_effect(self, spec):
        import mujoco as mj
        from mannequin import DECK

        spec.option.timestep = .001
        spec.option.solver = mj.mjtSolver.mjSOL_CG
        spec.option.sleep_tolerance = .01
        spec.option.enableflags |= mj.mjtEnableBit.mjENBL_SLEEP
        spec.option.iterations = 8
        spec.option.tolerance = 1e-6
        spec.visual.quality.numslices = 12
        spec.visual.quality.numstacks = 8
        center = spec.site('table_center').pos
        self.half = self.axis[-1]
        if self.half < 3*self.radius:
            raise ValueError('开口相对于粒子过小，请减小 --radius。')
        floor = center[2] + spec.site('abdomen_floor').pos[2]
        deck = center[2] + DECK/1000.
        rows = len(range(0, GRID, STRIDE))
        spec.add_hfield(name='contact_bed', nrow=rows, ncol=rows, userdata=[0.]*(rows*rows),
                        size=[self.half, self.half, deck-floor, .004])
        # The invisible proxy receives heights after the first ray pass.
        contact = dict(contype=MASK, conaffinity=MASK, condim=1,
                       solref=[.003, 1.0], solimp=[.80, .95, .00015, .5, 2])
        hidden = dict(group=5, rgba=[0, 0, 0, 0], **contact)
        spec.worldbody.add_geom(name='contact_bed', type=mj.mjtGeom.mjGEOM_HFIELD,
                                hfieldname='contact_bed', pos=[*center[:2], floor], **hidden)
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, pos=[*center[:2], floor-.005],
                                size=[self.half, self.half, .005], **hidden)
        for k in range(2):
            for sign in (-1, 1):
                p = np.array([*center[:2], (deck+floor)/2])
                p[k] += sign*(self.half+.002)
                size = [self.half+.004, self.half+.004, (deck-floor)/2+.002]
                size[k] = .002
                spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, pos=p, size=size, **hidden)

        # Park unused bodies asleep below the tabletop, away from the proxy.
        for i in range(self.count):
            parked = [(i % 80-40)*.004, (i//80-32)*.004, .6]
            body = spec.worldbody.add_body(name=f'drop_{i}', pos=parked,
                                           sleep=mj.mjtSleepPolicy.mjSLEEP_INIT)
            body.add_freejoint()
            body.add_geom(name=f'drop_{i}', type=mj.mjtGeom.mjGEOM_SPHERE,
                          size=[self.radius, 0, 0], density=DENSITY, group=5,
                          rgba=[.72, .012, .043, 1], **contact)

    def setup(self, bed, pos):
        model = self.model
        field = model.hfield('contact_bed')
        self.floor = self.data.geom('contact_bed').xpos[2]
        height = (bed[::STRIDE, ::STRIDE]*.001-self.floor)/field.size[2]
        field.data[:] = np.clip(height, 0, 1)

        center = self.data.site('table_center').xpos[:2]
        self.xy = np.array([self.axis[pos[1]], self.axis[pos[0]]])
        self.center = center.copy()
        self.bed = bed*.001
        # The table and insert are static. Only droplets have degrees of freedom.
        self.qpos = self.data.qpos.reshape(self.count, 7)
        self.qvel = self.data.qvel.reshape(self.count, 6)
        start = model.geom('drop_0').id
        self.groups = model.geom_group[start:start+self.count]
        # Normal-only contacts, with velocity damping to dissipate energy.
        mass = self.drop_ml*1e-6*DENSITY
        damping = model.dof_damping.reshape(self.count, 6)
        damping[:, :3] = 14*mass
        damping[:, 3:] = 8*mass*self.radius**2
        self.clear_effect()

    def clear_effect(self):
        self.groups[:] = 5
        self.active = 0
        self.on_steps = 0

    def release(self):
        i = self.active
        # A small disk distributes consecutive births around the same point.
        r = self.radius
        extent = self.half-1.1*r
        # At small radii hundreds of births per second can occupy the same
        # point. Spread them inside a few mm instead of growing a vertical jet.
        width = max(1.8*r, .0035*min(1., (.0009/r)**2))
        lanes = max(1, int((width/(1.4*r))**2))
        angle = i*2.39996323
        offset = width*math.sqrt((i%lanes+1)/lanes)
        xy = self.xy + offset*np.array([math.cos(angle), math.sin(angle)])
        xy = np.clip(xy, -extent, extent)
        x, y = [np.abs(self.axis-v).argmin() for v in xy]
        span = math.ceil(r/(self.axis[1]-self.axis[0]))+1
        local = self.bed[max(0, y-span):y+span+1, max(0, x-span):x+span+1]
        z = local.max()+1.22*r
        xy += self.center
        # Choose the lowest non-overlapping position on the source vertical.
        nearby = self.qpos[:i, :3]
        dist2 = ((nearby[:, :2]-xy)**2).sum(axis=1)
        near = dist2 < (2*r)**2
        gaps = np.sqrt((2*r)**2-dist2[near])
        heights = nearby[near, 2]
        for bottom, top in sorted(zip(heights-gaps, heights+gaps)):
            if bottom > z:
                break
            z = max(z, top+.02*r)
        self.qpos[i, :3] = [*xy, z]
        self.qvel[i, 2] = -.02  # a nonzero velocity wakes the sleeping body
        self.groups[i] = 0
        self.active += 1
        if self.active == self.count:
            print('粒子已全部释放，继续模拟现有粒子。按 Backspace 可重置。')

    def advance(self, n):
        import mujoco as mj
        # Schedule births on physics ticks so camera fps cannot affect flow.
        per_step = self.rate*self.model.opt.timestep
        while self.bleeding and n and self.active < self.count:
            due = math.ceil((self.active+1)*self.drop_ml/per_step)
            before = min(n, max(0, due-self.on_steps-1))
            if before:
                mj.mj_step(self.model, self.data, nstep=before)
                n -= before
                self.on_steps += before
            if n:
                self.on_steps += 1
                while self.active < self.count and due <= self.on_steps:
                    self.release()
                    due = math.ceil((self.active+1)*self.drop_ml/per_step)
                mj.mj_step(self.model, self.data)
                n -= 1
        if n:
            mj.mj_step(self.model, self.data, nstep=n)

    def report(self):
        print(f'{self.data.time:.2f} s  已释放 {self.active}/{self.count} 个刚体粒子  '
              f'对应体积 {self.active*self.drop_ml:.3f} mL  当前接触点 {self.data.ncon}')


if __name__ == '__main__':
    parser = demo_parser('方案 2 · MuJoCo 刚体粒子出血演示', .85)
    parser.add_argument('--radius', type=positive, default=1.35, help='粒子半径，默认 1.35 mm')
    parser.add_argument('--count', type=int, default=1000, help='粒子池容量，默认 1000')
    run_demo(parser, ParticleScene, 'radius', 'count')
