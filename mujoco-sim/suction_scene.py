"""MuJoCo intake, shared controls and per-step metrics for both blood backends."""
import numpy as np
from scipy.ndimage import gaussian_filter

from bleeding import BloodScene, NAME, add_film
from bleeding_demo import GRID
from bleed_episode import BleedEpisodes

DEFAULT_STOP = object()


def add_nozzle(spec, body=None):
    """A kinematic, downward-facing tip in the same scene as the tissue."""
    import mujoco as mj

    spec.add_material(name='cannula_steel', rgba=[.64, .74, .78, 1], specular=.9, shininess=.44)
    if body is None:
        body = spec.worldbody.add_body(name='suction_tool', mocap=True, pos=[0, 0, 1.1])
    body.add_site(name='suction_tip', pos=[0, 0, 0], size=[.001]*3, rgba=[0]*4)
    # Group 5 keeps the tool out of the one-time ray cast for the surface.
    def tube(a, b, radius, material='cannula_steel', **extra):
        body.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, size=[radius, 0, 0],
                      fromto=[*a, *b], material=material, group=5, contype=0,
                      conaffinity=0, **extra)

    elbow = np.array([0, 0, .026])
    tube([0, 0, 0], elbow, .00235)
    tube([0, 0, .0004], [0, 0, .0045], .0031, '', name='suction_light')
    body.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[.0026, 0, 0], pos=elbow,
                  material='cannula_steel', contype=0, conaffinity=0, group=5)
    axis = np.array([1., .45, .85])
    tube(elbow, elbow+.19*axis, .00245)
    tube(elbow+.055*axis, elbow+.19*axis, .0048, '', name='suction_handle',
         rgba=[.045, .177, .215, 1])
    for u in (.053, .058, .071, .074):
        tube(elbow+u*axis, elbow+(u+.0018)*axis, .0052)
    tube(elbow+.007*axis, elbow+.014*axis, .0029, '', name='suction_band')


class SuctionScene(BloodScene):
    """Use step(dt) without a renderer for rollouts, or with the shared viewer."""

    fluid_solver = False

    def __init__(self, tissue, source=None, rate=None, radius=14., flow=None,
                 gap=1.5, start=None, stop=DEFAULT_STOP, manual=False, tip=None, *,
                 randomize=False, seed=None, volume=None, ramp=1.6, continuous=False):
        self.randomize = self.fluid_solver or randomize or seed is not None or volume is not None
        self.piper = None
        self.episodes = None
        self.fixed_source = source is not None
        if self.randomize:
            self.episodes = BleedEpisodes(seed, rate, volume, ramp, continuous)
        if flow is None:
            flow = .6 if self.randomize else 3.5
        if start is None:
            start = 4. if self.randomize else 2.
        if stop is DEFAULT_STOP:
            stop = None if self.randomize else 4.
        if continuous:
            stop = None
        self.radius, self.flow = radius, flow
        self.initial_gap = gap
        self.start, self.stop = start, stop
        self.initial_manual = manual
        self.initial_tip = tip
        super().__init__(tissue, source, rate if rate is not None else .85)

    def add_effect(self, spec):
        self.faces = add_film(spec, self.axis, dynamic=True)
        if getattr(self, 'use_piper', False):
            from piper import add_pair
            self.mounts = add_pair(spec, tools=True)
            add_nozzle(spec, self.mounts[1])
        else:
            add_nozzle(spec)

    def setup(self, bed, pos):
        m = self.model
        if self.episodes:
            dx = (self.axis[1]-self.axis[0])*1000
            self.episodes.bind(bed, self.tissue_hits, dx, pos if self.fixed_source else None)
        self.texture_id = m.texture(NAME).id
        adr = m.tex_adr[self.texture_id]
        self.texture = m.tex_data[adr:adr+GRID*GRID*3].reshape(-1, 3)
        super().setup(bed, pos)
        # The sheet has its own UV atlas. TissueLab atlases remain untouched.
        axis = (np.arange(GRID)+.5)/GRID
        m.mesh_texcoord[self.ti] = np.stack(np.meshgrid(axis, axis), axis=2).reshape(-1, 2)
        tool_body = m.body('suction_tool').id
        m.geom_group[m.geom_bodyid == tool_body] = 0
        self.tool_id = m.body_mocapid[tool_body]
        self.origin = self.data.site('table_center').xpos.copy()*1000
        self.origin[2] = 0.
        self.clear_effect()

    def update_color(self, visible, normal):
        # Use the same local depth and surface normal for both rendering paths.
        depth = visible.ravel()
        shade = np.exp(-depth/2.8)
        light = np.maximum(normal @ [-.19, -.18, .965], 0.)
        specular = .40*light**84
        self.texture[:, 0] = (76+103*shade)*(1-specular)+246*specular
        self.texture[:, 1] = (3+9*shade)*(1-specular)+203*specular
        self.texture[:, 2] = (12+10*shade)*(1-specular)+191*specular

    def reset(self, seed=None):
        if seed is not None:
            if not self.episodes:
                raise ValueError('请先启用随机出血模式。')
            self.episodes.next_seed = seed
        super().reset()

    def clear_effect(self):
        if self.piper:
            self.piper.home(self.data)
        if self.episodes:
            e = self.episodes
            pos = e.draw()
            self.rate = e.peak
            self.film = self.state_type(e.bed, e.dx, pos, self.rate, self.rim)
            e.attach(self.film)
            f = self.film
            target = '持续' if e.limit is None else f'{e.limit:.3f} mL'
            if getattr(self, 'with_blood', True):
                print(f'种子 {e.seed}  {self.model.geom(e.geom_id).name}  '
                      f'出血点 {np.round(np.r_[f.source_xy, f.source_z], 2)} mm  '
                      f'峰值 {e.peak:.3f} mL/s  总量 {target}  渐增 {e.ramp:g} s')
        self.auto = not self.initial_manual
        self.pump = False
        self.stop_time = self.stop if self.auto else None
        self.gap = self.initial_gap
        self.fixed_z = None
        self.next_target = 0.
        self.total_reward = 0.
        super().clear_effect()
        f = self.film
        xy = self.initial_tip if self.initial_tip is not None else f.source_xy
        if np.any(np.abs(xy) > f.half):
            raise ValueError('吸口坐标超出开口范围。')
        self.tip = np.r_[np.asarray(xy, dtype=float), self.rim+15.]
        if self.auto and self.initial_tip is None:
            self.tip[:2] = [f.half*.53, -f.half*.2]
        else:
            self.tip[2] = f.height_at(self.tip[:2])+self.gap
        self.previous = self.tip.copy()
        self.target = self.tip[:2].copy()
        self._place_tool()
        self._metrics(0., 0., 0., 0., False)

    def _place_tool(self):
        import mujoco as mj
        target = (self.tip+self.origin)*.001
        if self.piper:
            self.piper.place(self.data, 1, target)
        else:
            self.data.mocap_pos[self.tool_id] = target
        color = [.04, .95, .84, 1.] if self.pump else [1., .53, .085, 1.]
        for name in ('suction_light', 'suction_band'):
            self.model.geom(name).rgba[:] = color
        mj.mj_forward(self.model, self.data)

    def command(self, x, y, z=None, pump=True):
        """Manual control in mm. XY from opening centre, absolute world Z or surface follow."""
        if not np.isfinite([x, y]).all() or (z is not None and not np.isfinite(z)):
            raise ValueError('吸口位置必须为有限数值。')
        xy = np.clip([x, y], -self.film.half, self.film.half)
        height = self.film.height_at(xy)+self.gap if z is None else z
        if self.piper:
            # Reject an unreachable manual command before changing pump/control state.
            self.piper.place(self.data, 1, (np.r_[xy,height]+self.origin)*.001)
        self.auto = False
        self.stop_time = None
        self.pump = bool(pump)
        self.fixed_z = z
        self.tip[:2] = xy
        self.tip[2] = height
        self._place_tool()

    def _autopilot(self, dt):
        f = self.film
        if f.time+1e-9 < self.start:
            self.pump = False
            return
        self.pump = True
        # A demonstration oracle using ground truth, not a learned vision policy.
        if self.initial_tip is None and f.time+1e-9 >= self.next_target:
            density = gaussian_filter(f.depth, max(1., self.radius*.33/f.dx))
            scores = density*np.minimum(1., f.depth/.35)
            # Prefer finishing a nearby pool over oscillating between two pools.
            near = ((f.axis[:, None]-self.tip[1])**2 +
                    (f.axis[None, :]-self.tip[0])**2 < (.8*self.radius)**2)
            scores[near] *= 2.5
            if scores.max() > 1e-6 and f.volume_ml > .0001:
                row, col = np.unravel_index(scores.argmax(), scores.shape)
                self.target = f.axis[[col, row]]
            self.next_target = f.time+.2
        delta = self.target-self.tip[:2]
        step = delta*min(1., 140*dt/max(np.linalg.norm(delta), 1e-9))
        xy = self.tip[:2]+step
        # Raise the tube before traversing a ridge instead of jumping in Z.
        heights = f.sample(f.bed, np.array([xy-step*.5, xy]))
        col, row = f.indices(xy)
        clearance = max(heights.max(), f.bed[row, col])+self.gap
        z = max(f.height_at(xy)+self.gap, clearance)
        self.tip[2] += np.clip(z-self.tip[2], -220*dt, 240*dt)
        if self.tip[2] >= clearance-1e-8:
            self.tip[:2] = xy

    def advance_auxiliary(self, dt, inside):
        """Advance optional effects with the same tool position and time step."""

    def advance(self, n):
        import mujoco as mj
        f = self.film
        suction_before, emitted_before = f.sucked_ml, f.emitted_ml
        duration = n*self.model.opt.timestep
        integral, collision = 0., False
        while n > 0:
            # At most 10 ms between updates to the tip and fluid.
            batch = min(n, 5)
            dt = batch*self.model.opt.timestep
            if self.auto:
                self._autopilot(dt)
            elif self.fixed_z is None:
                self.tip[2] = f.height_at(self.tip[:2])+self.gap
            if self.stop_time is not None and f.time+1e-9 >= self.stop_time:
                self.bleeding = False
                self.stop_time = None
            if self.episodes:
                f.rate = self.episodes.step_rate(dt, self.bleeding, f.emitted_ml)
            f.bleeding = self.bleeding and f.rate > 0
            f.advance(dt)
            if (self.episodes and self.episodes.limit is not None and
                    f.emitted_ml >= self.episodes.limit-1e-12):
                self.bleeding = f.bleeding = False
            x, y = f.indices(self.tip[:2])
            inside = self.tip[2] <= f.bed[y, x]
            collision |= inside
            if self.pump and not inside:
                f.suction(self.tip, self.radius, self.flow*dt)
            self.advance_auxiliary(dt, inside)
            integral += f.volume_ml*dt
            n -= batch
        self._place_tool()
        mj.mj_step(self.model, self.data, nstep=round(duration/self.model.opt.timestep))
        self._metrics(duration, f.sucked_ml-suction_before, f.emitted_ml-emitted_before,
                      integral, collision)

    def _metrics(self, dt, removed, emitted, integral, collision):
        f = self.film
        delta = self.tip-self.previous
        # V_ref = 1 mL. Motion cost normalizes speed by 100 mm/s.
        motion = float(delta@delta)/(100**2*dt) if dt else 0.
        reward = removed - .05*integral - .5*float(collision)*dt - .002*motion
        self.total_reward += reward
        self.metrics = dict(time_s=f.time, dt_s=dt, x_mm=self.tip[0], y_mm=self.tip[1],
                            z_world_mm=self.tip[2], dx_mm=delta[0], dy_mm=delta[1],
                            dz_mm=delta[2], pump=int(self.pump), bleeding=int(self.bleeding),
                            automatic=int(self.auto), contact=int(collision),
                            emitted_step_ml=emitted, suction_step_ml=removed,
                            emitted_ml=f.emitted_ml, suction_ml=f.sucked_ml,
                            remaining_ml=f.volume_ml, overflow_ml=f.overflow_ml,
                            balance_error_ml=f.emitted_ml-f.sucked_ml-f.volume_ml-f.overflow_ml,
                            reward=reward, total_reward=self.total_reward)
        if self.episodes:
            e = self.episodes
            self.metrics.update(seed=e.seed, source_geom=self.model.geom(e.geom_id).name,
                                source_x_mm=f.source_xy[0], source_y_mm=f.source_xy[1],
                                source_z_world_mm=f.source_z, peak_ml_s=e.peak, ramp_s=e.ramp,
                                target_ml=e.limit, rate_ml_s=emitted/dt if dt else 0.)
        self.previous = self.tip.copy()

    def report(self):
        m = self.metrics
        print(f"{m['time_s']:.2f} s  出血 {m['emitted_ml']:.4f} mL  "
              f"吸走 {m['suction_ml']:.4f} mL  剩余 {m['remaining_ml']:.4f} mL  "
              f"溢出 {m['overflow_ml']:.4f} mL  守恒误差 {m['balance_error_ml']:.2g} mL  "
              f"累计奖励 {m['total_reward']:.4f}")
