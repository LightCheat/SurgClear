"""A contact-gated virtual cautery and an independent smoke state in Surgical-RUA."""
import numpy as np

from suction_scene import SuctionScene
from suction_state import GridBlood
from .particles import Emitter, PROFILES, Smoke


def add_cautery(spec, body=None):
    import mujoco as mj

    if body is None:
        body = spec.worldbody.add_body(name='cautery', mocap=True, pos=[0, 0, 1.1])
    body.add_site(name='electrode', size=[.0007]*3, rgba=[0]*4)
    # The contact point is the origin. The narrow probe enters from the left.
    axis = np.array([-1., .24, .95])
    def segment(a, b, r, color, name=None):
        body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_CYLINDER,
                      fromto=np.r_[axis*a, axis*b]*.001, size=[r*.001, 0, 0],
                      rgba=[*color, 1], contype=0, conaffinity=0, group=5)

    steel = [.66, .72, .78]
    ceramic = [.93, .90, .82]
    segment(0, 9, .65, steel)
    segment(9, 15, 1.38, ceramic)
    segment(15, 58, 1.55, [.17, .20, .26])
    segment(58, 200, 4.4, [.1, .21, .42], 'cautery_handle')
    segment(55, 58, 3., steel)
    for x in [61, 64, 67]:
        segment(x, x+1.1, 4.6, ceramic)
    segment(19, 24, 1.76, [.27, .56, .98], 'cautery_lamp')
    body.add_geom(name='cautery_glow', type=mj.mjtGeom.mjGEOM_SPHERE,
                  size=[.00105, 0, 0], group=5, contype=0, conaffinity=0)


class SmokeScene(SuctionScene):
    """All positions are millimetres in the same frame as the suction demos."""

    state_type = GridBlood

    def __init__(self, tissue, *, seed=None, source=None, kind='cut', rate=None,
                 wind=None, fixed=False, extra=(), manual=False, blood=False, start=3.4,
                 end=6.4, reach=68., angle=54., intensity=1., gap=37., tip=None, piper=False):
        self.use_piper = piper
        self.arm_view = 1
        if kind not in PROFILES:
            raise ValueError('烟源类型应为 cut、coag 或 steam。')
        self.with_blood = blood or kind == 'steam'
        self.kind = kind
        self.smoke_rate = rate
        self.wind = wind
        self.fixed = fixed or kind == 'steam'
        self.extra = extra
        self.end = end
        self.reach, self.angle, self.intensity = reach, angle, intensity
        super().__init__(tissue, source, seed=seed, randomize=True, manual=manual,
                         start=start, gap=gap, tip=tip, rate=.105, volume=.6)

    def add_effect(self, spec):
        super().add_effect(spec)
        add_cautery(spec, self.mounts[0] if self.use_piper else None)

    def setup(self, bed, pos):
        if self.use_piper:
            from piper import Pair
            self.piper = Pair(self.model)
        body = self.model.body('cautery').id
        self.cautery_id = self.model.body_mocapid[body]
        self.model.geom_group[self.model.geom_bodyid == body] = 0
        super().setup(bed, pos)
        # An oblique view exposes vertical triangles spanning gaps in the
        # projected blood sheet. Do not draw those triangles across organs.
        self.cliffs = np.ptp(bed.ravel()[self.faces], axis=1) > 4.

    def update_mesh(self):
        super().update_mesh()
        if hasattr(self, 'cliffs'):
            self.model.mesh_face[self.fi][self.cliffs] = 0

    def _surface(self, xy):
        """Obtain the true hit on the selected mesh at a moving XY point."""
        import mujoco as mj
        f = self.film
        if np.max(np.abs(xy)) > f.half:
            return None
        x, y = f.indices(xy)
        geom = self.tissue_hits[y, x]
        if geom < 0:
            return None
        src = np.r_[(self.origin[:2]+xy)/1000, self.rim/1000+.12]
        hit = mj.mj_rayMesh(self.model, self.data, geom, src, np.array([0., 0., -1.]))
        if hit < 0:
            return None
        return np.r_[xy, (src[2]-hit)*1000]

    def clear_effect(self):
        super().clear_effect()
        e, f = self.episodes, self.film
        self.bleeding = self.with_blood
        self.anchor = np.r_[f.source_xy, f.source_z]
        self.contact = self.anchor.copy()
        self.heating = True
        self.automatic_heat = not self.initial_manual
        self.lift = 0.
        self.smoke = Smoke(e.seed, self.wind, self.intensity, self.reach, self.angle)
        rate = self.smoke_rate if self.smoke_rate is not None else self.smoke.rng.uniform(.85, 1.25)
        self.emitters = [Emitter(self.anchor.copy(), self.kind, rate, False)]
        for xy in self.extra:
            point = self._surface(np.asarray(xy))
            if point is None:
                raise ValueError('附加烟源未落在组织上。')
            self.emitters.append(Emitter(point, self.kind, rate*.65, False))
        self.torch = self.contact.copy()
        self.torch[2] += 10. if self.automatic_heat else 0.
        self.visibility = 1.
        self.smoke_return = 0.
        self.blood_return = 0.
        self._sync_torch()
        self._smoke_metrics(0., 0., 0., 1.)
        print(f'烟雾种子 {e.seed}  类型 {self.kind}  目标 {self.anchor.round(2)} mm  '
              f'产烟 {rate:.2f} U/s  气流 {self.smoke.wind.round(1)} mm/s')

    def _sync_torch(self):
        import mujoco as mj
        target = (self.origin+self.torch)/1000
        if self.piper:
            self.piper.place(self.data, 0, target)
        else:
            self.data.mocap_pos[self.cautery_id] = target
        active = self.emitters[0].enabled
        self.model.geom('cautery_lamp').rgba[:] = [1., .47, .06, 1.] if active else [.3,.47,.86,1.]
        self.model.geom('cautery_glow').rgba[:] = [1., .43, .08, 1. if active else 0.]
        mj.mj_forward(self.model, self.data)

    def command_cautery(self, x, y, lift=0., powered=True):
        """Move the virtual tool over a visible tissue point. Lift breaks contact."""
        if not np.isfinite([x, y, lift]).all() or lift < 0.:
            raise ValueError('电刀坐标必须是有限数值，抬升高度须非负。')
        pos = self._surface(np.array([x, y]))
        if pos is None:
            raise ValueError('电刀位置必须落在可见组织表面。')
        if self.piper:
            self.piper.place(self.data, 0, (self.origin+pos+[0.,0.,lift])*.001)
        self.contact = pos
        self.lift = float(lift)
        self.automatic_heat = False
        self.heating = powered
        self.torch = self.contact+[0, 0, self.lift]
        self.emitters[0].enabled = False
        self._sync_torch()

    def _autopilot(self, dt):
        if self.film.time+1e-9 < self.start:
            self.pump = False
            return
        self.pump = True
        if self.initial_tip is not None:
            xy = np.asarray(self.initial_tip)
        else:
            # Intercept the plume above the contact, with clearance for the tool.
            xy = self.contact[:2]+self.smoke.wind*.55+[4., -1.]
            xy = np.clip(xy, -self.film.half, self.film.half)
        z = max(self.contact[2]+self.gap, self.film.height_at(xy)+3.)
        delta = np.r_[xy, z]-self.tip
        following = self.tip+delta*min(1., 115*dt/max(np.linalg.norm(delta), 1e-9))
        following[2] = max(following[2], self.film.height_at(following[:2])+2.)
        self.tip = following

    def advance_auxiliary(self, dt, inside):
        import mujoco as mj
        t = self.film.time
        if self.automatic_heat:
            self.heating = .4 <= t < self.end
            self.lift = 25.*max(0., .4-t)+min(18., 35.*max(0., t-self.end))
            if not self.fixed:
                progress = min(t, self.end)
                offset = np.array([6.*np.sin(progress*1.18), 3.*np.sin(progress*1.67)])
                p = self._surface(self.anchor[:2]+offset)
                if p is not None and abs(p[2]-self.contact[2]) < 1.:
                    self.contact = p
        self.torch = self.contact+[0, 0, self.lift]
        self.emitters[0].position = self.contact.copy()
        if self.kind == 'steam':
            self.torch[2] = self.film.height_at(self.contact[:2])+self.lift
        for emitter in self.emitters:
            emitter.enabled = self.heating and self.lift <= .15
            if emitter.kind == 'steam':
                x, y = self.film.indices(emitter.position[:2])
                emitter.enabled &= self.film.depth[y, x] > .025
                emitter.position[2] = self.film.height_at(emitter.position[:2])
        axis = np.empty(3)
        quat = self.data.body('suction_tool').xquat if self.piper else self.data.mocap_quat[self.tool_id]
        mj.mju_rotVecQuat(axis, np.array([0.,0.,-1.]), quat)
        self.smoke.step(dt, self.emitters, self.tip, self.pump and not inside,
                        terrain=self.film, axis=axis)

    def advance(self, n):
        before = self.smoke.removed, self.smoke.expired, self.smoke.generated, self.visibility
        super().advance(n)
        self._sync_torch()
        self._smoke_metrics(*before)

    def _smoke_metrics(self, removed, expired, generated, last_visibility):
        s, m = self.smoke, self.metrics
        self.visibility = s.visibility(self.anchor)
        gain = self.visibility-last_visibility
        reward = s.removed-removed+.6*gain-.5*m['contact']*m['dt_s']
        self.smoke_return += reward
        self.blood_return += m['reward']
        if not self.with_blood:
            m.update(peak_ml_s=0., target_ml=0.)
        m.update(smoke_generated_u=s.generated, smoke_remaining_u=s.mass,
                 smoke_removed_u=s.removed, smoke_expired_u=s.expired,
                 smoke_generated_step_u=s.generated-generated,
                 smoke_removed_step_u=s.removed-removed, smoke_expired_step_u=s.expired-expired,
                 smoke_balance_error_u=s.generated-s.removed-s.expired-s.mass,
                 smoke_particles=len(s.ids), visibility=self.visibility, visibility_delta=gain,
                 smoke_reward=reward, smoke_return=self.smoke_return, blood_reward=m['reward'],
                 smoke_kind=self.kind, emitting=int(self.emitters[0].enabled),
                 cautery_x_mm=self.torch[0], cautery_y_mm=self.torch[1], cautery_z_mm=self.torch[2],
                 wind_x_mm_s=s.wind[0], wind_y_mm_s=s.wind[1], smoke_rate_u_s=self.emitters[0].rate)
        self.total_reward = self.smoke_return
        m.update(reward=reward, total_reward=self.total_reward, blood_return=self.blood_return)
        if self.piper:
            for i, (arm, site, target) in enumerate([('left','electrode',self.torch),
                                                      ('right','suction_tip',self.tip)]):
                q = self.data.qpos[self.piper.arms[i][0]]
                m.update({f'{arm}_j{j+1}_rad': value for j,value in enumerate(q)})
                err = self.data.site(site).xpos*1000-self.origin-target
                m[arm+'_error_mm'] = np.linalg.norm(err)
            m['piper_contacts'] = self.data.ncon

    def report(self):
        s = self.smoke
        print(f'{s.time:.2f} s  产烟 {s.generated:.3f} U  吸除 {s.removed:.3f} U  '
              f'自然消散 {s.expired:.3f} U  剩余 {s.mass:.3f} U  '
              f'目标可见度 {self.visibility:.1%}  烟雾累计奖励 {self.smoke_return:.3f}')
