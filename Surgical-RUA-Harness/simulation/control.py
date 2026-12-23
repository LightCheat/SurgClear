"""Single-owner, synchronous MuJoCo adapter. Only this adapter advances its scene."""

from copy import deepcopy
from numbers import Real

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .environment import make_scenario
from .piper_motion import (
    DEFAULT_SPEED,
    MAX_ANGULAR,
    MAX_JOINT,
    MAX_SPEED,
    MAX_TILT,
    MIN_CLEARANCE,
    Planner,
    Rejected,
    pose_dict,
    tcp,
)


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and -1e100 < x < 1e100


def _vector(x, n):
    if (
        not isinstance(x, (list, tuple, np.ndarray))
        or (isinstance(x, np.ndarray) and x.ndim != 1)
        or len(x) != n
        or not all(map(_finite, x))
    ):
        raise Rejected("invalid_argument")
    return np.array(x, dtype=float)


class PiperController:
    """Drive a position-actuated right arm and the simulator's original GridBlood film."""

    def __init__(self, tissue=None, *, seed=40, seconds=20.0, difficulty="hard", kind="blood"):
        if kind not in ("clean", "blood"):
            raise ValueError("控制场景仅支持 blood 或 clean")
        s = self.scene = make_scenario(
            tissue, seed, seconds=seconds, difficulty=difficulty, kind=kind, piper=True
        )
        self.m, self.d = s.model, s.data
        self.planner = Planner(s)
        self.guard = self.planner.guard
        self.dt = self.planner.dt
        # Simulation-only servo tuning. Gravity compensation is already in the MJCF.
        self.m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        a = self.planner.act
        self.kp = np.array([1250.0, 1500.0, 950.0, 130.0, 160.0, 70.0])
        self.kd = np.array([30.0, 34.0, 23.0, 2.6, 3.5, 1.35])
        self.m.actuator_gainprm[a, 0] = self.kp
        self.m.actuator_biasprm[a, 1] = -self.kp
        self.m.actuator_biasprm[a, 2] = -self.kd
        self.m.dof_frictionloss[self.planner.v] = 0.0
        self.revision = 0
        self.episode = 0
        self.on_step = None
        self._initialize()

    def _initialize(self):
        s = self.scene
        s.auto = False
        s.torch[:] = [-93, 74, s.rim + 70]
        s.piper.place(self.d, 0, (s.torch + s.origin) / 1000)
        mj.mj_forward(self.m, self.d)
        self.guard.ensure_safe(self.d)
        self.home_z = float(tcp(self.d)[0][2])
        self.hold = self.d.qpos[self.planner.q].copy()
        self.level = 1.0
        self._switch(False)
        self.last_removed = 0.0
        self.path_m = 0.0
        self.episode += 1
        self.revision += 1
        self.last = self._reply(action="idle", elapsed_s=0.0, removed_ml=0.0)

    def reset(self, seed=None):
        """Host-only reset, deliberately excluded from the agent registry."""
        self.scene.reset(seed)
        self._initialize()

    def _reply(self, code="ok", **fields):
        return dict(
            ok=code == "ok", code=code, timestamp=float(self.d.time), episode=self.episode, **fields
        )

    def _switch(self, enabled):
        s = self.scene
        if s.pump != enabled:
            self.revision += 1
        s.pump = enabled
        for name in ("suction_light", "suction_band"):
            self.m.geom(name).rgba[:] = [0.04, 0.95, 0.84, 1] if enabled else [1, 0.53, 0.085, 1]

    def get_tcp_pose(self):
        return self._reply(**pose_dict(*tcp(self.d)))

    def get_robot_state(self):
        arms = {}
        for name, (q, v, limits, _) in zip(("left", "right"), self.scene.piper.arms, strict=True):
            arms[name] = dict(
                names=[f"{name}_joint{i}" for i in range(1, 7)],
                position_rad=self.d.qpos[q].tolist(),
                velocity_rad_s=self.d.qvel[v].tolist(),
                limits_rad=limits.tolist(),
            )
        return self._reply(
            arms=arms,
            controlled_arm="right",
            tcp=pose_dict(*tcp(self.d)),
            remaining_s=max(0.0, self.scene.duration - self.d.time),
            limits=dict(
                workspace_m=[self.guard.low.tolist(), self.guard.high.tolist()],
                speed_m_s=MAX_SPEED,
                angular_rad_s=MAX_ANGULAR,
                joint_rad_s=MAX_JOINT,
                tilt_rad=MAX_TILT,
                clearance_m=MIN_CLEARANCE,
            ),
            suction=self.get_suction_state(),
            collision=self.check_collision(),
        )

    def check_collision(self):
        return self._reply(**self.guard.inspect(self.d))

    def check_motion_status(self):
        return deepcopy(self.last)

    def get_suction_state(self):
        s = self.scene
        return self._reply(
            enabled=s.pump,
            level=self.level,
            capacity_ml_s=s.flow * self.level if s.pump else 0.0,
            max_capacity_ml_s=s.flow,
            radius_m=s.radius / 1000,
            total_removed_ml=float(s.film.sucked_ml),
            last_removed_ml=self.last_removed,
        )

    def set_suction_level(self, level):
        if not _finite(level) or not 0 <= level <= 1:
            return self._reply("invalid_argument")
        self.level = float(level)
        if not self.level:
            self._switch(False)
        return self.get_suction_state()

    def set_suction(self, enabled):
        if type(enabled) is not bool:
            return self._reply("invalid_argument")
        if enabled:
            try:
                self.guard.ensure_safe(self.d)
                if not self.level:
                    raise Rejected("zero_level")
                if self.d.time + self.dt > self.scene.duration + 1e-9:
                    raise Rejected("episode_limit")
            except Rejected as exc:
                self._switch(False)
                return self._reply(exc.code, **exc.detail)
        self._switch(enabled)
        return self.get_suction_state()

    def move_to_pose(self, position_m, quaternion_wxyz=None, speed_m_s=DEFAULT_SPEED):
        return self._execute("move_to_pose", position_m, quaternion_wxyz, speed_m_s)

    def move_relative(self, delta_m, speed_m_s=DEFAULT_SPEED):
        return self._execute("move_relative", delta_m, None, speed_m_s)

    def retreat(self, speed_m_s=DEFAULT_SPEED):
        self._switch(False)
        p, _ = tcp(self.d)
        p[2] = max(p[2], self.home_z)
        return self._execute("retreat", p, None, speed_m_s)

    def wait(self, duration_s):
        return self._execute("wait", duration=duration_s)

    def _execute(self, action, vector=None, quaternion=None, speed=None, duration=None):
        s = self.scene
        start, before = float(self.d.time), float(s.film.sucked_ml)
        available = s.duration - start
        self.peaks = np.zeros(3)
        self.minimum = None
        self.speed_limit = MAX_SPEED
        goal = None
        code, detail = "ok", {}
        stage = "validation"
        try:
            self.minimum = self.guard.ensure_safe(self.d)
            if action == "wait":
                if not _finite(duration) or duration < self.dt:
                    raise Rejected("invalid_argument")
                if duration > available + 1.0e-9:
                    raise Rejected("episode_limit")
                stage = "execution"
                for _ in range(round(duration / self.dt)):
                    self._step(self.hold)
            else:
                if not _finite(speed) or not 0.002 <= speed <= MAX_SPEED:
                    raise Rejected("speed_limit")
                self.speed_limit = float(speed)
                p0, r = tcp(self.d)
                p = _vector(vector, 3)
                if action == "move_relative":
                    p += p0
                if quaternion is not None:
                    q = _vector(quaternion, 4)
                    if abs(np.linalg.norm(q) - 1) > 0.001:
                        raise Rejected("invalid_quaternion")
                    r = Rotation.from_quat(np.roll(q, -1))
                goal = p, r
                stage = "preflight"
                path, steps = self.planner.plan(self.d, p, r, speed, available)
                stage = "execution"
                for a, b in zip(path[:-1], path[1:], strict=True):
                    dq = (b - a) / steps
                    for i in range(steps):
                        self._step(a + i * dq, dq / self.dt)
                self.hold = path[-1].copy()
                self.d.ctrl[self.planner.act] = self.hold
                # Include braking in the measured error, duration and flow budget.
                for _ in range(round(0.25 / self.dt)):
                    if self._settled(p, r):
                        break
                    if self.d.time + self.dt > s.duration + 1.0e-9:
                        raise Rejected("episode_limit")
                    self._step(self.hold)
                if not self._settled(p, r):
                    raise Rejected("tracking_error")
        except Rejected as exc:
            code, detail = exc.code, dict(failure_stage=stage, **exc.detail)
        finally:
            # Account for any preceding accepted substeps before disarming.
            self._flush()
            if code != "ok" or self.d.time + self.dt > s.duration + 1.0e-9:
                self._switch(False)
        actual, rotation = tcp(self.d)
        if goal is not None:
            detail.update(
                target=pose_dict(*goal),
                position_error_m=float(np.linalg.norm(actual - goal[0])),
                angle_error_rad=float((goal[1] * rotation.inv()).magnitude()),
            )
        elapsed = float(self.d.time - start)
        self.last_removed = float(s.film.sucked_ml - before)
        self.last = self._reply(
            code,
            action=action,
            elapsed_s=elapsed,
            mean_flow_ml_s=self.last_removed / elapsed if elapsed else 0.0,
            tcp=pose_dict(actual, rotation),
            removed_ml=self.last_removed,
            total_removed_ml=float(s.film.sucked_ml),
            pump=s.pump,
            min_clearance_m=self.minimum,
            peak_speed_m_s=float(self.peaks[0]),
            peak_angular_rad_s=float(self.peaks[1]),
            peak_joint_rad_s=float(self.peaks[2]),
            **detail,
        )
        return self.check_motion_status()

    def _settled(self, p, r):
        x, rot = tcp(self.d)
        return (
            np.linalg.norm(x - p) < 0.00015
            and (rot * r.inv()).magnitude() < 0.001
            and np.max(abs(self.d.qvel[self.planner.v])) < 0.003
        )

    def _step(self, desired, velocity=0.0):
        d, m, arm = self.d, self.m, self.planner
        # Position actuator with velocity feed-forward. Never assign the live
        # configuration to an IK result. Save one integration step for a hard stop.
        q0, t0 = d.qpos.copy(), d.time
        x0, r0 = tcp(d)
        d.ctrl[arm.act] = np.clip(desired + velocity * self.kd / self.kp, *arm.limits)
        mj.mj_step(m, d)
        mj.mj_fwdPosition(m, d)
        try:
            clearance = self.guard.ensure_safe(d)
            x, r = tcp(d)
            rates = np.array(
                [
                    np.linalg.norm(x - x0) / self.dt,
                    (r * r0.inv()).magnitude() / self.dt,
                    np.max(abs(d.qvel[arm.v])),
                ]
            )
            if np.any(rates > [self.speed_limit, MAX_ANGULAR, MAX_JOINT]):
                raise Rejected("speed_limit", attempted_rates=rates.tolist())
        except Rejected:
            # Reject the unsafe step before advancing the blood or camera clock.
            d.qpos[:], d.time = q0, t0
            d.qvel[:] = 0.0
            self.hold = q0[arm.q]
            d.ctrl[arm.act] = self.hold
            mj.mj_forward(m, d)
            raise
        self.path_m += float(rates[0] * self.dt)
        self.peaks = np.maximum(self.peaks, rates)
        self.minimum = min(self.minimum, clearance)
        self.revision += 1
        if d.time - self.scene.film.time >= arm.batch * self.dt - 1.0e-9:
            self._flush()

    def _flush(self):
        if self.d.time - self.scene.film.time < self.dt / 2:
            return
        self.scene.advance_blood(self.level)
        if self.on_step is not None:
            try:
                self.on_step()
            except Exception:
                self._switch(False)
                self.hold = self.d.qpos[self.planner.q]
                self.d.ctrl[self.planner.act] = self.hold
                raise
