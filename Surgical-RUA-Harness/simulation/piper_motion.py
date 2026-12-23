"""Cartesian trajectory planning and independent motion guards for the right PiPER."""

import math

import mujoco as mj
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial.transform import Rotation

MAX_SPEED = 0.08
MAX_ANGULAR = 0.8
MAX_JOINT = 1.2
MIN_CLEARANCE = 0.001
MAX_TILT = math.radians(12)
DEFAULT_SPEED = 0.055


class Rejected(Exception):
    def __init__(self, code, **detail):
        super().__init__(code)
        self.code, self.detail = code, detail


def tcp(data):
    site = data.site("suction_tip")
    # MuJoCo supplies an orthonormal rotation. Avoid projecting it back onto SO(3)
    # thousands of times per trajectory.
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, site.xmat)
    return site.xpos.copy(), Rotation.from_quat(quat[[1, 2, 3, 0]])


def pose_dict(position, rotation):
    return dict(
        frame="world",
        position_m=position.tolist(),
        quaternion_wxyz=np.roll(rotation.as_quat(), 1).tolist(),
    )


class MotionGuard:
    """Check the physical robot and the noncolliding visual cannula against static geometry."""

    def __init__(self, scene):
        m, f = scene.model, scene.film
        self.model = m
        self.origin = scene.origin.copy()
        self.half, self.dx, self.rim = f.half, f.dx, scene.rim
        self.low = (self.origin + [-f.half + 5, -f.half + 5, f.bed.min()]) / 1000
        self.high = (self.origin + [f.half - 5, f.half - 5, scene.rim + 70]) / 1000
        self.q, _, self.bounds, _ = scene.piper.arms[1]
        self.tool = np.flatnonzero(m.geom_bodyid == m.body("suction_tool").id)
        self.other = np.flatnonzero(m.geom_bodyid == m.body("cautery").id)
        self.reach = m.geom_rbound[self.tool, None] + m.geom_rbound[self.other]

        # Sample actual tool cylinders in their local frame. Dilate the terrain by
        # each radius, half a sample pitch and grid rounding, including the rim.
        points, margins, maps, radii = [], [], {}, []
        for geom in self.tool:
            radius, half = 1000 * m.geom_size[geom, :2]
            axis = Rotation.from_quat(np.roll(m.geom_quat[geom], -1)).as_matrix()[:, 2]
            pitch = min(f.dx, 1.0)
            n = math.ceil(2 * half / pitch) + 1
            points.extend(1000 * m.geom_pos[geom] + np.linspace(-half, half, n)[:, None] * axis)
            r = math.ceil((radius + pitch / 2) / f.dx + 1)
            if r not in maps:
                yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
                maps[r] = maximum_filter(
                    f.bed, footprint=xx * xx + yy * yy <= r * r, mode="constant", cval=scene.rim
                )
            # The mouth is flat. Its worst vertical extent follows the allowed tilt.
            margins.extend(
                [radius * math.sin(MAX_TILT) if abs(axis[2]) > 0.999 and half else radius] * n
            )
            radii.extend([r] * n)
        self.points = np.array(points)
        self.margins = np.array(margins)
        self.heights = np.stack(list(maps.values()))
        self.layers = np.array([list(maps).index(i) for i in radii])

    def check_goal(self, position, rotation):
        if np.any(position < self.low) or np.any(position > self.high):
            raise Rejected("workspace_limit")
        if rotation.as_matrix()[2, 2] < math.cos(MAX_TILT):
            raise Rejected("tilt_limit")

    def _clearance(self, tip_mm, rot):
        pts = self.points @ rot.T + tip_mm
        x, y = np.rint((pts[:, :2] + self.half) / self.dx).astype(int).T
        last = self.heights.shape[-1] - 1
        surface = self.heights[self.layers, y.clip(0, last), x.clip(0, last)]
        return float((pts[:, 2] - self.margins - surface).min() / 1000)

    def inspect(self, data):
        m = self.model
        site = data.site("suction_tip")
        clearance = self._clearance(1000 * site.xpos - self.origin, site.xmat.reshape(3, 3))
        contacts = [["suction_tool", "tissue_or_rim"]] if clearance <= 0 else []
        for contact in data.contact:
            if contact.dist <= 0:
                contacts.append([m.body(m.geom_bodyid[g]).name for g in contact.geom])
        # Both tool meshes are visual-only in the demo MJCF.
        diff = data.geom_xpos[self.tool, None] - data.geom_xpos[self.other]
        pairs = np.nonzero(
            np.einsum("ijk,ijk->ij", diff, diff) < (self.reach + max(MIN_CLEARANCE, clearance)) ** 2
        )
        for i, j in zip(*pairs, strict=True):
            dist = mj.mj_geomDistance(
                m, data, self.tool[i], self.other[j], max(MIN_CLEARANCE, clearance), None
            )
            clearance = min(clearance, dist)
            if dist <= 0:
                contacts.append(["suction_tool", "cautery"])
                break
        return dict(
            collision=bool(contacts),
            contacts=contacts,
            clearance_m=clearance,
            unsafe=bool(contacts or clearance < MIN_CLEARANCE),
        )

    def ensure_safe(self, data):
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise Rejected("invalid_state")
        status = self.inspect(data)
        if status["unsafe"]:
            raise Rejected("collision" if status["collision"] else "clearance_limit", **status)
        if np.any(data.qpos[self.q] < self.bounds[0]) or np.any(data.qpos[self.q] > self.bounds[1]):
            raise Rejected("joint_limit")
        self.check_goal(*tcp(data))
        return status["clearance_m"]


class Planner:
    """Seed each bounded damped inverse-Jacobian solve from the preceding waypoint."""

    def __init__(self, scene):
        self.model = scene.model
        self.q, self.v, self.limits, self.act = scene.piper.arms[1]
        self.guard = MotionGuard(scene)
        self.scratch = mj.MjData(self.model)
        self.endpoint_margin_m = 0.0
        self.jac = np.zeros((6, self.model.nv))
        self.site = self.model.site("suction_tip").id
        self.dt = self.model.opt.timestep
        self.batch = max(1, round(0.01 / self.dt))

    def _solve(self, position, rotation):
        m, d = self.model, self.scratch
        for _ in range(24):
            mj.mj_fwdPosition(m, d)
            p, r = tcp(d)
            dp, dr = position - p, (rotation * r.inv()).as_rotvec()
            if np.linalg.norm(dp) < 1.0e-7 and np.linalg.norm(dr) < 1.0e-6:
                self.guard.ensure_safe(d)
                return d.qpos[self.q]
            mj.mj_jacSite(m, d, self.jac[:3], self.jac[3:], self.site)
            j = self.jac[:, self.v]
            j[3:] *= 0.18
            residual = np.r_[dp, 0.18 * dr]
            dq = j.T @ np.linalg.solve(j @ j.T + 1.0e-6 * np.eye(6), residual)
            d.qpos[self.q] = np.clip(
                d.qpos[self.q] + dq / max(1.0, abs(dq).max() / 0.1), *self.limits
            )
        raise Rejected("ik_unreachable")

    def plan(self, data, position, rotation, speed, available):
        self.guard.check_goal(position, rotation)
        p0, r0 = tcp(data)
        delta = position - p0
        turn = (rotation * r0.inv()).as_rotvec()
        # Smoothstep has peak slope 1.5 and peak absolute second derivative 6.
        # A short stroke can excite the servo even when its nominal speed is low.
        distance, angle = np.linalg.norm(delta), np.linalg.norm(turn)
        duration = max(
            1.5 * distance / (0.9 * speed),
            1.5 * angle / (0.9 * MAX_ANGULAR),
            min(0.4, 1.5 * distance / (0.7 * speed)),
            math.sqrt(6 * distance / 0.35),
            math.sqrt(6 * angle / 3.0),
        )
        tick = self.batch * self.dt
        n = max(1, math.ceil(duration / tick))
        if n * tick > available + 1.0e-9:
            raise Rejected("episode_limit")
        mj.mj_copyData(self.scratch, self.model, data)
        path = [data.qpos[self.q]]
        for u in np.linspace(0.0, 1.0, n + 1)[1:]:
            alpha = u * u * (3 - 2 * u)
            path.append(self._solve(p0 + alpha * delta, Rotation.from_rotvec(alpha * turn) * r0))
        if self.endpoint_margin_m:
            planned = self.guard.inspect(self.scratch)
            if planned["clearance_m"] < MIN_CLEARANCE + self.endpoint_margin_m:
                raise Rejected("clearance_limit", **planned)
        path = np.array(path)
        rate = np.max(abs(np.diff(path, axis=0))) / tick
        steps = max(self.batch, math.ceil(self.batch * rate / (0.9 * MAX_JOINT)))
        if n * steps * self.dt > available + 1.0e-9:
            raise Rejected("episode_limit")
        return path, steps
