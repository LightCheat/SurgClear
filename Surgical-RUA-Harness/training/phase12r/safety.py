"""Independent static-surface audit. Hook the live guard after integration, before rollback."""

import ctypes as ct
import subprocess
import weakref
from pathlib import Path

import mujoco as mj
import numpy as np

from simulation.environment import ROOT
from simulation.piper_motion import Rejected
from trajectory_collection.trajectory_schema import dump

HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs/sft_v2"
EX = ROOT / "expert_dataset/expert_v2"
DATA = ROOT / "sft_dataset/sft_v2"
CHECKPOINT = ROOT / "checkpoints/blood_unet.pt"
TISSUE = ROOT.parent / "TissueLab/asset/20261214_020106/mujoco/scene.xml"
LIB = ROOT / ".runtime/surface_v2.so"
for folder in (
    OUT,
    EX / "manifests",
    EX / "accepted",
    EX / "rejected",
    EX / "reports",
    EX / "staging",
):
    folder.mkdir(parents=True, exist_ok=True)


def compile_lib():
    src = HERE / "surface.cpp"
    if not LIB.exists() or LIB.stat().st_mtime_ns < src.stat().st_mtime_ns:
        subprocess.run(
            [
                "g++",
                "-O3",
                "-DNDEBUG",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-Int/usr/include/eigen3",
                str(src),
                "-o",
                str(LIB),
            ],
            check=True,
        )


def engine():
    compile_lib()
    lib = ct.CDLL(str(LIB))
    P, Int, D = ct.c_void_p, ct.c_int, ct.c_double
    lib.create.restype = P
    for fn, args in dict(
        reset=[P],
        build=[P],
        discard=[P],
        triangles=[P, Int, P, P, Int],
        part=[P, Int, Int, P, D, D, D],
        query=[P, P, P, P],
    ).items():
        f = getattr(lib, fn)
        f.argtypes = args
        f.restype = None
    return lib


def geometry(m, d, i):
    box = m.geom_aabb[i]
    if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[i]
        a, b = m.mesh_vertadr[k], m.mesh_faceadr[k]
        pts = m.mesh_vert[a : a + m.mesh_vertnum[k]]
        faces = m.mesh_face[b : b + m.mesh_facenum[k]]
    else:
        corners = np.arange(8)
        pts = box[:3] + box[3:] * (((corners[:, None] >> np.arange(3)) % 2) * 2 - 1)
        faces = []
        for axis in [1, 2, 4]:
            u, v = [i for i in [1, 2, 4] if i != axis]
            for start in (0, axis):
                faces.extend([[start, start + u, start + v], [start + u, start + v, start + u + v]])
    verts = pts @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
    return np.ascontiguousarray(verts, np.float64), np.ascontiguousarray(faces, np.int32)


class Surface:
    def __init__(self, robot, only=None):
        self.lib = engine()
        self.obj = self.lib.create()
        weakref.finalize(self, self.lib.discard, self.obj)
        m, d = robot.m, robot.d
        records = []
        total = 0
        for i in range(m.ngeom):
            body = m.body(m.geom_bodyid[i]).name
            shape = mj.mjtGeom(m.geom_type[i]).name[7:]
            name = m.geom(i).name or f"{body}#{i}"
            mode = "excluded"
            if body in ("mannequin", "tissuelab") and (not only or i in only):
                verts, faces = geometry(m, d, i)
                self.lib.triangles(self.obj, i, verts.ctypes.data, faces.ctypes.data, len(faces))
                total += len(faces)
                mode = "surface" if shape in ("MESH", "BOX") else "outer_box"
            elif body.startswith(("left_", "right_")) or body in ("suction_tool", "cautery"):
                tool = body in ("suction_tool", "cautery")
                if tool and shape not in ("CYLINDER", "SPHERE"):
                    raise ValueError(shape)
                mode = "tool" if tool else "link_envelope"
                radius, half = m.geom_size[i, :2]
                box = m.geom_aabb[i]
                self.lib.part(
                    self.obj,
                    i,
                    int(tool),
                    box.ctypes.data,
                    radius,
                    -1 if shape == "SPHERE" else half,
                    max(m.geom_rbound[i], np.linalg.norm(abs(box[:3]) + box[3:])),
                )
            records.append(
                dict(
                    id=i,
                    body=body,
                    name=name,
                    shape=shape,
                    mode=mode,
                    contype=int(m.geom_contype[i]),
                    conaffinity=int(m.geom_conaffinity[i]),
                    group=int(m.geom_group[i]),
                    size=m.geom_size[i].tolist(),
                )
            )
        if total == 0:
            raise ValueError("empty collision scene")
        self.records = records
        self.inventory = dict(
            geoms=records,
            faces=total,
            exclude=m.exclude_signature.tolist(),
            pairs=int(m.npair),
            timestep=m.opt.timestep,
        )
        self.lib.build(self.obj)
        self.buf = np.empty(7)
        self.args = (
            self.obj,
            d.geom_xpos.ctypes.data,
            d.geom_xmat.ctypes.data,
            self.buf.ctypes.data,
        )
        self.reset()

    def reset(self):
        self.lib.reset(self.obj)

    def query(self, positions=None, rotations=None):
        if positions is None:
            self.lib.query(*self.args)
        else:
            self.lib.query(
                self.obj, positions.ctypes.data, rotations.ctypes.data, self.buf.ctypes.data
            )
        return self.buf

    def pair(self, a, b):
        return [self.records[int(i)]["name"] if i >= 0 else None for i in (a, b)]


class Monitor:
    def __init__(self, robot):
        self.c = robot
        self.surface = Surface(robot)
        self.original = robot.guard.ensure_safe
        self.active = False
        robot.guard.ensure_safe = self.guard

    def start(self):
        self.surface.reset()
        self.log = []
        self.events = []
        self.active = True
        self.last = -1
        self.check()

    def event(self, kind, **info):
        self.events.append(dict(kind=kind, time=self.c.d.time, **info))

    def check(self):
        t = self.c.d.time
        a, b, u, i, j, unresolved, move = self.surface.query()
        self.log.append((t, a, b, u, i, j, move))
        self.last = t
        if unresolved or not np.isfinite(a + b + u + move):
            self.event("uncertified", pair=self.surface.pair(i, j))
        elif a <= 1e-6:
            self.event(
                "penetration" if u < -1e-6 else "contact", pair=self.surface.pair(i, j), upper_m=u
            )
        elif b <= 0:
            self.event("uncertified_sweep", pair=self.surface.pair(i, j))
        else:
            return
        raise Rejected("collision", collision=True)

    def guard(self, d):
        if not self.active:
            return self.original(d)
        live = d is self.c.d
        new = live and d.time > self.last
        try:
            if new:
                self.check()
            return self.original(d)
        except Rejected as exc:
            if new:
                self.event("rollback", code=exc.code)
                self.last = d.time - self.c.dt
                self.surface.reset()
            else:
                self.event(
                    "guard" if live else "forecast",
                    code=exc.code,
                    tip=d.site("suction_tip").xpos.tolist(),
                    contacts=exc.detail.get("contacts", []),
                )
            raise

    def end(self, folder, prefix=""):
        self.active = False
        log = np.asarray(self.log)
        np.save(folder / (prefix + "substeps.npy"), log)
        row = log[log[:, 3].argmin()]
        stats = dict(
            states=len(log),
            expected=1 + round(self.c.d.time / self.c.dt),
            clock_ok=bool(np.allclose(np.diff(log[:, 0]), self.c.dt, atol=1e-10, rtol=0)),
            min_lower_m=float(log[:, 1].min()),
            min_upper_m=float(row[3]) if row[4] >= 0 else None,
            swept_lower_m=float(log[:, 2].min()),
            peak_motion_m=float(log[:, 6].max()),
            pair=self.surface.pair(row[4], row[5]),
            at_s=row[0],
            events=self.events,
        )
        dump(folder / (prefix + "safety.json"), stats)
        return stats
