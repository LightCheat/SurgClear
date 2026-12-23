"""Offline attribution of old-guard rejections to its dilated grid witnesses."""

import math

import mujoco as mj
import numpy as np

from simulation.static_task import initialize
from trajectory_collection.trajectory_schema import dump, load, rows

from .collect import Robot
from .safety import EX, OUT, TISSUE, Surface


def witness(c, d, surface):
    g = c.guard
    tip = d.site("suction_tip")
    pitch = min(g.dx, 1.0)
    ids = []
    for i in g.tool:
        ids.extend([int(i)] * (math.ceil(2000 * c.m.geom_size[i, 1] / pitch) + 1))
    pts = g.points @ tip.xmat.reshape(3, 3).T + 1000 * tip.xpos - g.origin
    last = g.heights.shape[-1] - 1
    x, y = np.rint((pts[:, :2] + g.half) / g.dx).astype(int).clip(0, last).T
    clearance = pts[:, 2] - g.margins - g.heights[g.layers, y, x]
    idx = int(clearance.argmin())
    i = ids[idx]
    radius = math.ceil((1000 * c.m.geom_size[i, 0] + pitch / 2) / g.dx + 1)
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    valid = xx**2 + yy**2 <= radius**2
    a, b = yy[valid] + y[idx], xx[valid] + x[idx]
    inside = (a >= 0) & (a <= last) & (b >= 0) & (b <= last)
    z = np.full(a.shape, float(g.rim))
    z[inside] = c.scene.film.bed[a[inside], b[inside]]
    j = int(z.argmax())
    hit = int(c.scene.tissue_hits[a[j], b[j]]) if inside[j] else -1
    tissue = surface.records[hit]["name"] if hit >= 0 else "abdominal_lining/rim"
    surface.reset()
    low, _, high, arm, organ, unknown, _ = surface.query(d.geom_xpos, d.geom_xmat)
    return dict(
        grid_part=surface.records[i]["name"],
        grid_tissue=tissue,
        grid_gap_m=float(clearance[idx] / 1000),
        surface_pair=surface.pair(arm, organ),
        surface_lower_m=low,
        surface_upper_m=high if arm >= 0 else None,
        unresolved=bool(unknown),
        tip=tip.xpos.tolist(),
    )


def run():
    c = Robot(TISSUE, seed=0, kind="clean", seconds=75)
    surface = Surface(c)
    original = c.guard.ensure_safe
    failures = []
    caught = []

    def hook(d):
        try:
            return original(d)
        except Exception:
            caught.append(witness(c, d, surface))
            raise

    c.guard.ensure_safe = hook
    for folder in sorted((EX / "rejected").glob("episode_??????")):
        if not (folder / "metrics.json").exists():
            continue
        cfg = load(folder / "scenario.yaml")
        events = []
        for r in rows(folder / "trajectory.jsonl"):
            result = r["tool_response"]
            cmd = r["tool_call"]
            if result.get("ok", True) or cmd["name"] == "check_motion_status":
                continue
            if cmd["name"] not in ("move_to_pose", "move_relative", "retreat"):
                continue
            initialize(c, cfg)
            for arm, params in zip(["left", "right"], c.scene.piper.arms, strict=True):
                q, v, _, ctrl = params
                state = r["observation"]["robot_state"]["arms"][arm]
                c.d.qpos[q] = state["position_rad"]
                c.d.qvel[v] = state["velocity_rad_s"]
                c.d.ctrl[ctrl] = state["position_rad"]
            c.d.time = c.scene.film.time = r["sim_time"]
            c.hold = c.d.qpos[c.planner.q].copy()
            mj.mj_forward(c.m, c.d)
            caught.clear()
            reproduced = getattr(c, cmd["name"])(**cmd["arguments"])
            proof = caught[-1] if caught else witness(c, c.planner.scratch, surface)
            matched = (
                result["code"] == reproduced["code"]
                and result["failure_stage"] == reproduced.get("failure_stage")
                and abs(result["elapsed_s"] - reproduced["elapsed_s"]) < 1e-8
                and abs(result.get("clearance_m", 0) - reproduced.get("clearance_m", 0)) < 1e-7
            )
            events.append(
                dict(
                    episode=folder.name,
                    step=r["step_id"],
                    phase=result["failure_stage"],
                    code=result["code"],
                    matched=matched,
                    witness=proof if matched else None,
                )
            )
        if events:
            dump(folder / "risk_attribution.json", events)
            failures.extend(events)
    dump(OUT / "risk_attribution.json", failures)
    print(len(failures), sum(e["matched"] for e in failures))


if __name__ == "__main__":
    run()
