"""Non-dataset fixtures for signed contact, swept clearance, and controller interception."""

import numpy as np

from simulation.control import PiperController
from simulation.static_task import initialize, materialize

from .safety import OUT, TISSUE, Monitor, Surface, dump, geometry


def main():
    c = PiperController(TISSUE, seed=0, kind="clean", seconds=75)
    monitor = Monitor(c)
    s = monitor.surface
    dump(OUT / "inventory.json", s.inventory)
    cases = []

    def record(name, expected, actual, **info):
        result = dict(
            name=name, expected=expected, actual=actual, passed=actual == expected, **info
        )
        print(result, flush=True)
        cases.append(result)
        dump(OUT / "fixtures.json", cases)

    m, d = c.m, c.d
    pos, mat = d.geom_xpos.copy(), d.geom_xmat.copy()

    def sample(det, part, point, rot=None, reset=True):
        if reset:
            det.reset()
        pos[:] = d.geom_xpos
        mat[:] = d.geom_xmat
        pos[part] = point
        mat[part] = (np.eye(3) if rot is None else rot).ravel()
        a, b, u, i, j, unknown, _ = det.query(pos, mat)
        status = (
            "indeterminate"
            if unknown
            else "penetration"
            if u < -1e-6
            else "contact"
            if a <= 1e-6
            else "clear"
        )
        return status, dict(
            pair=det.pair(i, j), lower_mm=a * 1000, upper_mm=u * 1000, sweep_mm=b * 1000
        )

    # Probe an extreme tissue vertex. The full flat mouth is tangent to the actual mesh.
    peaks = []
    for gid in range(211, 234):
        verts, _ = geometry(m, d, gid)
        peaks.append(verts[verts[:, 2].argmax()])
    peak = max(peaks, key=lambda v: v[2])
    for dz, expected in [(0, "contact"), (-0.0007, "penetration")]:
        actual, info = sample(s, 486, peak + [0, 0, m.geom_size[486, 1] + dz])
        record("管口与实际组织" + ("接触" if dz == 0 else "穿透"), expected, actual, **info)
    wall = Surface(c, {109})
    x = d.geom_xpos[109, 0] - m.geom_size[109, 0]
    for id_, label in [(486, "管侧壁"), (489, "斜杆"), (490, "手柄"), (491, "连接环")]:
        actual, info = sample(wall, id_, [x - m.geom_size[id_, 0], 0, 0.916])
        record(label + "与腹壁相切", "contact", actual, **info)
    points = [[x + v, 0, 0.916] for v in [-0.007, 0, 0.009]]
    statuses = [sample(wall, 486, p, reset=i == 0)[0] for i, p in enumerate(points)]
    record("中间穿壁", ["clear", "penetration", "clear"], statuses)
    sample(wall, 486, points[0])
    status, info = sample(wall, 486, points[-1], reset=False)
    record(
        "端点均安全的跨步穿壁",
        "reject",
        "reject" if status == "clear" and info["sweep_mm"] <= 0 else "missed",
        **info,
    )
    status, info = sample(wall, 481, [x, 0, 0.916])
    record("末端包围体与腹壁重叠", "indeterminate", status, **info)

    scene = materialize(c, 290000, pools=1)
    contact = c.scene.surface.pick(np.array([-0.038, 0.027, 1.10]), np.array([0.0, 0.0, -1.0]))
    scene["pools"] = [dict(contact, volume_ml=0.09, sigma_mm=3.0)]
    initialize(c, scene)
    monitor.start()
    for p in ([-0.038, 0.027, 0.975], [-0.038, 0.027, 0.924]):
        assert c.move_to_pose(p, speed_m_s=0.075)["ok"]
    assert (
        c.set_suction(True)["ok"]
        and c.wait(0.6)["ok"]
        and c.set_suction(False)["ok"]
        and c.retreat()["ok"]
    )
    stats = monitor.end(OUT, "test_")
    record(
        "正常接近并吸引",
        "clear+flow",
        "clear+flow"
        if not stats["events"] and stats["swept_lower_m"] > 0 and c.scene.film.sucked_ml > 0
        else "failed",
        states=stats["states"],
        removed_ml=c.scene.film.sucked_ml,
    )
    monitor.start()
    start = d.time
    result = c.move_to_pose(contact["position"], speed_m_s=0.075)
    stats = monitor.end(OUT, "blocked_")
    record(
        "危险目标预检拦截",
        "preflight",
        result.get("failure_stage") if d.time == start and not result["ok"] else "missed",
        code=result["code"],
        events=stats["events"],
    )
    if not all(c["passed"] for c in cases):
        raise ValueError("detector tests failed")


if __name__ == "__main__":
    main()
