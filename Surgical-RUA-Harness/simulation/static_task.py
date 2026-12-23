"""Host-only materialization of randomized pools on the existing triangle sampler."""

import numpy as np

from .environment import ROOT


def materialize(robot, seed, *, pools=0, transport=False):
    s = robot.scene
    rng = np.random.default_rng(seed)
    count = pools or int(rng.integers(1, 4))
    points = []
    for _ in range(count):
        contact = s.surface.sample(rng, None, points, "hard")
        contact.update(
            volume_ml=round(float(rng.uniform(0.08, 0.22)), 6),
            sigma_mm=round(float(rng.uniform(3.0, 6.0)), 4),
        )
        points.append(contact)
    path = s.tissue
    return dict(
        task="static_pools_v1",
        seed=seed,
        duration_s=s.duration,
        endpoint_margin_m=0.00045,
        tissue=str(path.relative_to(ROOT.parent) if path.is_relative_to(ROOT.parent) else path),
        geometry_sha256=s.surface.version,
        transport=transport,
        pools=points,
    )


def initialize(robot, config):
    """Start at t=0 with no inlets. Replay consumes the saved, materialized contacts."""
    s = robot.scene
    if config["task"] != "static_pools_v1" or s.surface.version != config["geometry_sha256"]:
        raise ValueError("静态任务或组织几何版本不匹配")
    if s.options.kind != "clean" or s.duration != config["duration_s"]:
        raise ValueError("静态场景必须禁用出血源并使用记录的时长")
    robot.reset(config["seed"])
    robot.planner.endpoint_margin_m = config.get("endpoint_margin_m", 0.0)
    f = s.film
    f.pinned = not config["transport"]
    s.bleeding = f.bleeding = False
    for e in config["pools"]:
        x, y, z = np.array(e["position"]) * 1000 - s.origin
        r2 = (f.axis[:, None] - y) ** 2 + (f.axis[None, :] - x) ** 2
        sigma = e["sigma_mm"]
        valid = (r2 <= (2.5 * sigma) ** 2) & (s.surface.hits == e["geom_id"]) & (abs(f.bed - z) < 6)
        weight = np.exp(-0.5 * r2 / sigma**2) * valid
        if not weight.any():
            raise ValueError("积血位置不在可见组织表面")
        f.depth += weight * (e["volume_ml"] / weight.sum() / f.cell_ml)
    f.emitted_ml = float(f.volume_ml)
    s.update_mesh()
    return f.emitted_ml
