"""Validate cross-file links, synchronized tool calls and absence of privileged fields."""

from collections import Counter

import numpy as np
from PIL import Image

from surgical_rua_harness import ALL_TOOLS

from .trajectory_schema import load, public, rows


def audit_episode(folder):
    metadata = load(folder / "metadata.json")
    metrics = load(folder / "metrics.json")
    scenario = load(folder / "scenario.yaml")
    if metadata["seed"] != scenario["seed"] or not np.isclose(
        sum(p["volume_ml"] for p in scenario["pools"]), metrics["initial_ml"], atol=1e-9, rtol=0
    ):
        raise ValueError(f"{folder} 场景配置与记录不符")
    check_time = 0.0
    frame = None
    fresh = False
    predicted = False
    pump = False
    suction = 0.0
    calls = Counter()
    for index, (row, truth) in enumerate(
        zip(rows(folder / "trajectory.jsonl"), rows(folder / "evaluation.jsonl"), strict=True), 1
    ):

        def require(condition, why, index=index):
            if not condition:
                raise ValueError(f"{folder.name} step {index} {why}")

        call, resp = row["tool_call"], row["tool_response"]
        name, args = call["name"], call["arguments"]
        calls[name] += 1
        require(
            row["step_id"] == truth["step_id"] == index
            and row["episode_id"] == metadata["episode_id"] == folder.name,
            "ID",
        )
        require(row["scenario_seed"] == scenario["seed"] == metadata["seed"], "seed")
        require(name in ALL_TOOLS and public(row) == row, "tool/privilege")
        spec = ALL_TOOLS[name]["parameters"]
        require(set(spec["required"]) <= args.keys() <= spec["properties"].keys(), "arguments")
        require(row["sim_time"] == check_time <= row["end_time"] == truth["sim_time"], "clock")
        pre = row["observation"]
        require(pre["frame_id"] == frame and pre["frame_valid"] == fresh, "stale observation")
        require(
            pre["suction_state"]["enabled"] == pump
            and pre["robot_state"]["timestamp"] == check_time,
            "robot state",
        )
        if name == "observe_scene":
            require(resp["frame_id"] == (frame or 0) + 1, "frame sequence")
            frame = resp["frame_id"]
            fresh = True
            predicted = False
            with Image.open(folder / resp["rgb_path"]) as rgb:
                size = rgb.size
                rgb.verify()
            depth = np.load(folder / resp["depth_path"], mmap_mode="r")
            require(depth.shape == size[::-1] and depth.dtype == np.float32, "RGB-D")
            require(
                resp["rgb_path"] == f"rgb/{frame:06d}.png"
                and resp["depth_path"] == f"depth/{frame:06d}.npy",
                "frame path",
            )
        if name in ("detect_blood", "localize_blood"):
            require(
                fresh and args.get("frame_id", frame) == frame == resp["frame_id"],
                "stale perception",
            )
            if name == "detect_blood":
                predicted = True
                regions = {r["id"] for r in resp["regions"]}
                with Image.open(folder / resp["mask_path"]) as mask:
                    require(
                        mask.size == size
                        and np.count_nonzero(mask) == row["metrics"]["visible_blood_pixels"],
                        "mask",
                    )
            else:
                require(predicted and args["target_id"] in regions, "region")
        require(row["frame_id"] == frame, "frame")
        new = resp.get("pump", pump) if name != "check_motion_status" else pump
        if name in ("set_suction", "set_suction_level"):
            new = resp.get("enabled", pump)
        if new != pump or row["end_time"] > check_time:
            fresh = False
        require(truth["suction_ml"] + 1e-10 >= suction, "volume")
        require(
            abs(
                truth["remaining_ml"]
                + truth["suction_ml"]
                + truth["overflow_ml"]
                - metrics["initial_ml"]
            )
            < 1.0e-8,
            "mass balance",
        )
        require(truth["sim_time"] == row["end_time"], "evaluation clock")
        require(
            metadata["expert"] == "oracle" or truth["oracle_decision"] is None, "oracle channel"
        )
        if name in ("move_to_pose", "move_relative", "retreat", "wait"):
            require(
                abs(truth["telemetry"]["removed_ml"] - (truth["suction_ml"] - suction)) < 1.0e-9,
                "suction telemetry",
            )
        pump, check_time, suction = new, row["end_time"], truth["suction_ml"]
    if (
        dict(calls) != metrics["tool_counts"]
        or sum(calls.values()) != metrics["tool_calls"]
        or (not frame and not metadata.get("agent"))
        or pump
        or metrics["pump_on"]
        or abs(metrics["balance_error_ml"]) > 1.0e-8
        or abs(suction - metrics["removed_ml"]) > 1e-8
        or (frame or 0) != metrics["frames"]
    ):
        raise ValueError(f"{folder} 回合不完整")
    return calls


def audit(root):
    episodes = load(root / "dataset_index.json")["episodes"]
    run = load(root / "run.json")
    count = len(run["scenarios"]) if "recipe" in run else run["count"]
    if len(episodes) != count:
        raise ValueError("回合数量与采集参数不匹配")
    calls = Counter()
    seeds = set()
    for item in episodes:
        if item["seed"] in seeds:
            raise ValueError("重复场景种子")
        seeds.add(item["seed"])
        folder = root / item["episode_id"]
        meta = load(folder / "metadata.json")
        if (
            item["expert"] != meta["expert"]
            or item["seed"] != meta["seed"]
            or any(item[k] != v for k, v in load(folder / "metrics.json").items())
        ):
            raise ValueError(f"{folder} 索引与回合不一致")
        calls.update(audit_episode(folder))
    return dict(episodes=len(seeds), calls=sum(calls.values()), tool_counts=dict(calls))
