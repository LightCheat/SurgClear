"""Replay every saved call in order on a fresh simulator. No policy is involved."""

import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from blood_perception.segmentation.inference import BloodSegmenter
from simulation.control import PiperController
from simulation.environment import ROOT, film_camera
from simulation.static_task import initialize
from surgical_rua_harness import SurgicalRUAHarness

from .trajectory_schema import PRIVATE, dump, load, public, rows


def compare(expected, actual, key):
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{key} 结构不一致")
        for k, v in expected.items():
            compare(v, actual[k], f"{key}.{k}")
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise ValueError(f"{key} 长度不一致")
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            compare(a, b, f"{key}[{i}]")
    elif isinstance(expected, float):
        if not np.isclose(expected, actual, rtol=1e-5, atol=1e-7):
            raise ValueError(f"{key} 数值不一致 {expected} / {actual}")
    elif expected != actual:
        raise ValueError(f"{key} 不一致 {expected} / {actual}")


def replay(folder, checkpoint, device="auto", *, video=None, tissue=None, session=None):
    folder = Path(folder)
    meta = load(folder / "metadata.json")
    scenario = load(folder / "scenario.yaml")
    if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != meta["checkpoint_sha256"]:
        raise ValueError("分割权重不匹配")
    scene_path = tissue or ROOT.parent / scenario["tissue"]
    if session is None:
        c = PiperController(scene_path, seed=0, kind="clean", seconds=scenario["duration_s"])
        net = BloodSegmenter(checkpoint, device)
        camera_context = film_camera(c.scene)
    else:
        c, net = session.c, session.net
        camera_context = nullcontext(session.camera)
    initialize(c, scenario)
    stats = load(folder / "metrics.json")
    with camera_context as camera:
        tools = SurgicalRUAHarness(camera.capture, net, controller=c)
        movie = None
        try:
            if video:
                from .video import Movie

                movie = Movie(c, camera, video, meta, stats)
                if meta.get("agent"):
                    movie.begin_unobserved(net)
                c.on_step = movie.frame
            count = frames = 0
            for line, ev in zip(
                rows(folder / "trajectory.jsonl"), rows(folder / "evaluation.jsonl"), strict=True
            ):
                count += 1
                compare(count, line["step_id"], "step_id")
                compare(count, ev["step_id"], "evaluation.step_id")
                cmd = line["tool_call"]
                name = cmd["name"]
                if name not in tools.registry:
                    raise ValueError(name)
                key = f"{count} {name}"
                if movie:
                    movie.stage = line["decision"]["phase"]
                if count == 1:
                    # Recreate this worker's episode counter once. All later replies must match.
                    c.episode = line["observation"]["robot_state"]["episode"]
                    c.last["episode"] = c.episode
                compare(line["sim_time"], c.d.time, key)
                compare(line["observation"]["robot_state"], public(c.get_robot_state()), key)
                raw = getattr(tools, name)(**cmd["arguments"])
                compare(ev["telemetry"], {k: v for k, v in raw.items() if k in PRIVATE}, key)
                result = public(raw)
                expected = line["tool_response"]
                compare(line["end_time"], c.d.time, key)
                if name == "observe_scene":
                    frames += 1
                    compare(frames, result["frame_id"], key)
                    rgb = result.pop("rgb")
                    if not np.allclose(
                        rgb, np.array(Image.open(folder / expected.pop("rgb_path"))), rtol=0, atol=1
                    ):
                        raise ValueError(f"{key} RGB 不一致")
                    depth = tools.manager.perception_state.frame.depth
                    np.testing.assert_allclose(
                        depth, np.load(folder / expected.pop("depth_path")), atol=1.0e-6
                    )
                if name == "detect_blood":
                    mask = result.pop("mask")
                    np.testing.assert_array_equal(
                        mask, np.array(Image.open(folder / expected.pop("mask_path"))) > 0
                    )
                    if movie:
                        movie.observed(mask)
                compare(expected, result, key)
                if movie and name != "detect_blood":
                    movie.decision(cmd, result)
                f = c.scene.film
                for k, v in (
                    ("sim_time", c.d.time),
                    ("suction_ml", f.sucked_ml),
                    ("remaining_ml", f.volume_ml),
                    ("tcp_path_m", c.path_m),
                    ("overflow_ml", f.overflow_ml),
                ):
                    compare(ev[k], v, f"{key}.{k}")
            compare(stats["tool_calls"], count, "tool_calls")
            # A safety stop after motion invalidates the last perception snapshot.
            compare(stats["frames"], frames, "frames")
            compare(stats["removed_ml"], float(c.scene.film.sucked_ml), "removed_ml")
            compare(stats["pump_on"], c.scene.pump, "pump_on")
            compare(stats["remaining_ml"], float(c.scene.film.volume_ml), "remaining_ml")
            if movie:
                movie.finish()
        finally:
            c.on_step = None
            if movie:
                movie.close()
    return dict(
        verified=True,
        calls=count,
        frames=frames,
        sim_seconds=c.d.time,
        removed_ml=c.scene.film.sucked_ml,
        episode_id=meta["episode_id"],
    )


def _verify_episode(folder, checkpoint):
    from .collector import session

    try:
        return replay(folder, checkpoint, session=session)
    except Exception as exc:
        return dict(episode_id=folder.name, verified=False, error=str(exc)[:800])


def verify_dataset(root, checkpoint, device, output, *, workers=1, tissue=None, resume=False):
    from .collector import settings, start_worker

    run = load(root / "run.json")
    episodes = load(root / "dataset_index.json")["episodes"]
    count = len(run["scenarios"]) if "recipe" in run else run["count"]
    if len(episodes) != count or workers < 1:
        raise ValueError("检查回合数量和并行进程数")
    scenario = load(root / episodes[0]["episode_id"] / "scenario.yaml")
    options = settings(
        tissue or ROOT.parent / scenario["tissue"], checkpoint, device, scenario["duration_s"]
    )
    if options["checkpoint_sha256"] != run.get("recipe", run)["settings"]["checkpoint_sha256"]:
        raise ValueError("分割权重不匹配")
    output.mkdir(exist_ok=True, parents=True)
    checks = {}
    previous = output / "replay_checks.json"
    if resume and previous.is_file():
        old = {entry["episode_id"]: entry for entry in load(previous)["episodes"]}
        for entry in episodes:
            prior = old.get(entry["episode_id"])
            if (
                prior
                and prior["verified"]
                and all(
                    prior[k] == entry[v]
                    for k, v in (
                        ("calls", "tool_calls"),
                        ("frames", "frames"),
                        ("sim_seconds", "sim_seconds"),
                        ("removed_ml", "removed_ml"),
                    )
                )
            ):
                checks[entry["episode_id"]] = prior
        if len(checks) == len(episodes):
            return load(previous)["summary"]
    with ProcessPoolExecutor(
        max_workers=min(workers, len(episodes)),
        mp_context=mp.get_context("spawn"),
        initializer=start_worker,
        initargs=(options,),
    ) as pool:
        futures = [
            pool.submit(_verify_episode, root / e["episode_id"], checkpoint)
            for e in episodes
            if e["episode_id"] not in checks
        ]
        for future in as_completed(futures):
            item = future.result()
            checks[item["episode_id"]] = item
            summary = dict(
                verified=sum(i["verified"] for i in checks.values()),
                checked=len(checks),
                total=len(episodes),
                calls=sum(i.get("calls", 0) for i in checks.values()),
                frames=sum(i.get("frames", 0) for i in checks.values()),
            )
            dump(
                output / "replay_checks.json",
                dict(summary=summary, episodes=[checks[i] for i in sorted(checks)]),
            )
            print(
                f"{len(checks)}/{len(episodes)} {item['episode_id']} {item.get('error', 'OK')}",
                flush=True,
            )
    if summary["verified"] != summary["total"]:
        raise ValueError(f"部分回放不匹配，详见 {output / 'replay_checks.json'}")
    return summary
