"""Local batch acquisition. Each worker owns a complete isolated robot and GL context."""

import atexit
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import time_ns

from blood_perception.segmentation.inference import BloodSegmenter
from experts.rule_based_expert import VisualExpert
from simulation.control import PiperController
from simulation.environment import film_camera
from simulation.static_task import initialize, materialize
from surgical_rua_harness import SurgicalRUAHarness

from .episode_recorder import EpisodeRecorder
from .quality_filter import quality
from .trajectory_schema import INSTRUCTION, VERSION, dump, load


class Session:
    def __init__(self, settings):
        import cv2

        cv2.setNumThreads(1)
        self.params = settings
        self.c = PiperController(
            settings["tissue"], seed=0, seconds=settings["seconds"], kind="clean"
        )
        self.net = BloodSegmenter(settings["checkpoint"], settings["device"])
        self.camera = film_camera(self.c.scene)

    def run(self, folder, seed, config, expert="visual"):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        s = self.params
        scenario = materialize(self.c, seed, pools=s["pools"], transport=s["transport"])
        initialize(self.c, scenario)
        # JSON is a YAML 1.2 subset. Save the actual sampled triangle contacts.
        dump(folder / "scenario.yaml", scenario)
        metadata = dict(
            schema_version=VERSION,
            episode_id=folder.name,
            seed=seed,
            expert=expert,
            instruction=INSTRUCTION,
            policy=asdict(config),
            checkpoint_sha256=s["checkpoint_sha256"],
            device=str(self.net.device),
            depth_unit="m",
            depth_type="axial",
            threshold=s["threshold"],
        )
        dump(folder / "metadata.json", metadata)
        tools = SurgicalRUAHarness(self.camera.capture, self.net, controller=self.c)
        with EpisodeRecorder(
            folder, tools, self.c, self.camera, seed, oracle=expert == "oracle"
        ) as recorder:
            if expert == "visual":
                policy = VisualExpert(recorder.invoke, config)
            else:
                from experts.oracle_expert import OracleExpert

                policy = OracleExpert(recorder.invoke, config, recorder)
            outcome = policy.run()
            metrics = recorder.metrics(outcome, s["threshold"])
        metrics.update(quality(metrics, expert))
        dump(folder / "metrics.json", metrics)
        return dict(episode_id=folder.name, seed=seed, expert=expert, **metrics)


def settings(
    tissue, checkpoint, device="auto", seconds=75.0, pools=0, transport=False, threshold=0.9
):
    from simulation.environment import tissue_path

    if not 0 < threshold <= 1 or not 4 <= seconds <= 600 or pools not in range(4):
        raise ValueError("检查清除率、时长和积血数量参数")
    return dict(
        tissue=str(tissue_path(tissue)),
        checkpoint=str(Path(checkpoint).resolve()),
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        device=device,
        seconds=seconds,
        pools=pools,
        transport=transport,
        threshold=threshold,
    )


def start_worker(params):
    global session
    session = Session(params)
    atexit.register(session.camera.close)


def worker(folder, seed, config, expert):
    return session.run(folder, seed, config, expert)


def collect(root, params, config, *, seed, count, workers, expert):
    root = Path(root)
    if expert not in ("visual", "oracle"):
        raise ValueError("未知专家类型")
    if not (0 <= seed and 0 < count and seed + count <= 2**63 and workers > 0):
        raise ValueError("随机种子、回合数或进程数无效")
    root.mkdir(parents=True, exist_ok=True)
    run = dict(settings=params, seed=seed, count=count, expert=expert, policy=asdict(config))
    if any(root.iterdir()):
        if not (root / "run.json").is_file() or load(root / "run.json") != json.loads(
            json.dumps(run)
        ):
            raise FileExistsError(f"{root} 已存在其他数据，请指定新的目录")
    dump(root / "run.json", run)
    entries = {}
    jobs = []
    for i in range(count):
        folder = root / f"episode_{i + 1:06d}"
        if (folder / "metrics.json").is_file():
            entries[folder.name] = dict(
                episode_id=folder.name,
                seed=seed + i,
                expert=expert,
                **load(folder / "metrics.json"),
            )
        else:
            if folder.exists():
                # Only matching run manifests get here. Preserve partial logs for inspection.
                recovery = root / "interrupted"
                recovery.mkdir(exist_ok=True)
                folder.rename(recovery / f"{folder.name}_{time_ns()}")
            jobs.append((folder, seed + i, config, expert))
    if jobs:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=mp.get_context("spawn"),
            initializer=start_worker,
            initargs=(params,),
        ) as pool:
            futures = [pool.submit(worker, *job) for job in jobs]
            for future in as_completed(futures):
                item = future.result()
                entries[item["episode_id"]] = item
                print(
                    f"{len(entries)}/{count}  seed={item['seed']}  {item['reason']}  removed={item['clearance_ratio']:.2%}  time={item['wall_seconds']:.1f}s",
                    flush=True,
                )
                dump(
                    root / "dataset_index.json",
                    dict(schema_version=VERSION, episodes=[entries[k] for k in sorted(entries)]),
                )
    ordered = [entries[k] for k in sorted(entries)]
    dump(root / "dataset_index.json", dict(schema_version=VERSION, episodes=ordered))
    return ordered
