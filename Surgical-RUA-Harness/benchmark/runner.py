"""Resumable paired rollouts. No trainer, oracle or expert policy is dispatched here."""

import atexit
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import time_ns

from rua_agent.agent import run_episode
from rua_agent.backends.api_backend import APIBackend
from rua_agent.backends.local_backend import LocalBackend
from rua_agent.backends.server import URL
from rua_agent.context_manager import SYSTEM
from rua_agent.tool_schema import schemas
from trajectory_collection.collector import Session
from trajectory_collection.trajectory_schema import dump, load

from .scenes import signature


def start(params, config, url):
    global session, backend
    backend = (
        APIBackend(config.model)
        if config.backend == "api"
        else LocalBackend(config.model, url or URL)
    )
    session = Session(params)
    atexit.register(session.camera.close)


def run_task(scenario, folder, config):
    return run_episode(session, backend, scenario, folder, config)


def run_batch(data, tasks, params, config, url, workers):
    if not 1 <= workers <= 4:
        raise ValueError("本机每次运行支持 1–4 个并行仿真进程")
    root = Path(data)
    root.mkdir(exist_ok=True, parents=True)
    recipe = dict(
        config=asdict(config),
        settings=params,
        url=url,
        prompt_sha256=signature(SYSTEM),
        tool_sha256=signature(schemas()),
    )
    manifest = root / "run.json"
    prev = {}
    if manifest.exists():
        saved = load(manifest)
        if saved["recipe"] != recipe:
            raise FileExistsError("已有实验配置不同，请指定新的 --data")
        prev = saved["scenarios"]
    elif any(root.iterdir()):
        raise FileExistsError(root)
    identifiers = {name: signature(cfg) for name, cfg in tasks}
    if any(name in prev and prev[name] != digest for name, digest in identifiers.items()):
        raise ValueError("输出目录已有不同场景，请指定新的 --data")
    dump(manifest, dict(recipe=recipe, scenarios={**prev, **identifiers}))
    todo = []
    entries = {}
    for name, cfg in tasks:
        folder = root / name
        if (folder / "metrics.json").exists() and load(folder / "metrics.json")[
            "reason"
        ] != "backend_error":
            if signature(load(folder / "scenario.yaml")) != identifiers[name]:
                raise ValueError(f"{name} 场景被改动")
            entries[name] = load(folder / "metrics.json")
        else:
            if folder.exists():
                backup = root / "interrupted"
                backup.mkdir(exist_ok=True)
                folder.rename(backup / f"{name}_{time_ns()}")
            todo.append((name, cfg))
    if todo:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(todo)),
            mp_context=mp.get_context("spawn"),
            initializer=start,
            initargs=(params, config, url),
        ) as pool:
            futures = {
                pool.submit(run_task, scenario, root / name, config): name
                for name, scenario in todo
            }
            for future in as_completed(futures):
                name = futures[future]
                entry = entries[name] = future.result()
                print(
                    f"{len(entries)}/{len(tasks)} {name} {entry['reason']}  {entry['model_rounds']} rounds  {entry['clearance_ratio']:.1%}  {entry['wall_seconds']:.2f}s",
                    flush=True,
                )
                if entry["reason"] == "backend_error":
                    for task in futures:
                        task.cancel()
                    raise RuntimeError(
                        f"{name} 后端失败，详见 {root / name / 'interactions.jsonl'}"
                    )
    ordered = [
        dict(episode_id=name, seed=cfg["seed"], expert="rua_" + config.backend, **entries[name])
        for name, cfg in tasks
    ]
    # A shorter diagnostic rerun must not truncate a completed larger index.
    if len(prev) <= len(tasks):
        dump(root / "dataset_index.json", dict(schema_version=1, episodes=ordered))
    return ordered


def output_summary(entry):
    print(
        json.dumps(
            {
                k: entry[k]
                for k in (
                    "reason",
                    "success",
                    "clearance_ratio",
                    "model_tool_calls",
                    "model_rounds",
                    "inference_s",
                    "input_tokens",
                    "output_tokens",
                    "watchdog_calls",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
