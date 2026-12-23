"""Rollout orchestration. The decision loop only receives sanitized feedback."""

from dataclasses import asdict, dataclass
from pathlib import Path

from benchmark.evaluator import evaluate, initial_pixels
from simulation.static_task import initialize
from surgical_rua_harness import SurgicalRUAHarness
from trajectory_collection.episode_recorder import EpisodeRecorder
from trajectory_collection.trajectory_schema import INSTRUCTION, VERSION, dump

from .agent_loop import run_loop
from .context_manager import SYSTEM
from .safety_monitor import SafetyMonitor
from .tool_schema import schemas


@dataclass(frozen=True)
class Settings:
    backend: str
    model: str
    max_rounds: int = 32
    threshold: float = 0.90

    def __post_init__(self):
        if self.max_rounds < 1 or not 0 < self.threshold <= 1:
            raise ValueError("回合参数错误")


def run_episode(session, backend, scenario, folder, config):
    folder = Path(folder)
    c = session.c
    initialize(c, scenario)
    folder.mkdir(parents=True, exist_ok=False)
    seed = scenario["seed"]
    dump(folder / "scenario.yaml", scenario)
    dump(
        folder / "metadata.json",
        dict(
            schema_version=VERSION,
            episode_id=folder.name,
            seed=seed,
            expert="rua_" + config.backend,
            agent=asdict(config),
            instruction=INSTRUCTION,
            policy=dict(strategy="zero_shot", selector="model"),
            checkpoint_sha256=session.params["checkpoint_sha256"],
            device=str(session.net.device),
            depth_unit="m",
            depth_type="axial",
            threshold=config.threshold,
        ),
    )
    dump(
        folder / "request_config.json",
        dict(
            system=SYSTEM,
            tools=schemas(),
            parameters=backend.options,
            model=backend.model,
            tool_choice="auto",
            parallel_tool_calls=False,
        ),
    )
    tools = SurgicalRUAHarness(session.camera.capture, session.net, controller=c)
    with (
        EpisodeRecorder(folder, tools, c, session.camera, seed) as rec,
        (folder / "interactions.jsonl").open("x", encoding="utf8") as log,
    ):
        first = initial_pixels(session.camera)
        safety = SafetyMonitor(c, rec.invoke)
        outcome = run_loop(
            backend, rec.invoke, safety, log, INSTRUCTION, max_rounds=config.max_rounds
        )
        metrics = evaluate(rec, outcome, first, config.threshold)
    dump(folder / "metrics.json", metrics)
    return metrics
