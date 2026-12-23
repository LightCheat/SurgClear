"""Two simultaneous views of verified calls. Never feeds back into inference."""

import time
from types import SimpleNamespace
from unittest.mock import patch

from blood_perception.segmentation.inference import BloodSegmenter
from closed_loop.protocol import CHECKPOINT, robot
from simulation.environment import film_camera
from trajectory_collection import video as film
from trajectory_collection.replay import compare, replay

from .common import OUT, ensure, load, scenarios, sealed, sha
from .runner import path_for


def video(model, arm, seed):
    from closed_loop.rollout import Monitor, telemetry

    ensure(seed in scenarios(), "requires one of the twenty development seeds")
    src = path_for("main", model, arm, seed)
    metadata = load(src / "metadata.json")
    dest = OUT / "video" / f"{model}_{arm}_{seed}.mp4"
    base = sha(src / "complete.json")
    marker = dest.with_suffix(".json")
    if marker.exists():
        manifest = load(marker)
        ensure(
            manifest["source"] == base and manifest["video"] == sha(dest), "video cache"
        )
        print(dest)
        return
    if dest.exists():
        dest.rename(dest.with_suffix(f".interrupted-{time.time_ns()}.mp4"))
    c = robot()
    monitor = Monitor(c)
    reset = c.reset

    def begin(s):
        reset(s)
        monitor.start()

    c.reset = begin
    net = BloodSegmenter(CHECKPOINT, "cuda")

    class View(film.Movie):
        def __init__(self, c, camera, path, meta, stats):
            label = dict(meta, expert=model, policy=dict(strategy=arm))
            super().__init__(c, camera, path, label, stats)
            self.begin_unobserved(net)

    with film_camera(c.scene) as camera, patch.object(film, "Movie", View):
        entry = replay(
            src,
            CHECKPOINT,
            session=SimpleNamespace(c=c, net=net, camera=camera),
            video=dest,
        )
        compare(load(src / "score.json")["before_cleanup"], telemetry(c), "video final")
    sealed(
        marker,
        dict(
            source=base,
            model=model,
            arm=arm,
            seed=seed,
            recipe=metadata["recipe"],
            video=sha(dest),
            replay=entry,
        ),
    )
    print(dest)
