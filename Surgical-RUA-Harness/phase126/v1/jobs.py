"""Commands are idempotent at verified stage boundaries, with separate processes for weights."""

from .common import CONFIG, OUT, load, sealed


def selection(tag):
    return load(OUT / "chosen" / (tag + ".json"))


def dispatch(task, args):
    if task in {"pilot", "teacher"}:
        from .candidates import harvest
        from .data import pilot

        if task == "pilot":
            pilot(harvest("train", CONFIG["pilot_sources"], True))
        else:
            split, count = args
            info = harvest(split, int(count))
            sealed(OUT / "chosen" / (split + ".json"), info)
    elif task == "build":
        from .coverage import finalize
        from .data import build

        build(finalize(selection("train")), selection("validation"))
    elif task in {"plan", "train", "fixed"}:
        from . import train

        {"train": train.run, "plan": train.plan, "fixed": train.fixed}[task](*args)
    elif task in {"offline", "forks", "dev"}:
        from .evaluate import evaluate

        evaluate(task, *args)
    elif task == "report":
        from .report import deliver

        deliver()
    elif task == "videos":
        from .videos import create

        create()
    else:
        raise SystemExit(
            "freeze | sources train|validation COUNT | pilot | teacher train|validation COUNT | build | plan | train trial|C1|R1 | fixed | offline|forks|dev B0|C1|R1 | report | videos"
        )
