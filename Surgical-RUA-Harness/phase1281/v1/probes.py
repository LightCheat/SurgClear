"""Isolated same-prefix greedy probes, never scored as candidate rollouts."""

import time
from .common import OUT, PILOT, event, load, require, record, save, sha
from .runtime import paused, load_model
from .protocol import key, verify
from .storage import archive


def probes():
    from .execution import execute

    cfg = verify()
    model = None
    for n in PILOT:
        if paused():
            return
        receipt = key(cfg, "probe", "D", n)
        dst = OUT / "probes" / str(n)
        if not dst.exists():
            tmp = OUT / "work" / "probe" / str(n)
            if tmp.exists():
                archive(tmp, "incomplete probe")
            tmp.mkdir(parents=True)
            if model is None:
                model = load_model()
            event("probe_start", seed=n)
            start = time.time()
            execute(
                tmp, record(n), "D", model, receipt, lambda *_: None, receipt["k"], True
            )
            result = load(tmp / "probe.json")["result"]
            save(
                tmp / "complete.json",
                dict(
                    key=receipt,
                    seconds=time.time() - start,
                    checks=result["checks"],
                    files={f: sha(tmp / f) for f in ("probe.json", "snapshot.json")},
                ),
            )
            dst.parent.mkdir(exist_ok=True)
            tmp.rename(dst)
            event(
                "probe_done",
                seed=n,
                checks=result["checks"],
                seconds=time.time() - start,
            )
        m = load(dst / "complete.json")
        require(
            m["key"] == receipt
            and all(sha(dst / f) == v for f, v in m["files"].items()),
            "probe cache",
        )
        require(all(m["checks"].values()), "probe input or action mismatch")
