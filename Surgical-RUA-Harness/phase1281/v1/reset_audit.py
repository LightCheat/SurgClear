"""Refreeze reset metadata only for previously unstarted fresh tasks."""

from .common import OUT, load, require, sig, once
from closed_loop.protocol import robot, reset


def run():
    original = load(OUT / "scenes.json")
    rows = []
    for i, meta in enumerate(original["selected"]):
        n = meta["seed"]
        ref = original["records"][str(n)]
        require(sig(ref) == meta["sha256"], "source scene")
        result = reset(robot(), ref["scene"])
        second = reset(robot(), ref["scene"])
        require(sig(result) == sig(second), "independent reset drift")
        before = ref["initial"]
        diff = []
        for key in (None, "suction", "collision"):
            a = before["state"] if key is None else before["state"][key]
            b = result["state"] if key is None else result["state"][key]
            require(
                a["episode"] == 2 + i and b["episode"] == 2, "reset counter mismatch"
            )
            if i:
                diff.append(
                    {
                        "path": "state/" + (key + "/" if key else "") + "episode",
                        "from": a["episode"],
                        "to": b["episode"],
                    }
                )
                a["episode"] = b["episode"]
        require(sig(before) == sig(result), "unexpected non-counter change")
        if i:
            require(
                not any(
                    (OUT / f"fresh/{g}/{n}/complete.json").exists() for g in ("A", "D")
                ),
                "already committed",
            )
        rows.append(
            dict(
                seed=n,
                diff=diff,
                old=meta["sha256"],
                new=sig(ref),
                scene=sig(ref["scene"]),
                independent_resets=2,
            )
        )
    once(OUT / "revision/reset.json", rows)
    print("verified", len(rows))


if __name__ == "__main__":
    run()
