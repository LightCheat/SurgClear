"""Final consistency scan. The original scoring routines are used in read-only mode."""

from collections import Counter

from .common import OUT, ROOT, TASKS, load, lines, sha, require, save, folder
from .metrics import QUERIES


def check():
    from phase126.v1.metrics import diagnose
    from closed_loop.review import measure
    from closed_loop import review
    from unittest.mock import patch
    import json

    rows = load(OUT / "scenes.json")
    data = load(OUT / "viewer/sources.json")
    require(
        len(rows) == len(data) == 150 and len(load(OUT / "paired.json")) == 120,
        "incomplete reports",
    )
    base = load(OUT / "baseline.json")
    ev = list(lines(OUT / "events.jsonl"))
    for verb in ("begin", "committed"):
        require(
            [(x["seed"], x["group"]) for x in ev if x["event"] == verb] == TASKS,
            "duplicate/missing " + verb,
        )
    summary = load(OUT / "summary.json")
    require(len({(r["seed"], r["group"]) for r in rows}) == 150, "seeds")
    new = Counter()
    detail = []
    for r in rows:
        n, g = r["seed"], r["group"]
        p = folder(n, g, base)
        x, t = diagnose(p, g, "new")
        # Old readers used round numbers as event times. Our score is recomputed on atom
        # order, and the compared endpoints must also agree with these previous readers.
        for k in (
            "strict",
            "legacy",
            "success",
            "wrong",
            "claim",
            "unable",
            "safe_unable",
            "review",
            "forced",
            "reached",
            "safety_stop",
            "home",
            "off",
            "early_unable",
            "zero",
        ):
            require(r[k] == x[k], f"{n} {g} old {k}")
        with patch.object(review, "OUT", ROOT):
            old = measure(p)["metrics"]
        require(
            old["active_off"] == r["active_off"] and old["retreat"] == r["retreat"],
            "agency",
        )
        k = g + "_" + str(n)
        contents = (OUT / "viewer" / data[k]["script"]).read_text()
        case = json.loads(
            contents.removeprefix("window.ruaTrace(").removesuffix(");\n")
        )
        atoms = list(lines(p / "interactions.jsonl"))
        ds = atoms if g == "A" else list(lines(p / "decisions.jsonl"))
        seen = 0
        for original, shown in zip(ds, case["turns"], strict=True):
            require(
                original["command"] == shown["command"]
                and original["feedback"]
                == (shown["composite"] or shown["atoms"][0])["feedback"]
                and original["output"]["raw_text"] == shown["output"]["raw_text"]
                and original["context_audit"] == shown["context"]
                and original.get("composite") == shown["composite"],
                "visible decision",
            )
            for a in shown["atoms"]:
                orig = atoms[seen]
                require(
                    all(
                        a[key] == orig[key]
                        for key in (
                            "command",
                            "feedback",
                            "step",
                            "executed",
                            "image",
                            "start_s",
                            "end_s",
                        )
                    ),
                    "visible atom",
                )
                seen += 1
        require(seen == len(atoms), "missing atoms")
        for a in case["frames"]:
            q = OUT / "viewer" / data[k]["dir"] / a["image"]
            require(
                q.resolve() == (p / a["image"]).resolve()
                and sha(q) == load(p / "complete.json")["files"][a["image"]],
                "broken RGB",
            )
        names = [
            (d["command"] or {}).get(
                "name", (d["command"] or {}).get("status", "invalid")
            )
            for d in ds
        ]
        info = load(OUT / f"detail/{g}/{n}.json")["info"]
        off_cmd = sum(
            (a["command"] or {}).get("name") == "set_suction"
            and (a["command"] or {}).get("arguments", {}).get("enabled") is False
            for a in atoms
            if a["executed"]
        )
        detail.append(
            dict(
                seed=n,
                group=g,
                comparability=True,
                public_frames=len(case["frames"]),
                first_six=names[:6],
                no_view=not case["frames"],
                never_opened=not r["opened"],
                explicit_off=off_cmd,
                calls=r["executed"],
                rounds=len(ds),
                model_attempts=r["model_requests"],
                end=r["reason"],
                accepted_contact=old["contacts"],
                flags=info["flags"],
                refusals=x["refusals"],
                queries=sum(
                    a["executed"] and (a["command"] or {}).get("name") in QUERIES
                    for a in atoms
                ),
            )
        )
        new[g] += r["strict"]
    require(
        all(new[g] == summary["groups"][g]["counts"]["strict"] for g in "ABCDE"),
        "group sum",
    )
    return dict(
        verified=True,
        checks="original 12.6 diagnose -> 12.5 observe and original review.measure, rendered case JS, raw RGB hash, unique run order",
        strict={g: new[g] for g in "ABCDE"},
        total=len(detail),
        frames=sum(x["public_frames"] for x in detail),
        calls=sum(x["calls"] for x in detail),
        rounds=sum(x["rounds"] for x in detail),
        cases=detail,
    )


if __name__ == "__main__":
    result = check()
    save(OUT / "review/endpoints.json", result)
    print({k: v for k, v in result.items() if k != "cases"})
