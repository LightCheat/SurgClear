"""Read-only history and exclusion audit. No history folders are passed into collection."""

from collections import Counter

from simulation.environment import ROOT
from trajectory_collection.quality_filter import quality
from trajectory_collection.trajectory_schema import dump, load, rows

from .safety import OUT


def audit():
    old = ROOT / "expert_dataset"
    excluded = []
    incidents = Counter()
    for e in load(old / "dataset_index.json")["episodes"]:
        folder = old / e["episode_id"]
        stats = load(folder / "metrics.json")
        decision = quality(stats, "visual")
        if decision["eligible"] != e["eligible"] or decision["exclusions"] != e["exclusions"]:
            raise ValueError(folder)
        for r in rows(folder / "trajectory.jsonl"):
            f = r["tool_response"]
            if not f.get("ok", True) and r["tool_call"]["name"] != "check_motion_status":
                incidents[f["failure_stage"] + "/" + f["code"]] += 1
        if not decision["eligible"]:
            excluded.append(
                dict(
                    id=e["episode_id"],
                    seed=e["seed"],
                    reason=stats["reason"],
                    flags=stats["flags"],
                    exclusions=decision["exclusions"],
                )
            )
    result = dict(
        settings=load(old / "run.json"),
        excluded=excluded,
        failures=incidents,
        combinations=Counter("+".join(r["exclusions"]) for r in excluded),
        reasons=Counter(r["reason"] for r in excluded),
    )
    dump(OUT / "legacy.json", result)
    print(result["combinations"], result["failures"], result["reasons"])


if __name__ == "__main__":
    audit()
