"""Read only the paired development scenes. Evaluation data ends at this boundary."""

import random
from collections import Counter

from benchmark.audit import check
from benchmark.failure_analysis import analyze
from trajectory_collection.audit import audit_episode
from trajectory_collection.quality_filter import quality
from trajectory_collection.trajectory_schema import dump, load, rows

from .download import ROOT

DATA = ROOT / "sft_dataset"
OUT = ROOT / "outputs/sft"
VISUAL = ROOT / "expert_dataset"
ZERO = ROOT / "rua_dataset/benchmark_local"
DEV = frozenset(range(12000, 12100))


def split(eligible):
    rng = random.Random(42)
    val = set(rng.sample(sorted(eligible), round(len(eligible) / 5)))
    val.update(rng.sample(sorted(DEV - set(eligible)), 20 - len(val)))
    return {str(s): "val" if s in val else "train" for s in sorted(DEV)}


def audit():
    index = load(VISUAL / "dataset_index.json")["episodes"]
    if len(index) != len(DEV) or {x["seed"] for x in index} != DEV:
        raise ValueError("expected exactly the 100 development seeds")
    verified = []
    for folder in ("collection", "zero_shot/local_100"):
        checks = load(ROOT / "outputs" / folder / "replay_checks.json")["episodes"]
        verified.append({r["episode_id"]: r for r in checks if r["verified"]})
    eligible = []
    tools = Counter()
    errors = Counter()
    counts = Counter()
    details = []
    for item in sorted(index, key=lambda x: x["seed"]):
        s = item["seed"]
        name = item["episode_id"]
        if name != f"episode_{s - 11999:06d}":
            raise ValueError(name)
        v, z = VISUAL / name, ZERO / name
        scenario = load(v / "scenario.yaml")
        if scenario["seed"] != s or scenario != load(z / "scenario.yaml"):
            raise ValueError(f"{name}: unpaired scenarios")
        m = load(v / "metrics.json")
        if (
            load(v / "metadata.json")["expert"] != "visual"
            or quality(m, "visual")["eligible"] != item["eligible"]
        ):
            raise ValueError(f"{name}: invalid expert quality gate")
        zm = load(z / "metrics.json")
        for replay, stats in zip(verified, [m, zm], strict=True):
            record = replay[name]
            if (
                record["calls"] != stats["tool_calls"]
                or abs(record["removed_ml"] - stats["removed_ml"]) > 1e-9
            ):
                raise ValueError(f"{name}: replay mismatch")
        calls = audit_episode(v)
        if item["eligible"]:
            eligible.append(s)
            tools.update(calls)
        check(z)
        behavior = analyze(z)
        flags = {
            k: behavior[k]
            for k in (
                "absolute_as_relative",
                "localized",
                "reobserved_after_enable",
                "moved",
                "pump_advanced",
            )
        }
        flags.update(
            {k: zm[k] for k in ("success", "false_completion", "claimed_complete", "protection")}
        )
        flags["no_removal"] = zm["removed_ml"] <= 1e-10
        incidents = Counter(
            (r.get("feedback") or {}).get("error") for r in rows(z / "interactions.jsonl")
        )
        incidents.pop(None, None)
        errors.update(incidents)
        counts.update(flags)
        details.append(
            dict(
                seed=s,
                episode_id=name,
                visual_eligible=item["eligible"],
                visual_exclusions=m["exclusions"],
                zero_shot=dict(**flags, errors=incidents, stop=zm["reason"]),
            )
        )
    result = dict(
        paired=len(index),
        visual_seeds=eligible,
        decisions=tools.total(),
        tools=tools,
        zero_shot=dict(episodes=counts, errors=errors),
        splits=split(eligible),
        details=details,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    dump(OUT / "audit.json", result)
    print(len(eligible), tools.total(), counts, errors)
    return result


if __name__ == "__main__":
    audit()
