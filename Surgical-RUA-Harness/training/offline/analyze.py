"""Rebuild all tables from local rows after a complete run. Does not load a model."""

import csv
import math
from collections import Counter
from itertools import combinations

from training.sft.v0_data import KINDS, dump

from .metrics import decision, motion_groups, paired, summarize
from .protocol import MODELS, OUT, V0, ensure, expert, inputs, load, rows, target


def checked(key, task, split, panel):
    records = list(rows(OUT / key / f"{task}_{split}.jsonl"))
    ensure(len(records) == len(panel), "incomplete " + key + task + split)
    for i, (r, x) in enumerate(zip(records, panel, strict=True)):
        ensure(
            r["index"] == i
            and r["model"] == key
            and r["id"] == x["id"]
            and r["kind"] == x["kind"]
            and r["seed"] == x["seed"]
            and r["seconds"] > 0,
            "row alignment",
        )
        o = r["output"]
        if task == "generate":
            ensure(
                o["input_tokens"] == x["layout"]["label_start"]
                and 0 < o["generated_tokens"] <= 220,
                "generation shape",
            )
        else:
            ensure(
                o["n"]
                == x["layout"]["label_end"] - x["layout"]["label_start"]
                == sum(t[0] for t in o["fields"].values())
                and math.isclose(o["total"], sum(t[1] for t in o["fields"].values()))
                and math.isfinite(o["total"]),
                "NLL alignment",
            )
            args = expert(x).get("arguments", {})
            ensure(
                bool(o["fields"]["xyz"][0]) == ("position_m" in args or "delta_m" in args)
                and bool(o["fields"]["rotation"][0]) == ("quaternion_wxyz" in args),
                "token fields",
            )
    return records


def nll_stats(rec, panel):
    def summarize_part(items):
        n = sum(o["n"] for o in items)
        total = sum(o["total"] for o in items)
        fields = {}
        for field in ("xyz", "rotation", "rest"):
            count = sum(o["fields"][field][0] for o in items)
            mass = sum(o["fields"][field][1] for o in items)
            fields[field] = dict(
                tokens=count,
                loss=mass / count if count else None,
                contribution=mass / n,
                total=mass,
            )
        return dict(n=len(items), tokens=n, total=total, loss=total / n, fields=fields)

    out = {"all": summarize_part([x["output"] for x in rec])}
    for k in KINDS:
        out[k] = summarize_part([x["output"] for x in rec if x["kind"] == k])
    for t in sorted({target(x) for x in panel}):
        out[t] = summarize_part(
            [x["output"] for x, y in zip(rec, panel, strict=True) if target(y) == t]
        )
    return out


def paired_motion(group):
    # The same source motion occurs once as a policy turn and once as a conversion prompt.
    normal = {(x["seed"], x["step"]): x for x in group if x["kind"] == "normal" and x["motion"]}
    table = Counter()
    for row in group:
        if row["kind"] != "spatial":
            continue
        ref = normal[(row["seed"], row["step"])]
        table[(int(ref["close"]), int(row["close"]))] += 1
    ensure(sum(table.values()) == 210, "motion pair count")
    return dict(
        neither=table[0, 0], natural_only=table[1, 0], conversion_only=table[0, 1], both=table[1, 1]
    )


def compare(group):
    result = {}
    for left, right in combinations(MODELS, 2):
        stats = {}
        for metric in [
            "tool",
            "close",
            "position_pass",
            "pose_pass",
            "normal_close",
            "spatial_close",
        ]:

            def select(g, metric=metric):
                if metric.endswith("_pass"):
                    return [x for x in g if x["motion"]]
                if metric.endswith("_close"):
                    return [x for x in g if x["motion"] and x["kind"] == metric.split("_")[0]]
                return g

            stats[metric] = paired(
                select(group[left]),
                select(group[right]),
                metric.split("_")[-1] if metric.endswith("_close") else metric,
            )
        result[left + "_to_" + right] = stats
    return result


def write_csv(path, items):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def flatten(record):
    row = {k: v for k, v in record.items() if k != "motion"}
    motion = record["motion"] or {}
    for k in [
        "distance_mm",
        "explicit",
        "other_representation",
        "error_mm",
        "rotation_deg",
        "vector_swap",
        "position_pass",
        "same_position_pass",
        "pose_pass",
    ]:
        row[k] = motion.get(k)
    row.update(
        zip(["dx_mm", "dy_mm", "dz_mm"], motion.get("components_mm") or [None] * 3, strict=True)
    )
    return row


def analyze():
    panels, sha = inputs()
    meta = load(OUT / "manifest.json")
    ensure(
        sha == meta["data"]
        and {k: [x["id"] for x in v] for k, v in panels.items()} == meta["panels"],
        "different inputs",
    )
    ensure(load(OUT / "full_done.json")["done"] == 28944, "not finished")
    val = panels["validation"]
    results = {}
    details = {}
    nll = []
    decisions = []
    outputs = {}
    for key in MODELS:
        rec = checked(key, "generate", "validation", val)
        group = [decision(x, r["output"]) for x, r in zip(val, rec, strict=True)]
        outputs[key] = [r["output"] for r in rec]
        details[key] = group
        summary = summarize(group)
        summary["matched_motions"] = paired_motion(group)
        summary["seconds"] = sum(x["seconds"] for x in rec)
        summary["output_tokens"] = sum(x["gen_tokens"] for x in group)
        old = "original" if key == "original" else key
        previous = load(V0 / f"examples/{old}.json")
        tokens = {x["id"]: x["output"]["token_hash"] for x in previous}
        overlap = [x for x in rec if x["id"] in tokens]
        ensure(len(overlap) == 25, "V0 generation sample mismatch")
        summary["repeat_25"] = sum(tokens[x["id"]] == x["output"]["token_hash"] for x in overlap)
        summary["train_motion"] = {}
        for split, g in (("validation", group), ("train_motion", None)):
            if g is None:
                train = panels[split]
                records = checked(key, "generate", split, train)
                g = [decision(x, r["output"]) for x, r in zip(train, records, strict=True)]
                summary["train_motion"] = motion_groups(g)
            decisions.extend(dict(model=key, split=split, **flatten(x)) for x in g)
        for split in ("validation", "matched_train"):
            records = checked(key, "nll", split, panels[split])
            stats = nll_stats(records, panels[split])
            summary[split + "_loss"] = stats
            for k, obj in stats.items():
                nll.append(
                    dict(
                        model=key,
                        split=split,
                        category=k,
                        n=obj["n"],
                        tokens=obj["tokens"],
                        loss=obj["loss"],
                        **{
                            f"{field}_{metric}": result
                            for field, values in obj["fields"].items()
                            for metric, result in values.items()
                        },
                    )
                )
        if key != "original":
            previous = load(V0 / f"metrics/{key}.json")
            for k in ["all", *KINDS]:
                ensure(
                    math.isclose(
                        summary["validation_loss"][k]["loss"],
                        previous["validation"]["scores"][k]["loss"],
                        abs_tol=1e-5,
                    ),
                    "loss mismatch " + key + k,
                )
        results[key] = summary
    data = dict(models=results, paired=compare(details))
    dump(OUT / "summary.json", data)
    write_csv(OUT / "decisions.csv", decisions)
    write_csv(OUT / "loss.csv", nll)
    write_csv(
        OUT / "tools.csv",
        [dict(model=m, tool_name=t, **v) for m, s in results.items() for t, v in s["tools"].items()],
    )
    write_csv(
        OUT / "motions.csv",
        [
            dict(
                model=m,
                split=part,
                group=k,
                **{name: val for name, val in group.items() if not isinstance(val, (dict, list))},
                **{
                    f"{name}_{metric}": num
                    for name, stats in group.items()
                    if isinstance(stats, dict)
                    for metric, num in stats.items()
                },
                **{
                    f"{name}_{axis}": num
                    for name, stats in group.items()
                    if isinstance(stats, list)
                    for axis, num in zip("xyz", stats, strict=True)
                },
            )
            for m, s in results.items()
            for part in ("motion", "train_motion")
            for k, group in s[part].items()
        ],
    )
    dump(
        OUT / "cases.json",
        [
            dict(
                id=x["id"],
                seed=x["seed"],
                kind=x["kind"],
                step=x["step"],
                gold=expert(x),
                predictions={
                    m: dict(text=outputs[m][i]["text"], **flatten(details[m][i])) for m in MODELS
                },
            )
            for i, x in enumerate(val)
        ],
    )
    return data


if __name__ == "__main__":
    print({k: (r["tool"], r["close"]) for k, r in analyze()["models"].items()})
