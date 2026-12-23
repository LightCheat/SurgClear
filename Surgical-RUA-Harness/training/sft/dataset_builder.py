"""Build decision windows from the frozen development cohort only."""

import hashlib
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from rua_agent.context_manager import compact
from trajectory_collection.trajectory_schema import dump, load, rows, write_line

from .audit import DATA, OUT, VISUAL, ZERO, audit
from .download import MANIFEST
from .encoding import LIMIT, Encoder, images
from .recovery_data_generator import branches, guard_probes
from .spatial_data_generator import equivalent
from .termination_data_generator import finish
from .trajectory_converter import Turn, action, convert, window
from .visual_recheck import continuation, recheck

MIX = {"normal": 0.35, "spatial": 0.25, "recovery": 0.20, "review": 0.10, "termination": 0.10}


def examples(item, checked, root, rechecks):
    name = item["episode_id"]
    folder = VISUAL / name
    turns = convert(folder, root)
    raw = list(rows(folder / "trajectory.jsonl"))
    eligible = item["visual_eligible"]

    def example(history, idx, kind, origin, label=None, **kw):
        target = label or action(turns[idx].cmd)
        return dict(
            seed=item["seed"],
            source_episode=name,
            source_step=idx + 1 if idx is not None else None,
            kind=kind,
            origin=origin,
        ), window(history, target, kind, **kw)

    for i, t in enumerate(turns):
        if not t.feedback["ok"]:
            continue
        r = raw[i]
        reason = r["decision"]["reason_code"]
        prev = turns[i - 1] if i else None
        if (
            prev
            and prev.feedback.get("warning") == "NO_SUCTION_PROGRESS"
            and t.name == "localize_blood"
        ):
            yield example(turns[:i], i, "recovery", "visual" if eligible else "observed_stall")
        elif eligible:
            kind = "normal"
            if (
                reason in ("final_disarm", "verify_pump_off", "stop_intake", "clear_tissue")
                or r["decision"]["phase"] == "finish"
            ):
                kind = "termination"
            elif (
                (
                    t.name == "detect_blood"
                    or (t.name == "localize_blood" and prev.name == "detect_blood")
                    or reason == "confirm_clear_view"
                )
                and t.frame
                and t.frame >= 2
            ):
                kind = "review"
            elif prev and prev.feedback.get("error") == "TARGET_LOST":
                kind = "recovery"
            yield example(turns[:i], i, kind, "visual")
        if (
            eligible
            and t.name in ("move_to_pose", "move_relative")
            and reason != "restore_observation_pose"
        ):
            label, extra = equivalent(
                t.cmd, r["observation"]["robot_state"]["tcp"], r["tool_response"]
            )
            yield example(turns[:i], i, "spatial", "equivalent_motion", action(label), extra=extra)
    done = finish(turns, load(folder / "metrics.json"), load(folder / "metadata.json")["policy"])
    if done:
        label, required = done
        yield example(turns, None, "termination", "verified_finish", label, required=required)
    if eligible:
        for i, failed in guard_probes(turns):
            yield example(turns[:i] + [failed], i, "recovery", "guard_probe")
    if name in rechecks:
        for history, t in continuation(name, rechecks[name], root):
            kind = {
                "observe_scene": "termination",
                "detect_blood": "review",
                "localize_blood": "recovery",
            }[t.name]
            yield example(history, len(history), kind, "false_completion_recheck", action(t.cmd))
    for branch in checked:
        if branch["seed"] != item["seed"]:
            continue
        i = branch["correction_step"] - 1
        if branch["origin"] == "local":
            source = convert(ZERO / name, root)
            if (
                source[i - 1].cmd != branch["rejected"]
                or source[i - 1].feedback != branch["feedback"]
            ):
                raise ValueError("local branch mismatch")
            yield example(source[:i], i, "recovery", "local_replay", action(source[i].cmd))
        else:
            if (
                not eligible
                or turns[i].name != "get_tcp_pose"
                or turns[i + 1].name != "move_to_pose"
            ):
                raise ValueError("unexpected expert prefix")
            failed = Turn(branch["rejected"], branch["feedback"], turns[i - 1].frame)
            for j in (i, i + 1):
                meta, prompt = example(
                    turns[:i] + [failed] + turns[i:j],
                    j,
                    "recovery",
                    "corrected_local" if branch["negative_step"] else "ik_probe",
                    required=[i],
                )
                meta["rejected_step"] = branch["negative_step"]
                yield meta, prompt


def build(report, verified, rechecks, dest=DATA):
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest) as stage, ExitStack() as stack:
        root = Path(stage)
        (root / "images").mkdir()
        encoder = Encoder(root)
        dump(root / "tools.json", encoder.tools)
        counts = {s: Counter() for s in ("train", "val")}
        origins = {s: Counter() for s in counts}
        files = {
            s: stack.enter_context((root / f"{s}.jsonl").open("w", encoding="utf8")) for s in counts
        }
        pictures = set()
        lengths = []
        ids = set()
        for item in report["details"]:
            split = report["splits"][str(item["seed"])]
            for meta, (assemble, n) in examples(item, verified["verified"], root, rechecks):
                # All required evidence must fit. Shorten optional history in complete pairs only.
                for optional in dict.fromkeys([n, n // 2, 0]):
                    messages = assemble(optional)
                    layout = encoder.layout(messages)
                    if layout["tokens"] <= LIMIT:
                        break
                else:
                    raise ValueError(f"required context too large {meta} {layout}")
                key = hashlib.sha256(compact([meta, messages]).encode()).hexdigest()[:24]
                if key in ids:
                    raise ValueError(f"duplicate {key}")
                ids.add(key)
                counts[split][meta["kind"]] += 1
                origins[split][meta["origin"]] += 1
                lengths.append(layout["tokens"])
                pictures.update(images(messages))
                write_line(files[split], dict(id=key, **meta, layout=layout, messages=messages))
            if item["seed"] % 10 == 9:
                print(item["seed"], len(ids), flush=True)
        for f in files.values():
            f.close()
        report = dict(
            version=1,
            model=MANIFEST["repo"],
            revision=MANIFEST["revision"],
            visual_episodes=len(report["visual_seeds"]),
            audited_calls=report["decisions"],
            excluded_calls=report["decisions"] - sum(c["visual"] for c in origins.values()),
            splits=report["splits"],
            counts=counts,
            origins=origins,
            images=len(pictures),
            samples=len(ids),
            max_tokens=max(lengths),
            limit=LIMIT,
            suggested_sampling=MIX,
            train_weight_per_row={k: p / counts["train"][k] for k, p in MIX.items()},
        )
        dump(root / "dataset_report.json", report)
        (dest / "images").mkdir(exist_ok=True)
        for image in pictures:
            (root / image).replace(dest / image)
        for filename in ("train.jsonl", "val.jsonl", "tools.json", "dataset_report.json"):
            (root / filename).replace(dest / filename)
        print(report["counts"], report["origins"], report["max_tokens"])
        return report


def main(replay=True):
    report = audit()
    verified = branches(report) if replay else load(OUT / "branches.json")
    reviews = recheck(report) if replay else load(OUT / "rechecks.json")
    build(report, verified, reviews)


if __name__ == "__main__":
    main()
