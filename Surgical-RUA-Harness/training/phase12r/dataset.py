"""Source-bound complete conversations and causal decision windows for v2."""

import hashlib
from collections import Counter
from pathlib import Path

from experts.suction_strategy import choose_sample
from rua_agent.context_manager import compact
from rua_agent.observation_manager import ObservationManager
from rua_agent.tool_executor import display
from training.sft.data_validator import verify_messages, verify_motion_evidence
from training.sft.dataset_builder import MIX
from training.sft.encoding import LIMIT, Encoder
from training.sft.spatial_data_generator import equivalent
from training.sft.termination_data_generator import finish
from training.sft.trajectory_converter import START, Turn, action, convert, picture
from trajectory_collection.trajectory_schema import dump, load, public, rows, write_line

from .recovery import BRANCHES
from .safety import DATA, EX, OUT
from .split import sha
from .windows import Windows


def digest(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


def conversation(trace, turns, answer):
    """Unabridged model-facing feedback as in ToolExecutor, including every measured sample."""
    messages = START.copy()
    state = ObservationManager()
    for r, t in zip(trace, turns, strict=True):
        result = public(r["tool_response"])
        for key in ("depth_path", "mask_path", "rgb_path"):
            result.pop(key, None)
        result.setdefault("ok", True)
        if t.name == "localize_blood" and not result.get("position_world"):
            result.update(ok=False, error="TARGET_LOST")
        if state.check(t.name, t.cmd["arguments"]):
            raise ValueError("expired frame")
        state.update(t.name, result)
        text = compact(display(result))
        content = (
            [dict(type="text", text=text), dict(type="image", image=t.image)] if t.image else text
        )
        messages.extend([action(t.cmd), dict(role="tool", name=t.name, content=content)])
    messages.append(answer)
    verify_messages(messages)
    return messages


def classify(row, history):
    reason = row["decision"]["reason_code"]
    if (
        reason
        in ("stop_intake", "clear_tissue", "final_disarm", "verify_pump_off", "confirm_clear_view")
        or row["decision"]["phase"] == "finish"
    ):
        return "termination"
    if reason == "fresh_view" and row["frame_id"] > 1:
        return "termination"
    if reason in ("measure_residual", "measure_region", "rank_from_tcp") and row["frame_id"] > 1:
        return "review"
    return "normal"


def generate(entry, windows, branches, root):
    name = entry["episode"]
    folder = EX / "accepted" / name
    if (
        sha(folder / "trajectory.jsonl") != entry["trajectory"]
        or sha(folder / "scenario.yaml") != entry["scenario"]
    ):
        raise ValueError("changed parent")
    trace = list(rows(folder / "trajectory.jsonl"))
    turns = convert(folder, root)
    metrics = load(folder / "metrics.json")
    final = finish(turns, dict(metrics, eligible=True), load(folder / "metadata.json")["policy"])
    if not final or not load(folder / "independent.json")["ok"]:
        raise ValueError("missing terminal proof")
    complete = conversation(trace, turns, final[0])

    def decision(i, kind, source, h, target, extra="", branch=None):
        # Only past turns enter window selection, including for error recovery.
        prompt = windows.context(h, extra)
        messages = prompt + [target]
        tool = verify_messages(messages)
        if source == "visual" and tool in ("move_to_pose", "move_relative"):
            verify_motion_evidence(messages, trace, i + 1)
        return dict(
            episode=name,
            seed=entry["seed"],
            split=entry["split"],
            step=i + 1,
            origin=source,
            branch=branch,
            kind=kind,
            messages=messages,
        )

    def examples():
        for i, t in enumerate(turns):
            if not t.feedback["ok"]:
                continue
            row = trace[i]
            yield decision(i, classify(row, turns[:i]), "visual", turns[:i], action(t.cmd))
            if (
                t.name in ("move_to_pose", "move_relative")
                and row["decision"]["reason_code"] != "restore_observation_pose"
            ):
                cmd, task = equivalent(
                    t.cmd, row["observation"]["robot_state"]["tcp"], row["tool_response"]
                )
                yield decision(i, "spatial", "equivalent_motion", turns[:i], action(cmd), task)
        yield decision(len(turns), "termination", "verified_finish", turns, final[0])
        for parent, kind in branches:
            if parent != name:
                continue
            directory = BRANCHES / name / kind
            branch = load(directory / "verified.json")
            if not branch["verified"] or branch["source"] != name or branch["sweep"] <= 0:
                raise ValueError("unverified recovery")
            history = turns[: branch["prefix"]]
            for j, r in enumerate(branch["transcript"]):
                if j in branch["labels"]:
                    if not r["feedback"]["ok"] or j == 0:
                        raise ValueError("dangerous supervision")
                    cat = "recovery"
                    if kind == "no_progress":
                        if r["cmd"]["name"] in ("set_suction", "retreat"):
                            cat = "termination"
                        if r["cmd"]["name"] == "detect_blood":
                            cat = "review"
                    yield decision(
                        len(history), cat, "branch", history, action(r["cmd"]), branch=kind
                    )
                path = picture(root, directory / r["image"]) if "image" in r else None
                feedback = r["feedback"]
                if r["cmd"]["name"] == "localize_blood" and feedback.get("samples"):
                    # The new recheck has had no successful intake yet. Keep a
                    # measured representative for each already localized patch.
                    feedback = dict(feedback, samples=[choose_sample(feedback, "multi", [])])
                history.append(Turn(r["cmd"], feedback, r["frame"], path))

    return complete, examples()


def bundle(entry, w, branches):
    name = entry["episode"]
    cache = OUT / "shards"
    cache.mkdir(exist_ok=True)
    path = cache / (name + ".jsonl")
    episode = DATA / "episodes" / (name + ".json")
    # Resume only if the underlying parent, branches, code and partition are unchanged.
    key = digest(
        [
            entry,
            [
                sha(p)
                for folder in (Path(__file__).parent, Path(__file__).parents[1] / "sft")
                for p in sorted(folder.glob("*.py"))
            ],
            [sha(BRANCHES / f / k / "verified.json") for f, k in branches if f == name],
        ]
    )
    info = path.with_suffix(".json")
    if not (
        path.exists()
        and info.exists()
        and episode.exists()
        and load(info) == dict(key=key, rows=sha(path), episode=sha(episode))
    ):
        full, examples = generate(entry, w, branches, DATA)
        tmp = path.with_suffix(".partial")
        dump(episode, dict(**entry, messages=full))
        with tmp.open("w") as stream:
            for row in examples:
                row["layout"] = w.encoder.layout(row["messages"])
                if row["layout"]["tokens"] > LIMIT:
                    raise ValueError((name, row["step"], row["kind"], row["layout"]))
                row["id"] = digest(row["messages"])
                write_line(stream, row)
        tmp.replace(path)
        dump(info, dict(key=key, rows=sha(path), episode=sha(episode)))
    return rows(path)


def build():
    manifest = load(EX / "manifests/split.json")
    branches = load(EX / "manifests/recovery.json")
    if len(manifest["episodes"]) != 100:
        raise ValueError("need 100 verified trajectories")
    for path in (DATA / "images", DATA / "episodes"):
        path.mkdir(exist_ok=True, parents=True)
    encoder = Encoder(DATA)
    win = Windows(encoder)
    dump(DATA / "tools.json", encoder.tools)
    dumps = Counter()
    counts = {}
    dropped = []
    used = {}
    raw_calls = 0
    for part in ("train", "validation"):
        output = DATA / (part + ".jsonl")
        tmp = output.with_suffix(".partial")
        counts[part] = Counter()
        with tmp.open("w") as stream:
            for e in manifest["episodes"]:
                if e["split"] != part:
                    continue
                raw_calls += e["calls"]
                for row in bundle(e, win, branches):
                    dumps[row["origin"]] += 1
                    key = row["id"]
                    src = [row["episode"], row["step"], row["origin"], row["branch"]]
                    if key in used:
                        dropped.append(dict(id=key, source=src, kept=used[key]))
                        continue
                    used[key] = src
                    write_line(stream, row)
                    counts[part][row["kind"]] += 1
                print(part, e["episode"], len(used), flush=True)
        tmp.replace(output)
    dump(DATA / "split_manifest.json", dict(**manifest, branches=branches))
    dump(DATA / "duplicates.json", dropped)
    report = dict(
        raw_calls=raw_calls,
        excluded_calls=raw_calls - dumps["visual"],
        raw_by_origin=dumps,
        pre_dedup=dumps.total(),
        removed=len(dropped),
        samples=len(used),
        counts=counts,
        mix=MIX,
        train_weight_per_row={k: p / counts["train"][k] for k, p in MIX.items()},
    )
    dump(DATA / "dataset_report.json", report)
    print(report)


if __name__ == "__main__":
    build()
