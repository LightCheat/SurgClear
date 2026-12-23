"""Export the causal sequences only. Media references are relative to the dataset."""

from .quality_filter import quality
from .trajectory_schema import VERSION, load, rows, write_line


def demonstration(folder):
    meta = load(folder / "metadata.json")
    if (
        meta["expert"] != "visual"
        or not quality(load(folder / "metrics.json"), meta["expert"])["eligible"]
    ):
        return None
    turns = [dict(role="user", content=meta["instruction"])]
    for item in rows(folder / "trajectory.jsonl"):
        i = item["step_id"]
        result = item["tool_response"]
        for field in ("rgb_path", "depth_path", "mask_path"):
            if field in result:
                result[field] = f"{folder.name}/{result[field]}"
        turns.append(dict(role="assistant", call_id=i, tool_call=item["tool_call"]))
        turns.append(dict(role="tool", call_id=i, result=result))
    return dict(episode_id=folder.name, schema_version=VERSION, messages=turns)


def export(root, path):
    from .audit import audit

    audit(root)
    count = decisions = 0
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8") as out:
        for item in load(root / "dataset_index.json")["episodes"]:
            data = demonstration(root / item["episode_id"])
            if data:
                count += 1
                decisions += (len(data["messages"]) - 1) // 2
                write_line(out, data)
    return dict(episodes=count, decisions=decisions)
