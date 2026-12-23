"""Build a local, offline viewer of tool events and their last observed image."""

import json
import os
from pathlib import Path
from urllib.parse import quote

from .trajectory_schema import rows


def build_viewer(root, output, entries, result, threshold):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    data = dict(
        root=quote(os.path.relpath(root, output)), summary=result, threshold=threshold, episodes=[]
    )
    for item in entries:
        events = []
        for row in rows(root / item["episode_id"] / "trajectory.jsonl"):
            events.append(
                [
                    row["frame_id"],
                    row["end_time"],
                    row["decision"],
                    row["tool_call"],
                    row["tool_response"],
                ]
            )
        data["episodes"].append(dict(**item, events=events))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (output / "index.html").write_text(template.replace("__DATA__", payload), encoding="utf8")
