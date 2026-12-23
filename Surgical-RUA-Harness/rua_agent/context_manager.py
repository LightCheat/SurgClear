"""Keep complete call/result pairs, with only the latest valid image sent to the VLM."""

import json
from pathlib import Path

SYSTEM = (Path(__file__).parent / "prompts/system_prompt.txt").read_text(encoding="utf8").strip()


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class Context:
    def __init__(self, instruction, system=SYSTEM):
        self.start = [dict(role="system", content=system), dict(role="user", content=instruction)]
        self.pairs = []
        self.image = None
        self.latest = {}

    def inputs(self):
        # Bound by both characters and complete turns, without dangling tool replies.
        used = 0
        retained = []
        for pair in self.pairs[::-1]:
            used += len(compact(pair))
            if retained and (used > 13200 or len(retained) >= 24):
                break
            retained.append(pair)
        messages = list(self.start)
        if len(retained) < len(self.pairs):
            messages.append(
                dict(role="user", content="历史已截短。最近的公开反馈摘要 " + compact(self.latest))
            )
        for pair in retained[::-1]:
            messages.extend(pair)
        images = {}
        if self.image:
            key, data, index = self.image
            images[key] = data
            # Attach to its associated tool response; avoid repeating bytes in the log.
            idx = len(messages) - 2 * (len(self.pairs) - index - 1)
            if index < len(self.pairs) - len(retained):
                idx = len(messages)
            messages.insert(idx, dict(role="user", content="当前相机观测 " + key, image_ref=key))
        return messages, images

    def append(self, turn, cmd, result, image=None):
        if result.get("frame_expired"):
            self.image = None
            self.latest.pop("perception", None)
        if image is not None:
            self.image = (f"rgb/{result['frame_id']:06d}.png", image, len(self.pairs))
        if cmd is None:
            self.pairs.append(
                [
                    dict(role="assistant", content="无效输出"),
                    dict(role="user", content=compact(result)),
                ]
            )
            return
        name = cmd["name"]
        if result.get("ok"):
            if name == "detect_blood":
                self.latest["perception"] = dict(
                    frame_id=result["frame_id"], visible_pixels=result["visible_pixels"]
                )
            if name == "get_tcp_pose" or "tcp" in result:
                self.latest["tcp"] = result.get("tcp", result)
            if name in ("set_suction", "get_suction_state", "set_suction_level"):
                self.latest["suction"] = result
            if "pump" in result:
                self.latest["suction"] = dict(enabled=result["pump"])
        cid = f"call_{turn}"
        fn = dict(name=name, arguments=compact(cmd["arguments"]))
        self.pairs.append(
            [
                dict(
                    role="assistant",
                    content=None,
                    tool_calls=[dict(id=cid, type="function", function=fn)],
                ),
                dict(role="tool", tool_call_id=cid, content=compact(result)),
            ]
        )
