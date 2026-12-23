"""Causal history selection. The selector has no access to the target assistant turn."""

from functools import lru_cache

import numpy as np

from rua_agent.context_manager import compact
from training.sft.encoding import LIMIT, images
from training.sft.trajectory_converter import START, find


class Windows:
    def __init__(self, encoder):
        self.encoder = encoder
        self.base = encoder.render(START)
        self.prefix = len(encoder.tok.encode(self.base, add_special_tokens=False))
        self._sizes = lru_cache(4096)(self._cost)

    def _cost(self, serialized):
        import json

        messages = json.loads(serialized)
        rendered = self.encoder.render(START + messages)
        if not rendered.startswith(self.base):
            raise ValueError("template mismatch")
        return len(
            self.encoder.tok.encode(rendered[len(self.base) :], add_special_tokens=False)
        ) + sum(self.encoder.patches(p) - 1 for p in images(messages))

    def context(self, h, extra=""):
        if not h:
            return START.copy()
        views = find(h, "observe_scene")
        start = views[-1] if views else 0
        cycle = range(start, len(h))
        keep = {len(h) - 1}
        if views:
            keep.add(start)
        for i in cycle:
            if h[i].name == "detect_blood":
                keep.add(i)
        previous = views[-2] if len(views) > 1 else None
        review = h[-1].name in ("observe_scene", "detect_blood") and previous is not None
        complete = (
            h[-1].name == "check_collision" and len(h) >= 2 and h[-2].name == "get_suction_state"
        )
        if review or complete:
            keep.add(previous)
            if h[previous + 1].name == "detect_blood":
                keep.add(previous + 1)
            for fn in ("retreat", "wait", "set_suction"):
                keep.update(find(h, fn)[-1:])
        # Note which frame is valid even if all rendered views are historical.
        note = dict(valid_frame=h[-1].frame)
        for t in reversed(h):
            if "pump" in t.feedback and t.name != "check_motion_status":
                note["pump"] = t.feedback["pump"]
                break
            if "enabled" in t.feedback:
                note["pump"] = t.feedback["enabled"]
                break
        motions = [
            i
            for i in cycle
            if h[i].name in ("move_to_pose", "move_relative", "retreat") and h[i].feedback["ok"]
        ]
        locs = [i for i in cycle if h[i].name == "localize_blood"]
        retreat = [i for i in motions if h[i].name == "retreat"]
        if retreat and motions[-1] == retreat[-1]:
            note["home_tcp"] = h[0].feedback["tcp"]
        if motions:
            keep.add(motions[-1])
        if locs and not retreat and not extra:
            if motions:
                xy = h[motions[0]].cmd["arguments"]["position_m"][:2]

                def distance(i):
                    samples = h[i].feedback.get("samples")
                    return (
                        np.linalg.norm(np.subtract(samples[0]["position_world"][:2], xy))
                        if samples
                        else np.inf
                    )

                keep.add(min(locs, key=distance))
            elif len(locs) <= 5:
                keep.update(locs)
            else:
                # Compact all already observed candidates when there are many regions.
                note["patches"] = [
                    [
                        h[i].feedback["target_id"],
                        s["position_world"],
                        s["surface_normal_world"],
                        s["nearby_top_m"],
                    ]
                    for i in locs
                    for s in h[i].feedback.get("samples", [])
                ]
        errors = [i for i in cycle if not h[i].feedback["ok"]]
        if errors:
            keep.add(errors[-1])
        if h[-1].name == "wait" and note.get("pump"):
            keep.update(find(h, "set_suction")[-1:])
        if complete:
            keep.update(find(h, "get_suction_state")[-1:])
        if h[-1].name == "check_collision" and len(h) >= 2 and h[-2].name == "check_motion_status":
            keep.add(len(h) - 2)
        summary = [
            dict(
                role="user", content="公开历史节选。按调用顺序列出，旧图仅供对比。" + compact(note)
            )
        ]
        end = [dict(role="user", content=extra)] if extra else []
        budget = (
            LIMIT
            - 210
            - self.prefix
            - self._sizes(compact(summary))
            - (self._sizes(compact(end)) if end else 0)
        )
        cache = {}

        def pair(i):
            if i not in cache:
                cache[i] = h[i].pair()
            return cache[i]

        def cost(i):
            return self._sizes(compact(pair(i)))

        budget -= sum(cost(i) for i in keep)
        # If a long multi-region review is too large, retain exact frames and
        # detections. Earlier status checks are optional, never half a pair.
        if budget < 0:
            for i in sorted(keep):
                if (
                    i != len(h) - 1
                    and h[i].name in ("check_motion_status", "wait", "set_suction")
                    and not complete
                ):
                    keep.remove(i)
                    budget += cost(i)
                    if budget >= 0:
                        break
        for i in range(len(h) - 1, max(-1, len(h) - 11), -1):
            if i in keep or h[i].name in ("observe_scene", "detect_blood", "localize_blood"):
                continue
            if cost(i) <= budget:
                keep.add(i)
                budget -= cost(i)
        return START + summary + [m for i in sorted(keep) for m in pair(i)] + end
