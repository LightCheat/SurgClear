"""Use the frozen D window; only add a compact public note after a trigger."""

from phase128.v1.policy import Policy, projection, make as original
from .signals import Tracker
from .common import require


class Extension(Policy):
    def __init__(self, folder, group):
        super().__init__(folder, "D")
        self.group = group
        self.tracker = Tracker()

    def update(self, ev, budget):
        super().update(ev, budget)
        self.tracker.update(projection(ev), terminal=bool(ev.get("stop")))

    def _notes(self, brief):
        notes = super()._notes(brief)
        if self.tracker.k is None:
            return notes
        b = self.progress.values
        extra = self.tracker.render(
            self.group, b["remaining_requests"], b["remaining_rounds"], compact=True
        )
        require(bool(extra), "trigger without note")
        return notes + [extra]

    def prompt(self):
        prompt = super().prompt()
        if self.tracker.k is not None:
            a = self.audit
            a.update(
                extra_tokens=a["feedback_tokens"] - a["progress_tokens"],
                signals=self.tracker.snapshot(),
                trigger_k=self.tracker.k,
                trigger_kind=self.tracker.kind,
            )
        return prompt


def make(root, group):
    if group in ("A", "D"):
        return original(root, group)
    require(group in ("D1", "D2"), "unknown arm")
    return Extension(root, group)
