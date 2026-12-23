from dataclasses import dataclass, field


@dataclass
class Progress:
    """Track observable progress, including ID churn after components split."""

    max_stalls: int
    threshold: int
    clear_frames: int
    max_operations: int
    clear: int = 0
    stalls: int = 0
    operations: int = 0
    previous: tuple | None = None
    strikes: dict = field(default_factory=dict)
    blocked: set = field(default_factory=set)
    history: list = field(default_factory=list)

    def observe(self, pixels):
        if self.previous is not None:
            target, before = self.previous
            if before - pixels < max(5, 0.025 * before):
                self.fail(target)
            else:
                self.stalls = 0
                self.strikes.pop(target, None)
            self.previous = None
        self.clear = self.clear + 1 if pixels <= self.threshold else 0

    def fail(self, target):
        self.stalls += 1
        self.strikes[target] = self.strikes.get(target, 0) + 1
        if self.strikes[target] >= 2:
            self.blocked.add(target)

    def stop(self):
        if self.clear >= self.clear_frames:
            return "visually_clear"
        if self.clear:
            return None
        if self.operations >= self.max_operations:
            return "operation_limit"
        if self.stalls >= self.max_stalls:
            return "no_progress"
        return None
