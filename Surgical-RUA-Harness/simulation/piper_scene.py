"""Local subclasses loaded by environment.make_scenario with the simulator on sys.path."""

import sys

from .environment import SIM

if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

from scenario_generator.scene import ScenarioScene
from suction_state import GridBlood


class IntakeFilm(GridBlood):
    """Keep GridBlood's downward, unobstructed cells and reject those behind the actual mouth."""

    pinned = False

    def advance(self, seconds):
        if self.pinned:
            if self.bleeding:
                raise RuntimeError("固定积血场景不允许新增出血")
            self.time += seconds
            return
        super().advance(seconds)

    intake_axis = (0.0, 0.0, -1.0)

    def weights(self, tip, xyz, radius):
        weights = super().weights(tip, xyz, radius)
        weights[(xyz - tip) @ self.intake_axis < 0] = 0
        return weights


class PiperScene(ScenarioScene):
    state_type = IntakeFilm

    def step(self, dt):
        # ScenarioScene.step would invoke its kinematic playback and overwrite qpos.
        raise RuntimeError("请通过 PiperController 的运动工具或 wait() 推进控制场景")

    def advance_blood(self, level):
        """Catch up with already integrated robot time. Internal lengths are mm."""
        f = self.film
        dt = self.data.time - f.time
        self.elapsed = self.data.time
        site = self.data.site("suction_tip")
        self.tip[:] = site.xpos * 1000 - self.origin
        emitted, removed = f.emitted_ml, f.sucked_ml
        f.rate = self.episodes.step_rate(dt, self.bleeding, emitted)
        f.bleeding = self.bleeding and f.rate > 0
        f.advance(dt)
        f.intake_axis = -site.xmat.reshape(3, 3)[:, 2]
        if self.pump:
            f.suction(self.tip, self.radius, self.flow * level * dt)
        self._metrics(dt, f.sucked_ml - removed, f.emitted_ml - emitted, f.volume_ml * dt, False)
