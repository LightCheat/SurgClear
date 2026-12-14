"""Scheme 3 · PBF blood flow with randomized surface bleeding and suction."""
from fluid_blood import PBFBlood
from suction_scene import SuctionScene


class PBFScene(SuctionScene):
    state_type = PBFBlood
    fluid_solver = True
    label = 'PBF'


if __name__ == '__main__':
    from suction_demo import run
    run(PBFScene, '方案 3 · PBF 流体')
