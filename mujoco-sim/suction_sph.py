"""Scheme 3 · SPH blood flow with randomized surface bleeding and suction."""
from fluid_blood import SPHBlood
from suction_scene import SuctionScene


class SPHScene(SuctionScene):
    state_type = SPHBlood
    fluid_solver = True
    label = 'SPH'


if __name__ == '__main__':
    from suction_demo import run
    run(SPHScene, '方案 3 · SPH 流体')
