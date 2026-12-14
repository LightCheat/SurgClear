"""Continuous liquid sheet reconstructed from non-rigid virtual particles."""
from suction_scene import SuctionScene
from suction_state import VirtualBlood


class VirtualScene(SuctionScene):
    state_type = VirtualBlood


if __name__ == '__main__':
    from suction_demo import run
    run(VirtualScene, '虚拟粒子')
