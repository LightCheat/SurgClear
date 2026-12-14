"""Continuous liquid sheet with a per-cell volume state."""
from suction_scene import SuctionScene
from suction_state import GridBlood


class GridScene(SuctionScene):
    state_type = GridBlood


if __name__ == '__main__':
    from suction_demo import run
    run(GridScene, '网格液量场')
