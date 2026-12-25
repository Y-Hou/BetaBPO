"""Two prompts select different rewards. Each contributes half of every SFT and RL update."""

from ...utils import dataset
from ...utils.grid import Grid
from .. import single_task

GRID_B = Grid(name='b', prompt_token=5, peaks=((1, 4), (3, 1), (4, 6), (6, 3)))
GRIDS = (single_task.GRID_A, GRID_B)


def demonstrations():
    routes_b = dataset.demonstrations(GRID_B, seed=7, counts=(1, 2, 2, 3))
    return (*single_task.demonstrations(), routes_b)
