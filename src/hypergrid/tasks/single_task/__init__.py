"""One prompt selects reward A. All methods start from the same demonstrations."""

from pathlib import Path

from ...utils.grid import BOS, Grid
from ...utils.io import read_json

GRID_A = Grid(name='a', prompt_token=BOS, peaks=((2, 2), (2, 5), (5, 2), (5, 5)))
GRIDS = (GRID_A,)


def demonstrations():
    return (read_json(Path(__file__).with_name('demonstrations.json')),)
