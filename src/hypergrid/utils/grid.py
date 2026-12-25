"""The HyperGrid task: walk an H x H grid from (0, 0) with RIGHT / UP, then TERMINATE.

Reward depends only on the cell where the walk terminates: four peaks, their
horizontal and vertical neighbours ("shoulders"), and a small background reward.
Leaving the grid gives zero.
"""
import math
from dataclasses import dataclass

import torch

# Token ids. RIGHT and UP are also the coordinate axis they increment (x = 0, y = 1).
RIGHT, UP, TERMINATE, BOS, PAD = range(5)


@dataclass(frozen=True)
class Grid:
    """One reward function and the prompt that selects it."""

    name: str
    prompt_token: int
    peaks: tuple
    height: int = 8
    base_reward: float = 0.1          # every cell
    shoulder_increment: float = 0.5   # added on the peaks and their four neighbours
    peak_increment: float = 2.0       # added on the peaks, so a peak pays 0.1 + 0.5 + 2.0

    def __post_init__(self):
        if type(self.height) is not int:
            raise ValueError("Grid height must be an integer")
        rewards = (self.base_reward, self.shoulder_increment, self.peak_increment)
        if any(not math.isfinite(value) or value <= 0 for value in rewards):
            raise ValueError("Base reward and both reward increments must be positive and finite")
        if self.prompt_token in (RIGHT, UP, TERMINATE, PAD):
            raise ValueError("The prompt token must differ from the actions and PAD")
        peaks = tuple(tuple(cell) for cell in self.peaks)
        object.__setattr__(self, 'peaks', peaks)
        inner = all(0 < x < self.height - 1 and 0 < y < self.height - 1 for x, y in peaks)
        if len(peaks) != 4 or len(set(peaks)) != 4 or not inner:
            raise ValueError("A task needs four distinct peaks away from the grid border")
        if min(abs(a[0] - b[0]) + abs(a[1] - b[1]) for i, a in enumerate(peaks) for b in peaks[i + 1:]) < 3:
            raise ValueError("Peak shoulders must not touch")

    @property
    def max_new_tokens(self):
        """Longest trajectory: H - 1 moves along each axis, then TERMINATE."""
        return 2 * (self.height - 1) + 1

    def outcome_index(self, x, y):
        """Position of cell (x, y) in a terminal distribution."""
        return x * self.height + y

    @property
    def invalid_outcome(self):
        """Position of the single bucket shared by all invalid trajectories."""
        return self.height ** 2

    def rewards(self, states):
        """Reward of terminating at each (x, y) in `states`; zero outside the grid."""
        peaks = torch.tensor(self.peaks)
        distance = (states[..., None, :] - peaks).abs().sum(-1).amin(-1)   # Manhattan distance to the nearest peak
        reward = torch.full(distance.shape, self.base_reward, dtype=torch.float64)
        reward += self.shoulder_increment * distance.le(1)
        reward += self.peak_increment * distance.eq(0)
        valid = ((states >= 0) & (states < self.height)).all(-1)
        return reward * valid

    def reward_map(self):
        axis = torch.arange(self.height)
        return self.rewards(torch.cartesian_prod(axis, axis)).reshape(self.height, self.height)
