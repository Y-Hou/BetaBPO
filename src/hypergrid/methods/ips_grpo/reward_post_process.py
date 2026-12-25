"""IPS-GRPO (arXiv:2601.21669, Algorithm 1): reward / outcome frequency in the group, then standardize.

An outcome is the terminal cell; all invalid trajectories share one zero-reward outcome.
"""
import torch

from ..grpo.reward_post_process import standardize


def coefficients(rewards, outcomes, features):
    _, inverse, counts = torch.unique(outcomes, return_inverse=True, return_counts=True)
    frequency = (counts[inverse].double() / len(rewards)).clamp_min(1e-6)
    return standardize(rewards.double() / frequency)
