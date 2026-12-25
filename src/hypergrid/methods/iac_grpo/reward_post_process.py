"""IAC-GRPO (arXiv:2601.15609): GRPO advantages, positives scaled by (G - |S+|)^alpha.

S+ is the set of trajectories with positive GRPO advantage.
"""
from ..grpo.reward_post_process import standardize


def validate(alpha):
    if not alpha >= 0:
        raise ValueError('IAC-GRPO needs alpha >= 0')


def coefficients(rewards, outcomes, features, alpha):
    advantage = standardize(rewards)
    positive = advantage.gt(0)
    scale = float((len(advantage) - int(positive.sum())) ** alpha)
    # Multiply positives by `scale` and the rest by exactly 1. Keep this form: it fixes the rounding.
    return advantage * (1 + positive.double() * (scale - 1))
