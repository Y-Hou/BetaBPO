"""MaxRL: centred rewards divided by the prompt's mean reward.

The 1 / mean-reward factor differs between prompts, so MaxRL is only distinct
from a rescaled baseline when training on more than one task.
"""


def coefficients(rewards, outcomes, features):
    rewards = rewards.double()
    factor = 1 / (rewards.mean() + 1e-6)
    return (rewards - rewards.mean()) * factor
