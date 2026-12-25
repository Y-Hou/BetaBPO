"""GRPO: rewards standardized within the group."""


def standardize(rewards):
    rewards = rewards.double()
    return (rewards - rewards.mean()) / (rewards.std(correction=1) + 1e-6)


def coefficients(rewards, outcomes, features):
    return standardize(rewards)
