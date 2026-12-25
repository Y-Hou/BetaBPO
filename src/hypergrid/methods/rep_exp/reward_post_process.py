"""HyperGrid RepExp adds a representation-based exploration bonus to GRPO.

We project trajectory features from the frozen SFT actor into `sparse_dim`
dimensions and center them within each prompt group. For reproducibility,
`projection_seed` fixes the sparse projection matrix throughout training.

We compute each trajectory's ridge leverage score from the centered features
of the whole group. We add `bonus` times that score to the original reward
before GRPO standardization. Groups with no valid trajectories receive no
exploration bonus.
"""
import math

import torch

from ..grpo.reward_post_process import standardize

NEEDS_FEATURES = True
_PROJECTIONS = {}


def validate(bonus, ridge, sparse_dim, projection_seed):
    if not (bonus >= 0 and ridge > 0):
        raise ValueError('RepExp needs bonus >= 0 and positive ridge')


def projection(feature_dim, sparse_dim, seed):
    """Sparse random projection with sklearn's 'auto' density, 1/sqrt(feature_dim)."""
    key = (feature_dim, sparse_dim, seed)
    if key not in _PROJECTIONS:
        generator = torch.Generator().manual_seed(seed)
        density = 1 / math.sqrt(feature_dim)
        keep = torch.rand((feature_dim, sparse_dim), generator=generator) < density
        signs = torch.randint(0, 2, (feature_dim, sparse_dim), generator=generator) * 2 - 1
        scale = math.sqrt(1 / density) / math.sqrt(sparse_dim)
        _PROJECTIONS[key] = (keep * signs).double() * scale
    return _PROJECTIONS[key]


def leverage_bonus(features, ridge, sparse_dim, projection_seed):
    projected = features.detach().double() @ projection(features.shape[1], sparse_dim, projection_seed)
    centred = projected - projected.mean(0)
    covariance = centred.T @ centred + ridge * torch.eye(sparse_dim, dtype=torch.float64)
    return (centred * torch.linalg.solve(covariance, centred.T).T).sum(1)


def coefficients(rewards, outcomes, features, bonus, ridge, sparse_dim, projection_seed):
    rewards = rewards.double()
    if not rewards.gt(0).any():
        return standardize(rewards)
    leverage = leverage_bonus(features, ridge, sparse_dim, projection_seed)
    return standardize(rewards + bonus * leverage)
