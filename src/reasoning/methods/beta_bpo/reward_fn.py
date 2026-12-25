"""Return verifier rewards and attach uncentered ridge leverage to each response."""

import math
import os

import numpy as np

from ... import tasks
from ...utils import features
from .formula import LEVERAGE_METADATA_KEY


def compute_uncentered_leverage_scores(rows, lamb):
    """Diagonal of H (λI + HᵀH)⁻¹ Hᵀ, with all group members in H."""
    if not math.isfinite(lamb) or lamb <= 0:
        raise ValueError("Ridge lambda must be positive and finite")
    hidden = features.feature_matrix(rows)
    covariance = lamb * np.eye(hidden.shape[1]) + hidden.T @ hidden
    if not np.isfinite(covariance).all():
        raise ValueError("Nonfinite covariance")
    whitened = np.linalg.solve(np.linalg.cholesky(covariance), hidden.T)
    scores = np.square(whitened).sum(axis=0)
    if not np.isfinite(scores).all() or (scores <= 0).any():
        raise ValueError("Leverage scores must be finite and strictly positive")
    return scores.tolist()


async def reward_fn(args, samples, **kwargs):
    if not isinstance(samples, list):
        raise TypeError("βBPO requires --group-rm")
    if not samples:
        return []
    rewards = await tasks.reward_fn(args, samples, **kwargs)
    if len(rewards) != len(samples) or not all(map(math.isfinite, rewards)):
        raise ValueError("Invalid verifier reward batch")
    seed = int(os.environ.get("BETA_BPO_PROJECTION_SEED", "42"))
    projected = await features.response_features(samples, projection_seed=seed)
    scores = compute_uncentered_leverage_scores(projected, float(os.environ.get("BETA_BPO_RIDGE", "0.1")))
    if len(scores) != len(samples):
        raise ValueError("Expected one leverage score per response")
    for sample, score in zip(samples, scores, strict=True):
        if not isinstance(getattr(sample, "metadata", None), dict):
            sample.metadata = {}
        sample.metadata[LEVERAGE_METADATA_KEY] = score
    return rewards
