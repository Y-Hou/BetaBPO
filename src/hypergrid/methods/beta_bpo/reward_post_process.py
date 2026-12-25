"""betaBPO (Algorithm 2): ridge leverage scores and corrected beta coefficients.

lambda (`ridge`) is the ridge term in H.T H + lambda I, not a KL regularization weight.
"""
import math

import torch

NEEDS_FEATURES = True
# betaBPO's policy loss sums the clipped surrogate over a trajectory's tokens.
# Every other method averages it; see rl.policy_loss.
SUMS_OVER_TOKENS = True


def validate(beta, ridge):
    if not 0 <= beta <= 2 or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('Beta must be in [0,2], and ridge lambda must be positive and finite')


def coefficients(rewards, outcomes, features, beta, ridge):
    features = features.detach().double()
    covariance = features.T @ features + ridge * torch.eye(features.shape[1], dtype=torch.float64)
    cholesky = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(cholesky, features.T, upper=False)
    leverage = whitened.square().sum(0)
    if not (torch.isfinite(leverage).all() and leverage.gt(0).all()):
        raise ValueError("Invalid ridge leverage")
    normalized = leverage / leverage.mean()
    baseline_weights = normalized.pow(beta - 1)
    baseline = (baseline_weights * rewards).sum() / baseline_weights.sum()
    uncorrected = normalized.pow(beta) * (rewards - baseline)
    correction = uncorrected.sum() / normalized.sum()
    return uncorrected - correction * normalized
