"""Numerical tests for fixed features and uncentered full-group leverage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.reasoning.methods.beta_bpo.reward_fn import (
    compute_uncentered_leverage_scores,
)
from src.reasoning.utils.features import SparseProjection


def direct_scores(features, lamb):
    hidden = np.asarray(features, dtype=np.float64)
    covariance = lamb * np.eye(hidden.shape[1]) + hidden.T @ hidden
    inverse = np.linalg.inv(covariance)
    return [float(row @ inverse @ row) for row in hidden]


def test_hand_computed_shared_covariance():
    features = [[1.0, 0.0], [0.0, 2.0]]
    # Sigma = diag(2, 5), so ell = [1/2, 4/5].
    assert compute_uncentered_leverage_scores(features, 1.0) == pytest.approx([0.5, 0.8])


def test_agrees_with_direct_inverse_on_random_small_groups():
    generator = np.random.default_rng(17)
    for group_size, dimension in [(2, 3), (5, 4), (8, 2)]:
        features = generator.normal(size=(group_size, dimension)).tolist()
        assert compute_uncentered_leverage_scores(features, 0.3) == pytest.approx(
            direct_scores(features, 0.3), rel=1e-11, abs=1e-12
        )


def test_does_not_center_group_features():
    features = [[1.0, 0.0], [1.0, 0.0]]
    scores = compute_uncentered_leverage_scores(features, 1.0)
    # Exact uncentered Sigma = diag(3, 1); centered features would both be zero.
    assert scores == pytest.approx([1.0 / 3.0, 1.0 / 3.0])
    assert scores != [0.0, 0.0]


def test_each_score_uses_covariance_containing_every_trajectory():
    together = compute_uncentered_leverage_scores([[1.0], [3.0]], 1.0)
    first_alone = compute_uncentered_leverage_scores([[1.0]], 1.0)[0]
    second_alone = compute_uncentered_leverage_scores([[3.0]], 1.0)[0]
    assert together == pytest.approx([1.0 / 11.0, 9.0 / 11.0])
    assert together[0] != pytest.approx(first_alone)
    assert together[1] != pytest.approx(second_alone)


@pytest.mark.parametrize("bad_lambda", [0.0, -1.0, math.nan, math.inf])
def test_requires_positive_finite_lambda(bad_lambda):
    with pytest.raises(ValueError, match="lambda"):
        compute_uncentered_leverage_scores([[1.0]], bad_lambda)


def test_rejects_dimension_mismatch_and_nonfinite_features():
    with pytest.raises(ValueError, match="dimension"):
        compute_uncentered_leverage_scores([[1.0], [1.0, 2.0]], 1.0)
    with pytest.raises(ValueError, match="nonfinite"):
        compute_uncentered_leverage_scores([[math.nan]], 1.0)


def test_zero_feature_rejects_zero_leverage_without_floor():
    with pytest.raises(ValueError, match="strictly positive"):
        compute_uncentered_leverage_scores([[0.0, 0.0]], 1.0)


def test_returns_detached_python_floats():
    result = compute_uncentered_leverage_scores([[1.0], [2.0]], 0.5)
    assert all(type(value) is float for value in result)


def test_fixed_projection_is_reproducible_and_seeded():
    hidden = [[float(i) for i in range(16)], [float(i + 1) for i in range(16)]]
    first = SparseProjection(8, seed=123).project(hidden)
    second = SparseProjection(8, seed=123).project(hidden)
    different = SparseProjection(8, seed=124).project(hidden)
    np.testing.assert_array_equal(first, second)
    assert not np.allclose(np.asarray(first), np.asarray(different))


def test_projection_is_fixed_across_groups_and_rejects_hidden_dim_change():
    projector = SparseProjection(4, seed=7)
    first = projector.project([[1.0, 2.0, 3.0]])
    again = projector.project([[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(first, again)
    with pytest.raises(ValueError, match="dimension changed"):
        projector.project([[1.0, 2.0]])
