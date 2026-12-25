"""Exact tests of the βBPO formula."""

from __future__ import annotations

import math

import pytest

from src.reasoning.methods.beta_bpo.formula import (
    BETA_ENV_VAR,
    compute_group,
    get_beta,
)


def test_exact_algorithm_3_hand_fixture():
    result = compute_group([1.0, 0.0], [1.0, 3.0], beta=2.0)

    assert result.zeta == pytest.approx((2.0, 6.0))
    assert result.bar_zeta == pytest.approx((0.5, 1.5))
    assert result.baseline_factors == pytest.approx((0.5, 1.5))
    assert result.baseline_denominator == pytest.approx(2.0)
    assert result.baseline == pytest.approx(0.25)
    assert result.advantages == pytest.approx((0.75, -0.25))
    assert result.surrogate_factors == pytest.approx((0.25, 2.25))
    assert result.uncorrected_coefficients == pytest.approx((0.1875, -0.5625))
    assert result.correction_numerator == pytest.approx(-0.375)
    assert result.correction_denominator == pytest.approx(2.0)
    assert result.mu_beta == pytest.approx(-0.1875)
    assert result.correction_offsets == pytest.approx((-0.09375, -0.28125))
    assert result.corrected_coefficients == pytest.approx((0.28125, -0.28125))
    assert math.fsum(result.corrected_coefficients) == pytest.approx(0.0)


def test_beta_one_uses_the_leverage_weighted_baseline():
    rewards = [1, 0, 1, 0]
    leverage = [0.4, 0.2, 0.05, 0.15]
    result = compute_group(rewards, leverage, beta=1)
    baseline = sum(r * score for r, score in zip(rewards, leverage, strict=True)) / sum(leverage)
    expected = [
        len(rewards) * score / sum(leverage) * (r - baseline)
        for r, score in zip(rewards, leverage, strict=True)
    ]
    assert result.corrected_coefficients == pytest.approx(expected)


def test_correction_is_not_arithmetic_mean_centering():
    result = compute_group([1.0, 0.0], [1.0, 3.0], 2.0)
    arithmetic_mean = math.fsum(result.uncorrected_coefficients) / 2.0
    incorrectly_centered = tuple(value - arithmetic_mean for value in result.uncorrected_coefficients)

    assert result.mu_beta == pytest.approx(arithmetic_mean)
    assert result.corrected_coefficients != pytest.approx(incorrectly_centered)
    assert result.corrected_coefficients == pytest.approx(
        tuple(
            value - result.mu_beta * bar_zeta
            for value, bar_zeta in zip(result.uncorrected_coefficients, result.bar_zeta, strict=True)
        )
    )


def test_baseline_and_correction_identities():
    result = compute_group([1.0, -0.25, 0.5, 2.0], [0.5, 4.0, 2.0, 8.0], beta=-0.5)

    baseline_residual = math.fsum(
        factor * advantage
        for factor, advantage in zip(result.baseline_factors, result.advantages, strict=True)
    )
    assert math.fsum(result.bar_zeta) == pytest.approx(4.0)
    assert baseline_residual == pytest.approx(0.0, abs=1e-12)
    assert math.fsum(result.corrected_coefficients) == pytest.approx(0.0, abs=1e-12)


def test_uniform_leverage_reduces_to_unstandardized_mean_centering():
    result = compute_group([1.0, 0.0, 0.0, 0.0], [2.0] * 4, beta=-2.0)
    assert result.bar_zeta == pytest.approx((1.0, 1.0, 1.0, 1.0))
    assert result.baseline == pytest.approx(0.25)
    assert result.mu_beta == pytest.approx(0.0)
    assert result.corrected_coefficients == pytest.approx(result.advantages)


def test_identical_rewards_and_singleton_have_zero_correction():
    identical = compute_group([0.7, 0.7], [1.0, 9.0], 2.0)
    singleton = compute_group([1.0], [4.0], -3.0)

    for result in (identical, singleton):
        assert result.advantages == pytest.approx((0.0,) * len(result.advantages))
        assert result.mu_beta == pytest.approx(0.0)
        assert result.corrected_coefficients == pytest.approx((0.0,) * len(result.corrected_coefficients))


def test_permutation_equivariance():
    rewards = [1.0, -1.0, 0.5]
    leverage = [1.0, 4.0, 2.0]
    permutation = [2, 0, 1]
    original = compute_group(rewards, leverage, 1.5)
    permuted = compute_group(
        [rewards[index] for index in permutation],
        [leverage[index] for index in permutation],
        1.5,
    )

    assert permuted.baseline == pytest.approx(original.baseline)
    assert permuted.mu_beta == pytest.approx(original.mu_beta)
    assert permuted.corrected_coefficients == pytest.approx(
        tuple(original.corrected_coefficients[index] for index in permutation)
    )


def test_leverage_scaling_reward_translation_and_reward_scaling_invariances():
    rewards = [1.0, -0.5, 2.0]
    leverage = [1.0, 3.0, 8.0]
    original = compute_group(rewards, leverage, 0.5)
    leverage_scaled = compute_group(rewards, [7.0 * value for value in leverage], 0.5)
    translated = compute_group([value + 11.0 for value in rewards], leverage, 0.5)
    reward_scaled = compute_group([-3.0 * value for value in rewards], leverage, 0.5)

    assert leverage_scaled.bar_zeta == pytest.approx(original.bar_zeta)
    assert leverage_scaled.corrected_coefficients == pytest.approx(original.corrected_coefficients)
    assert translated.baseline == pytest.approx(original.baseline + 11.0)
    assert translated.corrected_coefficients == pytest.approx(original.corrected_coefficients)
    assert reward_scaled.baseline == pytest.approx(-3.0 * original.baseline)
    assert reward_scaled.mu_beta == pytest.approx(-3.0 * original.mu_beta)
    assert reward_scaled.corrected_coefficients == pytest.approx(
        tuple(-3.0 * value for value in original.corrected_coefficients)
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_rejects_nonfinite_beta(bad):
    with pytest.raises(ValueError, match="finite real"):
        compute_group([1.0], [1.0], bad)


@pytest.mark.parametrize("scores", [[0.0], [-1.0], [math.nan], [math.inf]])
def test_rejects_nonpositive_or_nonfinite_leverage(scores):
    with pytest.raises(ValueError, match="leverage"):
        compute_group([1.0], scores, 1.0)


def test_rejects_nonfinite_rewards_length_mismatch_and_empty_group():
    with pytest.raises(ValueError, match="reward"):
        compute_group([math.inf], [1.0], 1.0)
    with pytest.raises(ValueError, match="equal length"):
        compute_group([1.0], [1.0, 2.0], 1.0)
    with pytest.raises(ValueError, match="nonempty"):
        compute_group([], [], 1.0)


@pytest.mark.parametrize("beta", [-1e6, 1e6])
def test_rejects_power_range_failures_instead_of_stabilizing(beta):
    with pytest.raises(ValueError, match="numeric range|strictly positive"):
        compute_group([1.0, 0.0], [1e-300, 1.0], beta)


def test_beta_env_is_required_and_isolated(monkeypatch):
    monkeypatch.delenv(BETA_ENV_VAR, raising=False)
    with pytest.raises(ValueError, match="BETA_BPO_BETA is required"):
        get_beta()

    monkeypatch.setenv(BETA_ENV_VAR, "-2.75")
    assert get_beta() == pytest.approx(-2.75)
    assert get_beta({BETA_ENV_VAR: "0.125"}) == pytest.approx(0.125)


@pytest.mark.parametrize("raw", ["not-a-number", "nan", "inf", "-inf"])
def test_beta_env_rejects_malformed_or_nonfinite_values(raw):
    with pytest.raises(ValueError, match="finite real"):
        get_beta({BETA_ENV_VAR: raw})
