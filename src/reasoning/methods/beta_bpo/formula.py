"""βBPO coefficients of Algorithm 3."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping, Sequence

BETA_ENV_VAR = "BETA_BPO_BETA"
LEVERAGE_METADATA_KEY = "beta_bpo_leverage"


@dataclass(frozen=True)
class BetaBPOGroup:
    """Every intermediate value of Algorithm 3 for one prompt group."""

    beta: float
    leverage_scores: tuple[float, ...]
    zeta: tuple[float, ...]
    bar_zeta: tuple[float, ...]
    baseline_factors: tuple[float, ...]
    baseline_denominator: float
    baseline: float
    advantages: tuple[float, ...]
    surrogate_factors: tuple[float, ...]
    uncorrected_coefficients: tuple[float, ...]
    correction_denominator: float
    correction_numerator: float
    mu_beta: float
    correction_offsets: tuple[float, ...]
    corrected_coefficients: tuple[float, ...]


def _finite_real(value: object, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    return parsed


def get_beta(environ: Mapping[str, str] | None = None) -> float:
    """Read the required, unrestricted finite beta input."""
    source = os.environ if environ is None else environ
    raw_beta = source.get(BETA_ENV_VAR)
    if raw_beta is None or not str(raw_beta).strip():
        raise ValueError(f"{BETA_ENV_VAR} is required and must be a finite real number.")
    return _finite_real(raw_beta, BETA_ENV_VAR)


def _positive_power(base: float, exponent: float, name: str) -> float:
    try:
        value = math.pow(base, exponent)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            f"{name} is outside finite numeric range for base={base} and exponent={exponent}."
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"{name} must be finite and strictly positive; got {value} "
            f"for base={base} and exponent={exponent}."
        )
    return value


def _finite_sum(values: Sequence[float], name: str) -> float:
    try:
        value = math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside finite numeric range.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}.")
    return value


def compute_group(
    rewards: Sequence[float],
    leverage_scores: Sequence[float],
    beta: float,
) -> BetaBPOGroup:
    """Compute the βBPO coefficients of one prompt group, in the order of Algorithm 3."""
    beta_value = _finite_real(beta, "beta")
    if len(rewards) != len(leverage_scores):
        raise ValueError(
            "Rewards and leverage scores must have equal length; "
            f"got {len(rewards)} and {len(leverage_scores)}."
        )
    if not rewards:
        raise ValueError("A βBPO prompt group must be nonempty.")

    reward_values = tuple(_finite_real(value, "reward") for value in rewards)
    leverage_values = tuple(_finite_real(value, "leverage score") for value in leverage_scores)
    if any(value <= 0.0 for value in leverage_values):
        raise ValueError(f"Every βBPO leverage score must be strictly positive; got {leverage_values}.")

    group_size = len(reward_values)
    zeta_values = tuple(group_size * score for score in leverage_values)
    if any(not math.isfinite(value) or value <= 0.0 for value in zeta_values):
        raise ValueError(f"zeta = G * leverage must be finite and positive; got {zeta_values}.")

    mean_zeta = _finite_sum(zeta_values, "sum(zeta)") / group_size
    if not math.isfinite(mean_zeta) or mean_zeta <= 0.0:
        raise ValueError(f"mean(zeta) must be finite and positive, got {mean_zeta}.")
    bar_zeta_values = tuple(value / mean_zeta for value in zeta_values)
    if any(not math.isfinite(value) or value <= 0.0 for value in bar_zeta_values):
        raise ValueError(
            f"Normalized multiplicities bar_zeta must be finite and positive; got {bar_zeta_values}."
        )

    baseline_exponent = beta_value - 1.0
    if not math.isfinite(baseline_exponent):
        raise ValueError(f"beta - 1 is outside finite numeric range for beta={beta_value}.")
    baseline_factors = tuple(
        _positive_power(value, baseline_exponent, "baseline factor") for value in bar_zeta_values
    )
    baseline_denominator = _finite_sum(baseline_factors, "baseline denominator")
    if baseline_denominator <= 0.0:
        raise ValueError(f"The baseline denominator must be strictly positive, got {baseline_denominator}.")
    baseline_terms = tuple(
        factor * reward for factor, reward in zip(baseline_factors, reward_values, strict=True)
    )
    if any(not math.isfinite(value) for value in baseline_terms):
        raise ValueError("The weighted baseline numerator is outside finite numeric range.")
    baseline = _finite_sum(baseline_terms, "baseline numerator") / baseline_denominator
    if not math.isfinite(baseline):
        raise ValueError(f"The weighted baseline must be finite, got {baseline}.")

    advantages = tuple(reward - baseline for reward in reward_values)
    if any(not math.isfinite(value) for value in advantages):
        raise ValueError(f"Advantages must be finite, got {advantages}.")

    surrogate_factors = tuple(
        _positive_power(value, beta_value, "surrogate factor") for value in bar_zeta_values
    )
    uncorrected_coefficients = tuple(
        factor * advantage for factor, advantage in zip(surrogate_factors, advantages, strict=True)
    )
    if any(not math.isfinite(value) for value in uncorrected_coefficients):
        raise ValueError("Uncorrected βBPO coefficients are outside finite numeric range.")

    correction_numerator = _finite_sum(uncorrected_coefficients, "correction numerator")
    correction_denominator = _finite_sum(bar_zeta_values, "correction denominator")
    if correction_denominator <= 0.0:
        raise ValueError(
            "The correction denominator sum(bar_zeta) must be strictly "
            f"positive, got {correction_denominator}."
        )
    mu_beta = correction_numerator / correction_denominator
    if not math.isfinite(mu_beta):
        raise ValueError(f"The βBPO correction mu must be finite, got {mu_beta}.")

    correction_offsets = tuple(mu_beta * value for value in bar_zeta_values)
    if any(not math.isfinite(value) for value in correction_offsets):
        raise ValueError("βBPO correction offsets are outside finite numeric range.")
    corrected_coefficients = tuple(
        coefficient - offset
        for coefficient, offset in zip(uncorrected_coefficients, correction_offsets, strict=True)
    )
    if any(not math.isfinite(value) for value in corrected_coefficients):
        raise ValueError("Corrected βBPO coefficients are outside finite numeric range.")

    return BetaBPOGroup(
        beta=beta_value,
        leverage_scores=leverage_values,
        zeta=zeta_values,
        bar_zeta=bar_zeta_values,
        baseline_factors=baseline_factors,
        baseline_denominator=baseline_denominator,
        baseline=baseline,
        advantages=advantages,
        surrogate_factors=surrogate_factors,
        uncorrected_coefficients=uncorrected_coefficients,
        correction_denominator=correction_denominator,
        correction_numerator=correction_numerator,
        mu_beta=mu_beta,
        correction_offsets=correction_offsets,
        corrected_coefficients=corrected_coefficients,
    )
