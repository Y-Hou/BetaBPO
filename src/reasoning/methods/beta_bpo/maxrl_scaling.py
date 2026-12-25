"""Scale a βBPO group by N/K for Table 1, using raw binary success counts."""

from __future__ import annotations

import math
import os

MAXRL_PROMPT_REWEIGHTING_ENV_VAR = "MAXRL_PROMPT_REWEIGHTING"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def maxrl_prompt_reweighting_enabled() -> bool:
    """Return whether the optional MaxRL prompt factor is enabled."""
    raw_value = os.environ.get(MAXRL_PROMPT_REWEIGHTING_ENV_VAR, "false")
    value = raw_value.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{MAXRL_PROMPT_REWEIGHTING_ENV_VAR} must be a boolean value, got {raw_value!r}.")


def maxrl_prompt_factor(raw_rewards: list[float]) -> float:
    """Return ``N / K``, or 0 without a success. K counts correct responses, without leverage weights."""
    if not raw_rewards:
        return 0.0

    rewards = [float(reward) for reward in raw_rewards]
    for reward in rewards:
        if not math.isfinite(reward) or reward not in (0.0, 1.0):
            raise ValueError(
                f"MaxRL prompt reweighting requires raw binary correctness rewards in {{0, 1}}, got {reward}."
            )

    num_successes = sum(rewards)
    if num_successes == 0.0:
        return 0.0
    return len(rewards) / num_successes


def apply_maxrl_prompt_reweighting(
    processed_advantages: list[float],
    raw_rewards: list[float],
    *,
    enabled: bool,
) -> tuple[list[float], float]:
    """Scale the βBPO coefficients of a prompt by ``N / K`` when enabled."""
    if not enabled:
        return processed_advantages, 1.0
    if len(processed_advantages) != len(raw_rewards):
        raise ValueError(
            "Processed advantages and raw rewards must have equal length, got "
            f"{len(processed_advantages)} and {len(raw_rewards)}."
        )

    factor = maxrl_prompt_factor(raw_rewards)
    if factor == 0.0:
        return [0.0] * len(processed_advantages), factor
    return [factor * float(value) for value in processed_advantages], factor
