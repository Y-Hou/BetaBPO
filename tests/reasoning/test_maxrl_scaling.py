import pytest

from src.reasoning.methods.beta_bpo.maxrl_scaling import (
    apply_maxrl_prompt_reweighting,
    maxrl_prompt_factor,
    maxrl_prompt_reweighting_enabled,
)


def test_prompt_reweighting_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("MAXRL_PROMPT_REWEIGHTING", raising=False)
    assert maxrl_prompt_reweighting_enabled() is False


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on"])
def test_prompt_reweighting_accepts_true_values(monkeypatch, value):
    monkeypatch.setenv("MAXRL_PROMPT_REWEIGHTING", value)
    assert maxrl_prompt_reweighting_enabled() is True


def test_prompt_reweighting_rejects_invalid_boolean(monkeypatch):
    monkeypatch.setenv("MAXRL_PROMPT_REWEIGHTING", "sometimes")
    with pytest.raises(ValueError, match="must be a boolean"):
        maxrl_prompt_reweighting_enabled()


def test_prompt_factor_uses_raw_n_over_k():
    assert maxrl_prompt_factor([1.0, 0.0, 0.0, 0.0]) == 4.0
    assert maxrl_prompt_factor([1.0, 0.0, 1.0, 0.0]) == 2.0
    assert maxrl_prompt_factor([1.0, 1.0, 1.0, 1.0]) == 1.0


def test_prompt_factor_is_zero_without_successes():
    assert maxrl_prompt_factor([0.0, 0.0, 0.0, 0.0]) == 0.0


@pytest.mark.parametrize("rewards", [[0.5, 0.0], [1.0, -1.0], [1.0, float("nan")]])
def test_prompt_factor_requires_raw_binary_rewards(rewards):
    with pytest.raises(ValueError, match="raw binary correctness"):
        maxrl_prompt_factor(rewards)


def test_disabled_application_returns_existing_values_unchanged():
    processed = [0.25, -0.75]
    output, factor = apply_maxrl_prompt_reweighting(
        processed,
        [0.25],  # Deliberately not binary: disabled mode must not inspect it.
        enabled=False,
    )
    assert output is processed
    assert factor == 1.0


def test_enabled_application_scales_completed_advantages():
    output, factor = apply_maxrl_prompt_reweighting(
        [0.25, -0.25, 0.5, -0.5],
        [1.0, 0.0, 0.0, 0.0],
        enabled=True,
    )
    assert factor == 4.0
    assert output == [1.0, -1.0, 2.0, -2.0]


def test_enabled_application_drops_prompt_without_successes():
    output, factor = apply_maxrl_prompt_reweighting(
        [10.0, -5.0],
        [0.0, 0.0],
        enabled=True,
    )
    assert factor == 0.0
    assert output == [0.0, 0.0]
