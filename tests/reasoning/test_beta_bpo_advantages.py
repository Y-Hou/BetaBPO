"""Post-processing tests for βBPO."""

from __future__ import annotations

import math
from argparse import Namespace
from dataclasses import dataclass, field

import pytest

from src.reasoning.methods.beta_bpo.formula import (
    BETA_ENV_VAR,
    LEVERAGE_METADATA_KEY,
    compute_group,
)
from src.reasoning.methods.beta_bpo.reward_post_process import (
    PG_REDUCER_PATH,
    reward_post_process,
)


@dataclass
class Sample:
    reward: float
    group_index: int = 0
    metadata: dict = field(default_factory=dict)

    def get_reward_value(self, _args):
        return self.reward


def sample(reward, leverage, group_index=0):
    return Sample(
        reward=reward,
        group_index=group_index,
        metadata={LEVERAGE_METADATA_KEY: leverage},
    )


def runtime_args(**overrides):
    values = {
        "normalize_advantages": False,
        "rewards_normalization": False,
        "advantage_estimator": "grpo",
        "loss_type": "policy_loss",
        "custom_loss_function_path": None,
        "kl_coef": 0.0,
        "use_kl_loss": False,
        "kl_loss_coef": 0.0,
        "entropy_coef": 0.0,
        "use_opd": False,
        "use_tis": False,
        "get_mismatch_metrics": False,
        "use_opsm": False,
        "eps_clip_c": None,
        "calculate_per_token_loss": False,
        "custom_pg_loss_reducer_function_path": PG_REDUCER_PATH,
        "eps_clip": 0.2,
        "eps_clip_high": 0.2,
        "n_samples_per_prompt": 2,
    }
    values.update(overrides)
    return Namespace(**values)


def test_returns_corrected_coefficients_and_restores_interleaved_order(monkeypatch):
    monkeypatch.setenv(BETA_ENV_VAR, "2")
    monkeypatch.setenv("MAXRL_PROMPT_REWEIGHTING", "false")
    samples = [
        sample(1.0, 1.0, 10),
        sample(0.0, 2.0, 20),
        sample(0.0, 3.0, 10),
        sample(1.0, 1.0, 20),
    ]

    raw, corrected = reward_post_process(runtime_args(), samples)

    group_10 = compute_group([1.0, 0.0], [1.0, 3.0], 2.0)
    group_20 = compute_group([0.0, 1.0], [2.0, 1.0], 2.0)
    assert raw == [1.0, 0.0, 0.0, 1.0]
    assert corrected == pytest.approx(
        [
            group_10.corrected_coefficients[0],
            group_20.corrected_coefficients[0],
            group_10.corrected_coefficients[1],
            group_20.corrected_coefficients[1],
        ]
    )
    assert corrected != pytest.approx(
        [
            group_10.uncorrected_coefficients[0],
            group_20.uncorrected_coefficients[0],
            group_10.uncorrected_coefficients[1],
            group_20.uncorrected_coefficients[1],
        ]
    )


def test_exact_hand_fixture(monkeypatch):
    monkeypatch.setenv(BETA_ENV_VAR, "2")
    samples = [sample(1.0, 1.0), sample(0.0, 3.0)]

    _, corrected = reward_post_process(runtime_args(), samples)

    assert corrected == pytest.approx((0.28125, -0.28125))


def test_missing_leverage(monkeypatch):
    monkeypatch.setenv(BETA_ENV_VAR, "1")
    samples = [sample(1.0, 1.0), sample(0.0, 1.0)]
    del samples[1].metadata[LEVERAGE_METADATA_KEY]

    with pytest.raises(ValueError, match="missing.*beta_bpo_leverage"):
        reward_post_process(runtime_args(), samples)


def test_requires_complete_groups_and_finite_rewards(monkeypatch):
    monkeypatch.setenv(BETA_ENV_VAR, "1")
    with pytest.raises(ValueError, match="expected exactly 2"):
        reward_post_process(runtime_args(), [sample(1.0, 1.0)])
    with pytest.raises(ValueError, match="finite"):
        reward_post_process(runtime_args(), [sample(math.inf, 1.0), sample(0.0, 1.0)])


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"normalize_advantages": True}, "normalize-advantages"),
        ({"rewards_normalization": True}, "disable-rewards-normalization"),
        ({"advantage_estimator": "gspo"}, "advantage-estimator"),
        ({"loss_type": "custom_loss"}, "loss-type policy_loss"),
        ({"custom_loss_function_path": "some.loss"}, "custom full-loss"),
        ({"kl_coef": 0.1}, "kl-coef"),
        ({"use_kl_loss": True}, "KL loss"),
        ({"kl_loss_coef": 0.1}, "KL loss"),
        ({"entropy_coef": 0.1}, "entropy-coef"),
        ({"use_opd": True}, "use-opd"),
        ({"use_tis": True}, "use-tis"),
        ({"get_mismatch_metrics": True}, "mismatch"),
        ({"use_opsm": True}, "use-opsm"),
        ({"eps_clip_c": 3.0}, "dual clipping"),
        ({"calculate_per_token_loss": True}, "calculate-per-token-loss"),
        ({"custom_pg_loss_reducer_function_path": None}, "raw-token"),
        ({"eps_clip": 0.0, "eps_clip_high": 0.0}, "0 < --eps-clip < 1"),
        ({"eps_clip": 0.2, "eps_clip_high": 0.3}, "symmetric clipping"),
    ],
)
def test_rejects_formula_changing_runtime_options(monkeypatch, override, message):
    monkeypatch.setenv(BETA_ENV_VAR, "1")
    with pytest.raises(RuntimeError, match=message):
        reward_post_process(runtime_args(**override), [sample(1.0, 1.0), sample(0.0, 1.0)])


def test_applies_maxrl_prompt_reweighting_after_coefficients(monkeypatch):
    monkeypatch.setenv(BETA_ENV_VAR, "1")
    monkeypatch.setenv("MAXRL_PROMPT_REWEIGHTING", "true")
    samples = [sample(1.0, 1.0), sample(0.0, 1.0)]
    expected = compute_group([1.0, 0.0], [1.0, 1.0], 1.0)

    _, corrected = reward_post_process(runtime_args(), samples)

    assert corrected == pytest.approx([2.0 * value for value in expected.corrected_coefficients])
