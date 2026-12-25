"""Return βBPO coefficients, optionally with MaxRL prompt scaling."""

from __future__ import annotations

import math
from typing import Any

from ...utils.groups import group_indices
from .formula import (
    LEVERAGE_METADATA_KEY,
    compute_group,
    get_beta,
)
from .maxrl_scaling import (
    apply_maxrl_prompt_reweighting,
    maxrl_prompt_reweighting_enabled,
)

PG_REDUCER_PATH = "src.reasoning.methods.beta_bpo.loss_reducer.get_pg_loss_reducer"


def _zero(value: Any) -> bool:
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _check_args(args: Any) -> None:
    """Reject every runtime option that changes βBPO."""
    if getattr(args, "normalize_advantages", False):
        raise RuntimeError("beta_bpo forbids --normalize-advantages.")
    if getattr(args, "rewards_normalization", False):
        raise RuntimeError("beta_bpo requires --disable-rewards-normalization.")
    if getattr(args, "advantage_estimator", "grpo") != "grpo":
        raise RuntimeError("beta_bpo requires --advantage-estimator grpo.")
    if getattr(args, "loss_type", "policy_loss") != "policy_loss":
        raise RuntimeError("beta_bpo requires --loss-type policy_loss.")
    custom_loss_path = getattr(args, "custom_loss_function_path", None)
    if custom_loss_path not in (None, ""):
        raise RuntimeError("beta_bpo forbids a custom full-loss function.")
    if not _zero(getattr(args, "kl_coef", 0.0)):
        raise RuntimeError("beta_bpo requires --kl-coef 0.0.")
    if getattr(args, "use_kl_loss", False) or not _zero(getattr(args, "kl_loss_coef", 0.0)):
        raise RuntimeError("beta_bpo forbids KL loss.")
    if float(getattr(args, "entropy_coef", 0.0)) not in (0.0, 0.001):
        raise RuntimeError("beta_bpo supports --entropy-coef 0.0 or 0.001.")
    for attribute, flag in (
        ("use_opd", "--use-opd"),
        ("use_tis", "--use-tis"),
        ("get_mismatch_metrics", "--get-mismatch-metrics"),
        ("use_opsm", "--use-opsm"),
    ):
        if getattr(args, attribute, False):
            raise RuntimeError(f"beta_bpo forbids {flag}.")
    if getattr(args, "eps_clip_c", None) is not None:
        raise RuntimeError("beta_bpo forbids dual clipping (--eps-clip-c).")
    if getattr(args, "calculate_per_token_loss", False):
        raise RuntimeError("beta_bpo keeps sample outer scaling; do not set --calculate-per-token-loss.")
    reducer_path = getattr(args, "custom_pg_loss_reducer_function_path", None)
    if reducer_path != PG_REDUCER_PATH:
        raise RuntimeError(f"beta_bpo requires its raw-token policy-gradient reducer; got {reducer_path!r}.")
    try:
        epsilon = float(getattr(args, "eps_clip"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("beta_bpo requires a finite PPO clipping radius.") from exc
    if not math.isfinite(epsilon) or not 0.0 < epsilon < 1.0:
        raise RuntimeError(f"beta_bpo requires 0 < --eps-clip < 1, got {epsilon}.")
    raw_high = getattr(args, "eps_clip_high", epsilon)
    try:
        high = epsilon if raw_high is None else float(raw_high)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("beta_bpo requires a finite symmetric upper clipping radius.") from exc
    if not math.isfinite(high) or high != epsilon:
        raise RuntimeError("beta_bpo requires symmetric clipping: --eps-clip-high must equal --eps-clip.")


def reward_post_process(args: Any, samples: list[Any], **kwargs: Any) -> tuple[list[float], list[float]]:
    """Return raw rewards and detached, optionally prompt-scaled coefficients."""
    _check_args(args)
    beta = get_beta()
    maxrl_reweighting = maxrl_prompt_reweighting_enabled()
    expected_group_size = getattr(args, "n_samples_per_prompt", None)
    if (
        isinstance(expected_group_size, bool)
        or not isinstance(expected_group_size, int)
        or expected_group_size <= 0
    ):
        raise RuntimeError("beta_bpo requires a positive integer n_samples_per_prompt.")

    raw_rewards = [float(sample.get_reward_value(args)) for sample in samples]
    if any(not math.isfinite(reward) for reward in raw_rewards):
        raise ValueError("Raw verifier rewards must all be finite.")
    corrected_rewards = [0.0] * len(samples)

    for group_index, indices in group_indices(samples).items():
        if len(indices) != expected_group_size:
            raise ValueError(
                f"beta_bpo group {group_index!r} has {len(indices)} "
                f"samples; expected exactly {expected_group_size}."
            )
        leverage_scores = []
        for index in indices:
            metadata = getattr(samples[index], "metadata", None)
            if not isinstance(metadata, dict) or LEVERAGE_METADATA_KEY not in metadata:
                raise ValueError(f"Sample {index} is missing {LEVERAGE_METADATA_KEY!r}.")
            leverage_scores.append(float(metadata[LEVERAGE_METADATA_KEY]))

        group_rewards = [raw_rewards[index] for index in indices]
        result = compute_group(group_rewards, leverage_scores, beta)
        final_coefficients, _ = apply_maxrl_prompt_reweighting(
            list(result.corrected_coefficients),
            group_rewards,
            enabled=maxrl_reweighting,
        )
        for local_index, sample_index in enumerate(indices):
            corrected_rewards[sample_index] = final_coefficients[local_index]

    return raw_rewards, corrected_rewards
