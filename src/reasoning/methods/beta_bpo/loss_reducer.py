"""Sum the βBPO surrogate over the valid response tokens."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


def _get_runtime_args() -> Any:
    from megatron.training.global_vars import get_args

    return get_args()


def _build_sum_of_token_reducer(
    total_lengths: list[int],
    response_lengths: list[int],
    loss_masks: Sequence[Any],
    qkv_format: str,
) -> Callable[[Any], Any]:
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    return get_sum_of_sample_mean(
        total_lengths,
        response_lengths,
        list(loss_masks),
        calculate_per_token_loss=True,
        qkv_format=qkv_format,
    )


def get_pg_loss_reducer(
    total_lengths: list[int],
    response_lengths: list[int],
    loss_masks: Sequence[Any],
    calculate_per_token_loss: bool = False,
) -> Callable[[Any], Any]:
    """Return a CP-aware token sum while Slime retains outer sample scaling."""
    if calculate_per_token_loss:
        raise ValueError(
            "beta_bpo cannot use --calculate-per-token-loss: its "
            "custom reducer supplies the inner token sum while Slime supplies 1/G."
        )
    counts = (len(total_lengths), len(response_lengths), len(loss_masks))
    if len(set(counts)) != 1:
        raise ValueError(
            "beta_bpo requires matching total_lengths, response_lengths, "
            f"and loss_masks counts; got {counts}."
        )
    runtime_args = _get_runtime_args()
    qkv_format = getattr(runtime_args, "qkv_format", "thd")
    return _build_sum_of_token_reducer(total_lengths, response_lengths, loss_masks, qkv_format)
