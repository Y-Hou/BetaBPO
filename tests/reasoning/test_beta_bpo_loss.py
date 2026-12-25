"""Tests of the token sum and the βBPO objective."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.reasoning.methods.beta_bpo import loss_reducer
from src.reasoning.methods.beta_bpo.formula import (
    compute_group,
)


def python_sum_builder(captured=None):
    def build(total_lengths, response_lengths, loss_masks, qkv_format):
        if captured is not None:
            captured.update(
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                loss_masks=loss_masks,
                qkv_format=qkv_format,
            )

        def reduce(values):
            offset = 0
            total = 0.0
            for length, mask in zip(response_lengths, loss_masks, strict=True):
                chunk = values[offset : offset + length]
                total += sum(value * keep for value, keep in zip(chunk, mask, strict=True))
                offset += length
            assert offset == len(values)
            return total

        return reduce

    return build


def make_reducer(response_lengths=(2, 4), masks=None, captured=None):
    masks = [[1] * length for length in response_lengths] if masks is None else masks
    with (
        patch.object(
            loss_reducer,
            "_get_runtime_args",
            return_value=SimpleNamespace(qkv_format="thd"),
        ),
        patch.object(
            loss_reducer,
            "_build_sum_of_token_reducer",
            side_effect=python_sum_builder(captured),
        ),
    ):
        return loss_reducer.get_pg_loss_reducer(
            [length + 3 for length in response_lengths],
            list(response_lengths),
            masks,
            calculate_per_token_loss=False,
        )


def test_raw_token_sum_has_no_response_or_total_token_denominator():
    reducer = make_reducer(response_lengths=(2, 4))
    assert reducer([1.0] * 6) == pytest.approx(6.0)
    assert reducer([1.0] * 6) != pytest.approx(2.0)
    assert reducer([1.0] * 6) != pytest.approx(1.0)


def test_applies_loss_masks_without_length_normalization():
    reducer = make_reducer(response_lengths=(2, 3), masks=[[1, 0], [0, 1, 1]])
    assert reducer([1.0, 20.0, 30.0, 4.0, 5.0]) == pytest.approx(10.0)


def test_rejects_external_per_token_mode_and_mismatched_lists():
    with pytest.raises(ValueError, match="calculate-per-token-loss"):
        loss_reducer.get_pg_loss_reducer([3], [2], [[1, 1]], True)
    with pytest.raises(ValueError, match="matching"):
        loss_reducer.get_pg_loss_reducer([3, 4], [2], [[1, 1]], False)


def test_forwards_parallel_data_and_qkv_format():
    captured = {}
    total_lengths = [5, 8]
    response_lengths = [2, 4]
    masks = [[1, 1], [1, 0, 1, 1]]
    with (
        patch.object(
            loss_reducer,
            "_get_runtime_args",
            return_value=SimpleNamespace(qkv_format="bshd"),
        ),
        patch.object(
            loss_reducer,
            "_build_sum_of_token_reducer",
            side_effect=python_sum_builder(captured),
        ),
    ):
        loss_reducer.get_pg_loss_reducer(total_lengths, response_lengths, masks, False)
    assert captured == {
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "loss_masks": masks,
        "qkv_format": "bshd",
    }


def clipped_surrogate(ratio, coefficient, epsilon=0.2):
    clipped = min(max(ratio, 1.0 - epsilon), 1.0 + epsilon)
    return min(ratio * coefficient, clipped * coefficient)


def test_synthetic_framework_loss_is_negative_exact_corrected_objective():
    result = compute_group([1.0, 0.0], [1.0, 3.0], beta=2.0)
    assert result.corrected_coefficients == pytest.approx((0.28125, -0.28125))
    ratios = [[1.1, 1.5], [0.5, 0.9, 1.3]]
    token_surrogates = [
        [clipped_surrogate(ratio, result.corrected_coefficients[index]) for ratio in group]
        for index, group in enumerate(ratios)
    ]
    assert token_surrogates[0] == pytest.approx((0.309375, 0.3375))
    assert token_surrogates[1] == pytest.approx((-0.225, -0.253125, -0.365625))
    manual_objective = sum(sum(group) for group in token_surrogates) / 2.0
    assert manual_objective == pytest.approx(-0.0984375)

    reducer = make_reducer(response_lengths=(2, 3))
    framework_loss = reducer([-value for group in token_surrogates for value in group]) / 2.0
    assert framework_loss == pytest.approx(0.0984375)
    assert framework_loss == pytest.approx(-manual_objective)

    uncorrected_surrogates = [
        [clipped_surrogate(ratio, result.uncorrected_coefficients[index]) for ratio in group]
        for index, group in enumerate(ratios)
    ]
    uncorrected_loss = -sum(sum(group) for group in uncorrected_surrogates) / 2.0
    assert uncorrected_loss != pytest.approx(framework_loss)

    first_contribution = sum(token_surrogates[0])
    assert sum(token_surrogates[0] * 2) == pytest.approx(2.0 * first_contribution)


def test_padding_masks_do_not_change_corrected_objective():
    reducer = make_reducer(response_lengths=(3, 4), masks=[[1, 1, 0], [1, 1, 1, 0]])
    padded_loss = reducer([1.0, 2.0, 999.0, 3.0, 4.0, 5.0, -999.0])
    assert padded_loss == pytest.approx(15.0)
