"""βBPO reward hook: frozen encoder, projection, leverage and task verifiers."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.reasoning import tasks
from src.reasoning.methods.beta_bpo import reward_fn as beta_bpo
from src.reasoning.tasks.hypospace.dataset import row
from src.reasoning.tasks.hypospace.evaluation import eval_reward_fn
from src.reasoning.utils import features


def group():
    return [SimpleNamespace(group_index=11, metadata={}, response=s, label="1") for s in ("1", "0", "1")]


def test_original_masked_pooling():
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        hidden = torch.arange(11 * 2560, device=device).reshape(11, -1).bfloat16()
        mask = torch.ones(11, dtype=torch.long, device=device)
        for count in (11, 7, 0):
            mask[count:] = 0
            actual = features.pool_response(hidden, mask)
            expected = hidden[:count].float().sum(0) / mask.float().sum().clamp_min(1)
            assert actual.dtype == torch.float32
            assert torch.equal(actual.cpu(), expected.cpu())
        assert torch.equal(features.pool_response(hidden[:0], mask[:0]), torch.zeros(2560))


def test_response_features(monkeypatch):
    pooled = np.random.default_rng(14).normal(size=(3, 64))
    samples = group()
    calls = []

    class Encoder:
        async def encode_samples(self, batch):
            assert batch is samples
            calls.append(batch)
            return pooled.tolist()

    monkeypatch.setattr(features, "encoder", Encoder)
    monkeypatch.setenv("BETA_BPO_PROJECTION_SEED", "17")
    monkeypatch.setenv("BETA_BPO_RIDGE", "0.1")
    assert asyncio.run(beta_bpo.reward_fn(None, samples)) == [1.0, 0.0, 1.0]
    projected = features.SparseProjection(seed=17).project(pooled)
    expected = beta_bpo.compute_uncentered_leverage_scores(projected, 0.1)
    assert [s.metadata["beta_bpo_leverage"] for s in samples] == expected
    assert len(calls) == 1


def test_hypospace_evaluation_requires_hypospace_labels():
    samples = group()
    for batch in (samples[0], samples):
        with pytest.raises(ValueError, match="non-HypoSpace label"):
            asyncio.run(eval_reward_fn(None, batch))


def test_hypospace_evaluation_and_training_use_same_verifier():
    label = row("3d", "a", "", ["3d:1000@2x2"], {})["label"]
    sample = SimpleNamespace(response="Structure:\nLayer 1:\n1 0\n0 0", label=label)
    assert asyncio.run(eval_reward_fn(None, sample)) == asyncio.run(tasks.reward_fn(None, sample)) == 1.0
    sample.response = "invalid"
    assert asyncio.run(eval_reward_fn(None, [sample])) == [0.0]
    assert asyncio.run(tasks.reward_fn(None, [sample])) == [0.0]


def test_group_validation(monkeypatch):
    samples = group()
    samples[-1].group_index = 99
    with pytest.raises(ValueError, match="single prompt"):
        asyncio.run(features.response_features(samples, projection_seed=42))
    assert asyncio.run(beta_bpo.reward_fn(None, [])) == []
    with pytest.raises(TypeError, match="group-rm"):
        asyncio.run(beta_bpo.reward_fn(None, tuple()))


@pytest.mark.parametrize("rewards", [[1.0, 0.0], [1.0, 0.0, float("inf")]])
def test_invalid_verifier_batch_leaves_metadata_untouched(monkeypatch, rewards):
    async def bad(*args):
        return rewards

    monkeypatch.setattr(tasks, "reward_fn", bad)
    samples = group()
    with pytest.raises(ValueError, match="reward batch"):
        asyncio.run(beta_bpo.reward_fn(None, samples))
    assert not any(s.metadata for s in samples)
