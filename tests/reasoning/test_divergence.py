"""Closed-form checks for the token divergence figures."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from src.reasoning.tasks.math import divergence
from src.reasoning.tasks.math.divergence import response_divergences, token_divergences


def test_divergences_match_full_vocabulary_definitions():
    p = torch.tensor([[0.7, 0.2, 0.1], [0.6, 0.2, 0.2]], dtype=torch.float64)
    q = torch.tensor([[0.2, 0.3, 0.5], [0.4, 0.1, 0.5]], dtype=torch.float64)
    result = token_divergences(p.log(), q.log())
    expected = [(p * (p / q).log()).sum(-1)]
    for beta in (1.5, 2):
        difference = p**beta - q**beta - beta * q ** (beta - 1) * (p - q)
        expected.append(difference.sum(-1) / (beta * (beta - 1)))
    torch.testing.assert_close(result.double(), torch.stack(expected, dim=-1), atol=1e-7, rtol=1e-6)
    assert not token_divergences(p.log(), p.log()).any()


def test_divergence_alignment_across_chunk_boundary():
    def model(input_ids, use_cache):
        return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(input_ids, 3).float())

    policy = SimpleNamespace(device="cpu", model=model, lm_head=lambda h: h)
    base = SimpleNamespace(device="cpu", model=model, lm_head=lambda h: h * torch.tensor([2, 3, 4]))
    values = response_divergences(policy, base, [0, 1], [2] * 65)
    reference = token_divergences(torch.eye(3), torch.diag(torch.tensor([2, 3, 4])))
    torch.testing.assert_close(values.float(), (reference[1] + 64 * reference[2]) / 65)
    with pytest.raises(ValueError):
        response_divergences(policy, base, [1], [])
    alternate = SimpleNamespace(device="cpu", base_model=model, get_output_embeddings=lambda: base.lm_head)
    assert torch.equal(response_divergences(policy, alternate, [0, 1], [2] * 65), values)


@pytest.mark.parametrize("shard", [False, True])
def test_divergence_loading_options(tmp_path, monkeypatch, shard):
    (tmp_path / "settings.json").write_text(json.dumps({"model": "policy", "datasets": ["aime25"]}))
    args = ["divergence", str(tmp_path), "--base-model", "base"]
    if shard:
        args.extend(["--device-map", "auto", "--attn-implementation", "eager", "--trust-remote-code"])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []

    def tokenizer(path, **options):
        calls.append(("tokenizer", str(path), options))
        return SimpleNamespace(get_vocab=lambda: {"x": 0})

    def load(path, **options):
        calls.append(("model", str(path), options))
        # Dispatched weights must stay on the devices chosen by Accelerate.
        return SimpleNamespace(eval=lambda: None) if shard else torch.nn.Identity()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load),
    ))
    monkeypatch.setattr(divergence, "benchmark_scores", lambda *args: {"kl": 0.0})
    divergence.main()
    trust = {"trust_remote_code": True} if shard else {}
    base = str(tmp_path / "models/hf/base")  # A name, not a directory, selects WORKSPACE/models/hf/NAME.
    model = {"dtype": torch.float32, "attn_implementation": "sdpa"}
    if shard:
        model.update(trust, device_map="auto", attn_implementation="eager")
    assert calls == [
        ("tokenizer", "policy", trust), ("tokenizer", base, trust),
        ("model", "policy", model), ("model", base, model),
    ]
