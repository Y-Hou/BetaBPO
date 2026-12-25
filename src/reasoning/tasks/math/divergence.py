"""Token-level KL and β-Bregman divergences for Figures 5 and 13."""

import argparse
import json
from pathlib import Path

import torch

from ...utils.models import resolve_model
from ...utils.runtime import add_workspace_option, workspace
from . import average_benchmarks
from .dataset import BENCHMARKS, SOURCES


def token_divergences(policy_logits, base_logits):
    """Sum over the full vocabulary at each prefix, in the policy-to-base direction."""
    logp = policy_logits.float().log_softmax(-1)
    logq = base_logits.float().log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    a, b = p.sqrt(), q.sqrt()
    # Factoring D_1.5 avoids cancellation for nearby distributions.
    return torch.stack(
        [
            (p * (logp - logq)).sum(-1),
            (2 / 3) * ((a - b).square() * (2 * a + b)).sum(-1),
            0.5 * (p - q).square().sum(-1),
        ],
        dim=-1,
    )


@torch.inference_mode()
def response_divergences(policy, base, prompt, response):
    """Score next-token distributions for just the response, in 64-position chunks."""
    if not prompt or not response:
        raise ValueError("Expected a nonempty prompt and response")
    ids = torch.tensor([prompt + response], device=policy.device)
    start = len(prompt) - 1

    def decode(model):
        decoder = model.model if hasattr(model, "model") else model.base_model
        head = model.lm_head if hasattr(model, "lm_head") else model.get_output_embeddings()
        hidden = decoder(input_ids=ids.to(model.device), use_cache=False).last_hidden_state
        return hidden[0, start:-1], head

    trained, policy_head = decode(policy)
    reference, base_head = decode(base)
    values = []
    for h, h0 in zip(trained.split(64), reference.split(64), strict=True):
        # With sharded models the two vocabulary projections can be on different GPUs.
        logits = policy_head(h)
        values.append(token_divergences(logits, base_head(h0).to(logits.device)))
    metrics = torch.cat(values).double().mean(0)
    if not metrics.isfinite().all():
        raise ValueError("Nonfinite token divergence")
    return metrics.cpu()


def benchmark_scores(directory, policy, base, tokenizer):
    """Use the first five saved draws per prompt, then weight each prompt equally."""
    results = []
    paths = sorted(directory.glob("question_*.json"))
    if len(paths) != SOURCES[directory.name][-1]:
        raise ValueError(f"Incomplete benchmark in {directory}")
    for path in paths:
        record = json.loads(path.read_text())
        if len(record["samples"]) < 5:
            raise ValueError(f"Need at least five responses in {path}")
        prompt = tokenizer.encode(record["prompt"], add_special_tokens=False)
        draws = []
        for sample in record["samples"][:5]:
            response = tokenizer.encode(sample["response"], add_special_tokens=False)
            draws.append(response_divergences(policy, base, prompt, response))
        results.append(torch.stack(draws).mean(0))
    scores = torch.stack(results).mean(0).tolist()
    accuracy = json.loads((directory / "metrics.json").read_text())["pass@1"]
    return dict(zip(("kl", "beta_1.5", "beta_2"), scores, strict=True), accuracy=accuracy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="Math evaluation output directory")
    parser.add_argument("--base-model", required=True,
                        help="Frozen Hugging Face model: a directory, or a name under WORKSPACE/models/hf")
    add_workspace_option(parser)
    parser.add_argument("--device-map", choices=["auto", "balanced", "balanced_low_0", "sequential"],
                        help="Distribute both models across visible devices with Accelerate")
    parser.add_argument("--attn-implementation", default="sdpa", help="Transformers attention backend (default sdpa)")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Allow custom tokenizer and model code from both trusted checkpoints")
    args = parser.parse_args()
    base = Path(args.base_model)
    args.base_model = base.resolve() if base.is_dir() else resolve_model(args.base_model, None, workspace(args))[1]
    settings = json.loads((args.evaluation / "settings.json").read_text())
    if not set(settings["datasets"]).issubset(BENCHMARKS):
        parser.error("Use held-out math evaluation data")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = {"trust_remote_code": True} if args.trust_remote_code else {}
    tokenizer = AutoTokenizer.from_pretrained(settings["model"], **options)
    if tokenizer.get_vocab() != AutoTokenizer.from_pretrained(args.base_model, **options).get_vocab():
        parser.error("The policy and base model must use the same vocabulary")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if args.device_map:
        options["device_map"] = args.device_map

    def load(path):
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, attn_implementation=args.attn_implementation, **options
        )
        if not args.device_map:
            model = model.to(device)
        return model.eval()

    policy, base = load(settings["model"]), load(args.base_model)
    results = {}
    for name in settings["datasets"]:
        results[name] = benchmark_scores(args.evaluation / name, policy, base, tokenizer)
        print(name, results[name], flush=True)
    results["average"] = average_benchmarks(results)
    (args.evaluation / "divergence.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
