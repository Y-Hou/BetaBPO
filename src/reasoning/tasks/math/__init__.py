"""Math training on MATH or DAPO. Benchmark evaluation uses the exported model."""

from statistics import mean

PROMPTS = 128
GROUP_SIZE = 8
GLOBAL_BATCH = 256
ENCODER_BATCH_TOKENS = 32768


def default_max_response_len(model):
    return 8192 if model == "Qwen3-8B" else 3072


def training_args(args):
    interval = 25 if args.method == "grpo" and args.model == "Qwen3-8B" else 75
    duration = ["--num-rollout", args.num_rollout] if args.num_rollout else ["--num-epoch", args.num_epoch or 1]
    return [*duration, "--save-interval", args.save_interval or interval, "--rollout-max-response-len", args.max_response_len]


def average_benchmarks(results):
    """All reported benchmarks have equal weight, independently of their sizes."""
    keys = next(iter(results.values()))
    return {key: mean(metrics[key] for metrics in results.values()) for key in keys}
