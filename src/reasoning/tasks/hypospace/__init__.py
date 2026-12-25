"""HypoSpace training and evaluation settings."""


PROMPTS = 8
GROUP_SIZE = 16
GLOBAL_BATCH = 128
MAX_RESPONSE_LEN = 2048
ROLLOUTS = 34
EVAL_INTERVAL = 17
EVAL_SAMPLES = 64
ENCODER_BATCH_TOKENS = 2048
TEST_SIZES = {"causal": 50, "3d": 50, "boolean": 39}


def checked_reward(response, label):
    """The HypoSpace evaluation hook requires a HypoSpace label."""
    from . import verifier

    if not verifier.is_label(label):
        raise ValueError("HypoSpace reward entry point received a non-HypoSpace label.")
    return verifier.reward(response, label)


def training_args(args):
    data = args.data_dir
    return [
        # Slime gives the rollout count priority over the epoch count.
        "--num-epoch", 1, "--num-rollout", args.num_rollout, "--start-rollout-id", 0,
        "--save-interval", args.save_interval or 100000, "--rollout-max-response-len", args.max_response_len,
        "--apply-chat-template-kwargs", '{"enable_thinking":false}',
        "--no-save-optim", "--use-precision-aware-optimizer", "--optimizer-cpu-offload",
        "--overlap-cpu-optimizer-d2h-h2d",
        "--eval-function-path", "src.reasoning.tasks.hypospace.eval_rollout.generate_rollout",
        "--custom-eval-rollout-log-function-path", "src.reasoning.tasks.hypospace.evaluation.log_eval_rollout_data",
        "--eval-prompt-data", "causal", data / "test_causal.jsonl",
        "3d", data / "test_3d.jsonl", "boolean", data / "test_boolean.jsonl",
        "--n-samples-per-eval-prompt", args.n_samples_per_eval_prompt, "--eval-interval", args.eval_interval,
        "--eval-max-response-len", args.max_response_len, "--eval-temperature", "1.0",
    ]
