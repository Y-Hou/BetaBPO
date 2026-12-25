"""GRPO options for slime, which standardizes the rewards of each prompt group itself."""

ROLLOUT_LOG = "src.reasoning.utils.tracking.log_rollout_data"


def training_args(args):
    return ("--custom-rm-path", "src.reasoning.tasks.reward_fn")
