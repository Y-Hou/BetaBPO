"""Metrics shared by the reasoning tasks. Slime owns the W&B run."""

import logging


def log_metrics(args, rollout_id, prefix, metrics):
    from slime.utils import logging_utils
    from slime.utils.metric_utils import compute_rollout_step

    step_key = f"{prefix}/step"
    record = {step_key: compute_rollout_step(args, rollout_id), **metrics}
    logging_utils.log(args, record, step_key=step_key)
    logging.getLogger(__name__).info("%s %s: %s", prefix, rollout_id, record)
    return record[step_key]


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time, *, metrics=None):
    if samples:
        correct = sum(sample.get_reward_value(args) >= 0.5 for sample in samples)
        log_metrics(args, rollout_id, "rollout", {"rollout/accuracy": correct / len(samples), **(metrics or {})})
    return False  # Keep Slime's default rollout and performance metrics.
