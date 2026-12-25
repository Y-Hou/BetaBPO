"""βBPO rollout statistics before optional MaxRL prompt scaling."""

import math
from statistics import median

from ...utils.groups import group_indices
from ...utils.tracking import log_rollout_data as log_accuracy
from .formula import LEVERAGE_METADATA_KEY, compute_group, get_beta


def rollout_metrics(args, samples):
    beta = get_beta()
    groups = []
    for indices in group_indices(samples).values():
        rewards = [float(samples[i].get_reward_value(args)) for i in indices]
        scores = [float(samples[i].metadata[LEVERAGE_METADATA_KEY]) for i in indices]
        groups.append(compute_group(rewards, scores, beta))

    # Keep these W&B keys stable so dashboards can compare runs.
    prefix = "rollout/beta_bregman_v2"
    metrics = {f"{prefix}/beta": beta}

    def summary(name, values, *, signed=False):
        path = f"{prefix}/{name}"
        metrics[f"{path}/min"] = min(values)
        metrics[f"{path}/max"] = max(values)
        metrics[f"{path}/mean"] = math.fsum(values) / len(values)
        metrics[f"{path}/median"] = median(values)
        if signed:
            metrics[f"{path}/abs_mean"] = math.fsum(map(abs, values)) / len(values)

    def collect(field):
        return [value for group in groups for value in getattr(group, field)]

    summary("leverage", collect("leverage_scores"))
    summary("bar_zeta", collect("bar_zeta"))
    summary("baseline_factor", collect("baseline_factors"))
    metrics[f"{prefix}/baseline"] = math.fsum(g.baseline for g in groups) / len(groups)
    summary("advantage", collect("advantages"), signed=True)
    summary("surrogate_factor", collect("surrogate_factors"))
    summary("uncorrected_coefficient", collect("uncorrected_coefficients"), signed=True)
    summary("mu", [g.mu_beta for g in groups], signed=True)
    summary("correction_offset", collect("correction_offsets"), signed=True)
    summary("corrected_coefficient", collect("corrected_coefficients"), signed=True)
    metrics[f"{prefix}/bar_zeta_sum_minus_group_size_abs_max"] = max(
        abs(math.fsum(g.bar_zeta) - len(g.bar_zeta)) for g in groups
    )
    metrics[f"{prefix}/baseline_identity_residual_abs_max"] = max(
        abs(math.fsum(f * a for f, a in zip(g.baseline_factors, g.advantages, strict=True))) for g in groups
    )
    metrics[f"{prefix}/correction_sum_residual_abs_max"] = max(
        abs(math.fsum(g.corrected_coefficients)) for g in groups
    )
    return metrics


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    metrics = rollout_metrics(args, samples) if samples else {}
    return log_accuracy(rollout_id, args, samples, rollout_extra_metrics, rollout_time, metrics=metrics)
