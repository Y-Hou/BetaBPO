"""HypoSpace accuracy and coverage, averaged over test questions."""

import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from ...utils import tracking
from .. import grade_samples
from . import EVAL_SAMPLES, ROLLOUTS, TEST_SIZES, checked_reward, diagnostics
from .verifier import parse_label, score


async def eval_reward_fn(args, samples, **kwargs):
    return await grade_samples(samples, checked_reward)


def problem_metrics(samples, *, details=None):
    """Count each admissible hypothesis at most once for coverage."""
    found = set()
    valid = 0
    admissible = len(parse_label(samples[0].label)["keys"])
    if details is not None:
        samples = sorted(samples, key=lambda s: s.index)
        details.update(curve={}, examples=[])
    for i, sample in enumerate(samples, start=1):
        value, key = score(sample.response, sample.label)
        if value:
            found.add(key)
            valid += 1
        if details is not None:
            if i in (1, 2, 4, 8, 16, 32, 64):
                details["curve"][i] = len(found) / admissible
            if i <= 2:
                details["examples"].append(dict(valid=value, response=sample.response))
    if details is not None:
        details.update(distinct=len(found), admissible=admissible, uniqueness=len(found) / valid if valid else 0.0)
    return valid / len(samples), len(found) / admissible


def evaluate(data, n_samples, *, details=None):
    # Average within each domain, then weight the domains by their problem counts.
    domains = {}
    for name, batch in data.items():
        groups = defaultdict(list)
        for sample in batch["samples"]:
            # Different prompts can have identical admissible sets.
            metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
            groups[metadata.get("problem_id"), sample.label].append(sample)
        if not groups or any(len(group) != n_samples for group in groups.values()):
            raise ValueError("Incomplete HypoSpace generation groups")
        if details is not None:
            details[name] = {}
        per_problem = []
        for key, group in groups.items():
            row = details[name].setdefault(key, {}) if details is not None else None
            per_problem.append(problem_metrics(group, details=row))
        accuracy, coverage = zip(*per_problem)
        n = len(groups)
        domains[name] = dict(problems=n, accuracy=sum(accuracy) / n, coverage=sum(coverage) / n)
    problems = sum(domain["problems"] for domain in domains.values())
    if not problems:
        raise ValueError("Incomplete HypoSpace generation groups")

    def weighted_mean(metric):
        return sum(domain[metric] * domain["problems"] for domain in domains.values()) / problems

    return dict(problems=problems, accuracy=weighted_mean("accuracy"), coverage=weighted_mean("coverage"),
                domains=domains)


def log_eval_rollout_data(rollout_id, args, data, extra_metrics):
    sizes = {name: len(batch["samples"]) for name, batch in data.items()}
    if sizes != {name: size * args.n_samples_per_eval_prompt for name, size in TEST_SIZES.items()}:
        raise ValueError(f"Unexpected HypoSpace domain counts: {sizes}")
    details = {} if getattr(args, "use_wandb", False) else None
    metrics = evaluate(data, args.n_samples_per_eval_prompt, details=details)
    # Slime uses ID 0 for both the initial evaluation and the first optimizer update.
    log = Path(os.environ["HYPOSPACE_EVAL_LOG"])
    initial = rollout_id == 0 and not getattr(args, "skip_eval_before_train", False) and not log.exists()
    record = {
        "updates": 0 if initial else rollout_id + 1,
        "samples_per_prompt": args.n_samples_per_eval_prompt,
        **metrics,
    }
    logging.getLogger(__name__).info("HypoSpace %s", record)
    with log.open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    if details is not None:
        values = {f"eval/{key}": record[key] for key in ("accuracy", "coverage", "updates")}
        for name, domain in metrics["domains"].items():
            summary = diagnostics.summarize(domain, details[name].values(), data[name])
            values.update({f"eval/{name}/{key}": value for key, value in summary.items()})
        step = tracking.log_metrics(args, rollout_id, "eval", values)
        diagnostics.save(log, rollout_id, step, details, values)
    return True


def summarize(runs):
    """Table 5 uses the final measurements of three distinct seeds of the same method."""
    records, seeds, settings = [], set(), None
    for run in runs:
        profile = json.loads((run / "plan.json").read_text())["run"]
        seed = profile.pop("seed")
        if profile["task"] != "hypospace" or (settings is not None and settings != profile):
            raise ValueError("Use runs of the same HypoSpace configuration")
        settings = profile
        seeds.add(seed)
        final = json.loads((run / "eval.jsonl").read_text().splitlines()[-1])
        if (final["updates"], final["problems"], final["samples_per_prompt"]) != (
            profile.get("num_rollout", ROLLOUTS),
            sum(TEST_SIZES.values()),
            profile.get("n_samples_per_eval_prompt", EVAL_SAMPLES),
        ):
            raise ValueError(f"Missing full final evaluation in {run}")
        records.append(final)
    if len(seeds) != 3 or len(records) != 3:
        raise ValueError("Expected three distinct seeds")
    result = {"settings": settings, "seeds": sorted(seeds)}
    for metric in ("accuracy", "coverage"):
        values = [record[metric] for record in records]
        result[metric] = {"mean": mean(values), "std": stdev(values)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3, help="Run directory for each seed")
    print(json.dumps(summarize(parser.parse_args().runs), indent=2))
