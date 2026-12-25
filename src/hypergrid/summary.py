"""Aggregate HyperGrid results over seeds for the comparisons and group-size sweep."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def summarize(root, target=None):
    """Use the first shared update reaching the target, or flag the final update if missed."""
    plan = json.loads((root / 'plan.json').read_text())
    n = len(plan['seeds'])
    for start in range(0, len(plan['rl_tasks']), n):
        job = plan['rl_tasks'][start]
        steps = [job['updates']] if target is None else range(0, job['updates'] + 1, job['interval'])
        for step in steps:
            records = [json.loads((root / 'rl' / f'task_{i:03d}' / f'eval_{step:04d}.json').read_text())
                       for i in range(start, start + n)]
            rewards = [r['mean_expected_reward'] for r in records]
            if target is None or mean(rewards) >= target:
                break
        tasks = [key for key in records[0] if key.startswith('task_')]
        kl = {key: [r[key]['terminal_kl'] for r in records] for key in tasks}
        values = dict(reward=rewards, terminal_kl=[mean(row) for row in zip(*kl.values())],
                      peaks_kept=[sum(p >= .05 for key in tasks for p in r[key]['peak_probabilities'])
                                  for r in records])
        if len(tasks) > 1:
            values.update({f'kl_{key}': v for key, v in kl.items()})
        result = dict(method=job['method'], group_size=job['group_size'], seeds=n, step=step,
                      **{k: dict(mean=mean(v), std=stdev(v) if n > 1 else None) for k, v in values.items()})
        if target is not None:
            result.update(target=target, target_reached=result['reward']['mean'] >= target)
        yield result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--target', type=float, help='First evaluation reaching this mean reward, else the last')
    args = parser.parse_args()
    print(json.dumps(list(summarize(args.root, args.target)), indent=2))
