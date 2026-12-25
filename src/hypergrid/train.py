"""Entry point: expand a configuration into a run plan, then run its SFT and RL jobs.

  python -m src.hypergrid.train prepare --config CONFIG --root ROOT
  python -m src.hypergrid.train sft --root ROOT --index I     one job per seed
  python -m src.hypergrid.train rl  --root ROOT --index I     one job per (rl settings, method, seed)

Use run to prepare and execute every job locally. Slurm jobs take their index
from SLURM_ARRAY_TASK_ID. See README.md for configurations.
"""
import argparse
import math
import os
import warnings
from dataclasses import asdict
from pathlib import Path

import torch

from . import methods
from .model import DecoderTransformer
from .rl import run_rl
from .sft import run_sft
from .tasks import TASKS
from .utils import dataset
from .utils.grid import PAD, Grid
from .utils.io import read_json, write_json

STAGE_KEYS = dict(sft=('updates', 'interval', 'learning_rate', 'batch_size'),
                  rl=('updates', 'interval', 'learning_rate', 'group_size'))


def checked_settings(values, stage):
    """The stage's four settings, validated."""
    values = {key: values[key] for key in STAGE_KEYS[stage]}
    for name, value in values.items():
        if name == 'learning_rate':
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Learning rate must be positive and finite')
        elif type(value) is not int or value < 1:
            raise ValueError(f'{stage}.{name} must be a positive integer')
    if values['updates'] % values['interval']:
        raise ValueError('Updates must be a multiple of the evaluation interval')
    return values


def check_model(config, grids):
    """The policy must speak every task's grammar: three actions out; actions, prompt and PAD in."""
    for grid in grids:
        if (config['input_vocab_size'] <= max(PAD, grid.prompt_token) or
                config['output_vocab_size'] != 3 or config['pad_token_id'] != PAD):
            raise ValueError("HyperGrid needs an input token per action, prompt and PAD=4, and three output actions")
        if config['max_length'] < grid.max_new_tokens + 1:
            raise ValueError("Model context must hold the prompt and the longest trajectory")


def prepare(config_path, root):
    """Validate a configuration, then write ROOT/plan.json and each task's demonstrations.

    plan.json is the configuration plus `sft_tasks` and `rl_tasks`: one entry per
    job, whose position is the --index (and Slurm array index) that runs it.
    """
    config_path, root = Path(config_path), Path(root)
    plan = read_json(config_path)
    task = TASKS[plan['task']]
    grids = task.GRIDS
    if not plan['methods'] or not plan['rl']:
        raise ValueError('At least one method and RL configuration are required')
    if len(grids) == 1 and any(m['name'] == 'maxrl' for m in plan['methods']):
        warnings.warn(
            "Single-task HyperGrid has only one prompt. MaxRL can rescale the update but "
            "cannot reweight across prompts. Use two-task to compare MaxRL across two prompts.",
            stacklevel=2,
        )
    if len({grid.prompt_token for grid in grids}) != len(grids):
        raise ValueError('Every task needs its own prompt token')
    seeds = plan['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int for seed in seeds):
        raise ValueError('Seeds must be a nonempty list of distinct integers')
    model = DecoderTransformer(**plan['model']).config   # rejects bad sizes, fills defaults
    check_model(model, grids)
    if checked_settings(plan['sft'], 'sft')['batch_size'] % len(grids):
        raise ValueError('sft.batch_size must split equally between the tasks')
    # `rl` is one settings object, or a list of them (for example one per group size).
    rl_settings = plan['rl'] if isinstance(plan['rl'], list) else [plan['rl']]
    rl_jobs = [dict(seed=seed, method=methods.validate(method), **checked_settings(settings, 'rl'))
               for settings in rl_settings for method in plan['methods'] for seed in seeds]
    routes = [dataset.validate(rows, grid)
              for rows, grid in zip(task.demonstrations(), grids, strict=True)]
    # Everything is valid; only now create the run directory.
    root.mkdir(parents=True, exist_ok=False)
    for grid, task_routes in zip(grids, routes, strict=True):
        write_json(root / f'demonstrations_{grid.name}.json', task_routes)
    plan['tasks'] = [asdict(grid) for grid in grids]
    plan.update(model=model, sft_tasks=[dict(seed=seed) for seed in seeds], rl_tasks=rl_jobs)
    write_json(root / 'plan.json', plan)
    return plan


def run_stage(root, stage, index):
    """Run job `index` of ROOT/plan.json's `sft_tasks` or `rl_tasks`."""
    root = Path(root)
    plan = read_json(root / 'plan.json')
    job = plan[f'{stage}_tasks'][index]
    seed = job['seed']
    # One thread and deterministic kernels, so that a seed reproduces a run bit for bit.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    grids = [Grid(**spec) for spec in plan['tasks']]
    check_model(plan['model'], grids)
    sft_output = root / 'sft' / f'seed_{seed}'
    if stage == 'sft':
        routes = [read_json(root / f'demonstrations_{grid.name}.json') for grid in grids]
        run_sft(sft_output, grids, routes, plan['model'], seed, **checked_settings(plan['sft'], 'sft'))
    else:
        run_rl(root / 'rl' / f'task_{index:03d}', sft_output / 'checkpoint.pt', grids, job['method'], seed,
               **checked_settings(job, 'rl'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['run', 'prepare', 'sft', 'rl'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.stage in ('prepare', 'run'):
        if args.config is None:
            parser.error(f'{args.stage} requires --config')
        plan = prepare(args.config, args.root)
        if args.stage == 'run':
            for stage in ('sft', 'rl'):
                for index in range(len(plan[f'{stage}_tasks'])):
                    run_stage(args.root, stage, index)
    else:
        index = args.index
        if index is None and 'SLURM_ARRAY_TASK_ID' in os.environ:
            index = int(os.environ['SLURM_ARRAY_TASK_ID'])
        if index is None or index < 0:
            parser.error(f'{args.stage} requires a nonnegative --index or SLURM_ARRAY_TASK_ID')
        run_stage(args.root, args.stage, index)


if __name__ == '__main__':
    main()
