"""Supervised pre-training: next-action cross-entropy on peak-ending demonstrations.

The resulting SFT actor is the RL starting point and the frozen reference for KL.
With several tasks, every batch holds an equal number of routes from each.
"""
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .evaluation import evaluate
from .model import DecoderTransformer
from .utils import dataset
from .utils.grid import PAD
from .utils.io import save_actor, write_json, write_progress

# The batch sampler's seed is the run seed plus this offset, which keeps its stream apart
# from parameter initialization (seeded with the run seed). Changing it changes every SFT actor.
BATCH_SEED_OFFSET = 100000


def update(model, optimizer, generator, grids, routes, routes_per_task):
    """One optimizer step on a fresh batch; returns loss and gradient norm."""
    parts = [dataset.batch(task_routes, grid, routes_per_task, generator)
             for grid, task_routes in zip(grids, routes, strict=True)]
    width = max(part.shape[1] for part in parts)
    tokens = torch.cat([F.pad(part, (0, width - part.shape[1]), value=PAD) for part in parts])
    logits = model(tokens[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           tokens[:, 1:].reshape(-1), ignore_index=PAD)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach()), gradient_norm=float(norm))


def run_sft(output, grids, routes, model_config, seed, updates, interval, learning_rate, batch_size):
    """Train a new actor; `routes[i]` are the demonstrations of task `grids[i]`.

    Evaluates exactly every `interval` updates and saves checkpoint.pt at the end.
    """
    output = Path(output)
    for grid, task_routes in zip(grids, routes, strict=True):
        dataset.validate(task_routes, grid)
    if batch_size % len(grids):
        raise ValueError('sft.batch_size must split equally between the tasks')
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)   # parameter initialization
    model = DecoderTransformer(**model_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(BATCH_SEED_OFFSET + seed)
    write_json(output / 'settings.json', dict(seed=seed, updates=updates, interval=interval, learning_rate=learning_rate,
                                              batch_size=batch_size, model=model_config))
    trace, started = [], time.monotonic()
    for step in range(updates + 1):
        if step:
            trace.append(dict(step=step, **update(model, optimizer, generator, grids, routes,
                                                  batch_size // len(grids))))
        if step % interval == 0:
            record = evaluate(model, grids, output, step)
            write_progress(output, trace, step, updates, started)
            print(dict(stage='sft', seed=seed, step=step, reward=record['mean_expected_reward']), flush=True)
    save_actor(output / 'checkpoint.pt', model, updates)
