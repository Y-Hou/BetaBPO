"""Exact terminal probabilities, expected reward, and KL(policy || SFT actor).

Nothing here is sampled. Every action history is enumerated; histories that reach
the same cell stay separate until their probabilities are summed. Invalid
boundary moves are leaves with zero reward; their mass is kept in one bucket of
the terminal distribution.
"""
from pathlib import Path

import numpy as np
import torch

from .utils.grid import RIGHT, TERMINATE, UP
from .utils.io import state_hash, write_json

PREFIXES_PER_FORWARD = 1024


@torch.no_grad()
def exact_distribution(model, grid):
    """Enumerate all trajectories breadth-first, one more action per round.

    Each round scores every live prefix once. TERMINATE closes a prefix as a
    valid leaf at its current cell; a move off the grid closes it as an invalid
    leaf; a move that stays inside extends it. Returns per-leaf `logp` and
    `outcomes`, and `terminal`: the probability of each cell plus the invalid bucket.
    """
    prefix = torch.tensor([[grid.prompt_token]])
    states = torch.zeros((1, 2), dtype=torch.long)   # (x, y) reached by each prefix
    prefix_logp = np.zeros(1)
    leaf_logp, leaf_outcomes = [], []
    for _ in range(grid.max_new_tokens):
        chunks = []
        for start in range(0, len(prefix), PREFIXES_PER_FORWARD):
            logits = model(prefix[start:start + PREFIXES_PER_FORWARD])[:, -1].double()
            chunks.append(logits.log_softmax(-1).numpy())
        action_logp = np.concatenate(chunks)
        leaf_logp.append(prefix_logp + action_logp[:, TERMINATE])
        leaf_outcomes.append(grid.outcome_index(states[:, 0], states[:, 1]).numpy())
        child_prefixes, child_states, child_logp = [], [], []
        for axis in (RIGHT, UP):
            stays = states[:, axis] < grid.height - 1
            stays_np = stays.numpy()
            leaves = ~stays_np
            if leaves.any():
                leaf_logp.append(prefix_logp[leaves] + action_logp[leaves, axis])
                leaf_outcomes.append(np.full(leaves.sum(), grid.invalid_outcome))
            if not stays.any():
                continue
            child = states[stays].clone()
            child[:, axis] += 1
            action = torch.full((len(child), 1), axis, dtype=torch.long)
            child_prefixes.append(torch.cat((prefix[stays], action), 1))
            child_states.append(child)
            child_logp.append(prefix_logp[stays_np] + action_logp[stays_np, axis])
        if not child_prefixes:
            break
        prefix = torch.cat(child_prefixes)
        states = torch.cat(child_states)
        prefix_logp = np.concatenate(child_logp)
    logp = np.concatenate(leaf_logp)
    outcomes = np.concatenate(leaf_outcomes)
    terminal = np.bincount(outcomes, weights=np.exp(logp), minlength=grid.invalid_outcome + 1)
    if not np.isfinite(logp).all() or abs(terminal.sum() - 1) > 1e-10:
        raise ValueError(f"Invalid exact distribution, mass={terminal.sum()}")
    return dict(logp=logp, outcomes=outcomes, terminal=terminal)


def metrics(distribution, grid, reference=None):
    """Summaries of one exact distribution; with `reference` (the SFT actor's), also KL from it."""
    terminal = distribution['terminal']
    reward = np.r_[grid.reward_map().numpy().reshape(-1), 0.]   # per outcome; the invalid bucket pays 0
    peaks = terminal[[grid.outcome_index(x, y) for x, y in grid.peaks]]
    # Shoulder and background cells are recognised by their reward level.
    shoulder = np.isclose(reward, grid.base_reward + grid.shoulder_increment)
    background = np.isclose(reward, grid.base_reward)
    result = dict(peak_probabilities=peaks.tolist(), peak_mass=float(peaks.sum()),
                  shoulder_mass=float(terminal[shoulder].sum()),
                  background_mass=float(terminal[background].sum()),
                  invalid_mass=float(terminal[-1]), expected_reward=float(terminal @ reward),
                  total_probability=float(terminal.sum()))
    if reference is not None:
        if not np.array_equal(distribution['outcomes'], reference['outcomes']):
            raise ValueError("Exact trajectory enumerations differ")
        p = np.exp(distribution['logp'])
        result['trajectory_kl'] = float(p @ (distribution['logp'] - reference['logp']))
        positive = terminal > 0
        result['terminal_kl'] = float(terminal[positive] @ np.log(
            terminal[positive] / reference['terminal'][positive]))
        if result['trajectory_kl'] < -1e-9 or result['terminal_kl'] < -1e-9:
            raise ValueError("Negative exact KL")
    return result


def evaluate(model, grids, output, step, references=None):
    """Write eval_STEP.json (metrics per task) and terminal_STEP.npz (terminal distributions).

    `references` are the SFT actor's exact distributions, one per task; with them
    the record also holds the KL from the SFT actor.
    """
    record, terminals = dict(step=step, actor_sha256=state_hash(model)), {}
    for index, grid in enumerate(grids):
        distribution = exact_distribution(model, grid)
        name = f'task_{grid.name}'
        record[name] = metrics(distribution, grid, references[index] if references else None)
        terminals[name] = distribution['terminal']
    record['mean_expected_reward'] = float(np.mean([record[name]['expected_reward'] for name in terminals]))
    np.savez_compressed(Path(output) / f'terminal_{step:04d}.npz', **terminals)
    write_json(Path(output) / f'eval_{step:04d}.json', record)
    return record
