"""On-policy RL from the SFT actor.

Each update samples one fresh group of trajectories per task, turns the group's
rewards into per-trajectory coefficients (methods/), and takes one clipped
policy-gradient step on the mean loss over tasks. The loop is the same for every
method; a method contributes its coefficients and, for betaBPO only, how the
loss is reduced over a trajectory's tokens. A frozen copy of the SFT actor
supplies trajectory features (betaBPO, RepExp) and the KL reference. There is no
entropy bonus and no KL penalty.
"""
import copy
import time
from pathlib import Path

import torch

from . import methods
from .evaluation import evaluate, exact_distribution
from .utils.inference import generate, response_features, score
from .utils.io import load_actor, save_actor, state_hash, write_json, write_progress

# The trajectory sampler's seed is the run seed plus this offset. Changing it changes every RL run.
ROLLOUT_SEED_OFFSET = 300000


def policy_loss(new_logp, old_logp, coefficient, mask, sum_over_tokens, clip=.2):
    """PPO-clipped surrogate of one group, reduced over each trajectory's tokens by sum or mean.

    With a single optimization pass per group the ratio is 1 up to rounding
    (update() checks this), so the clip never binds; it is kept so the loss has
    the same form as in the LLM experiments.
    """
    ratio = (new_logp - old_logp).masked_fill(~mask, 0.).exp()
    advantage = coefficient[:, None]
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    sums = surrogate.masked_fill(~mask, 0.).sum(1)
    return -(sums if sum_over_tokens else sums / mask.sum(1)).mean()


def update(model, sft_actor, grids, optimizer, generator, method, group_size):
    """One optimizer step; returns loss, gradient norm and each task's mean sampled reward."""
    optimizer.zero_grad(set_to_none=True)
    losses, rewards = [], {}
    for grid in grids:
        tokens, old_logp, info = generate(model, grid, group_size, generator)
        features = response_features(sft_actor, tokens, info) if methods.needs_features(method) else None
        coefficient = methods.coefficients(method, info['rewards'], info['outcomes'], features)
        new_logp = score(model, tokens, info)
        rollout_error = float((new_logp.detach() - old_logp).abs().max())
        if rollout_error > 2e-5:
            raise ValueError(f"Rollout/scoring mismatch: {rollout_error}")
        losses.append(policy_loss(new_logp, old_logp, coefficient, info['mask'], methods.sums_over_tokens(method)))
        rewards[f'reward_{grid.name}'] = float(info['rewards'].mean())
    loss = torch.stack(losses).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach()), gradient_norm=float(norm), **rewards)


def run_rl(output, sft_checkpoint, grids, method, seed, updates, interval, learning_rate, group_size):
    """Train from the SFT actor; evaluate exactly every `interval` updates, including step 0."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = load_actor(sft_checkpoint)
    sft_actor = copy.deepcopy(model).eval().requires_grad_(False)
    references = [exact_distribution(sft_actor, grid) for grid in grids]
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(ROLLOUT_SEED_OFFSET + seed)
    write_json(output / 'settings.json', dict(method=method, seed=seed, updates=updates, interval=interval,
                                              learning_rate=learning_rate, group_size=group_size,
                                              sft_checkpoint=str(sft_checkpoint), sft_actor_sha256=state_hash(sft_actor)))
    trace, started = [], time.monotonic()
    for step in range(updates + 1):
        if step:
            trace.append(dict(step=step, **update(model, sft_actor, grids, optimizer, generator, method, group_size)))
        if step % interval == 0:
            record = evaluate(model, grids, output, step, references)
            write_progress(output, trace, step, updates, started)
            print(dict(stage='rl', seed=seed, method=method, step=step,
                       reward=record['mean_expected_reward']), flush=True)
    save_actor(output / 'checkpoint.pt', model, updates, method=method)
