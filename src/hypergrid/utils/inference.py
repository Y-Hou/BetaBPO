"""Sample trajectories from the policy, decode them, and re-score them.

All three action logits are sampled without boundary masking. A boundary
crossing ends the episode unsuccessfully. TERMINATE is never appended or forced.
"""
import torch

from .grid import PAD, RIGHT, TERMINATE, UP


def decode(tokens, grid):
    """Apply the task rules to token rows: which cell each trajectory ends in, and its reward.

    A trajectory is valid when it stays inside the grid and its only TERMINATE is
    its last action. Invalid ones share the outcome `grid.invalid_outcome` and
    get zero reward.
    """
    if tokens.ndim != 2 or not tokens[:, 0].eq(grid.prompt_token).all():
        raise ValueError("Every trajectory needs a single prompt token")
    response = tokens[:, 1:]
    mask = response.ne(PAD)
    lengths = mask.sum(1)
    positions = torch.arange(response.shape[1])[None]
    if not torch.equal(mask, positions < lengths[:, None]) or not lengths.gt(0).all():
        raise ValueError("Empty response or noncontiguous padding")
    if not ((response[mask] >= 0) & (response[mask] <= TERMINATE)).all():
        raise ValueError("Only RIGHT, UP, TERMINATE are response actions")
    increments = torch.stack((response.eq(RIGHT), response.eq(UP)), -1).long()
    states = increments.cumsum(1)   # (x, y) after every action
    stopped = response.eq(TERMINATE)
    terminal_stop = stopped.sum(1).eq(1) & (
        ~stopped | positions.eq(lengths[:, None] - 1)).all(1)
    in_bounds = states.lt(grid.height).all(-1).all(-1)
    valid = terminal_stop & in_bounds & lengths.le(grid.max_new_tokens)
    endpoints = states[:, -1]
    outcomes = grid.outcome_index(endpoints[:, 0], endpoints[:, 1])
    outcomes = outcomes.masked_fill(~valid, grid.invalid_outcome)
    rewards = grid.rewards(endpoints) * valid
    return dict(response=response, mask=mask, lengths=lengths, outcomes=outcomes, rewards=rewards)


@torch.no_grad()
def generate(model, grid, count, generator):
    """Sample `count` trajectories; return tokens, `old_logp` (each action's log-probability when sampled) and decode()."""
    cap = grid.max_new_tokens
    tokens = torch.full((count, cap + 1), PAD, dtype=torch.long)
    tokens[:, 0] = grid.prompt_token
    old_logp = torch.zeros((count, cap))
    states = torch.zeros((count, 2), dtype=torch.long)
    active = torch.ones(count, dtype=torch.bool)
    # All randomness is drawn here, once, and turned into actions by inverse-CDF sampling below.
    # Changing the draw or the comparison changes every trajectory, and so every result.
    uniforms = torch.rand((count, cap), generator=generator)
    for step in range(cap):
        ids = active.nonzero().flatten()
        if len(ids) == 0:
            break
        logp = model(tokens[ids, :step + 1])[:, -1].log_softmax(-1)
        cdf = logp.exp().cumsum(-1)
        cdf[:, -1] = 1.
        actions = (uniforms[ids, step, None] >= cdf).sum(-1)
        tokens[ids, step + 1] = actions
        old_logp[ids, step] = logp.gather(1, actions[:, None]).squeeze(1)
        for axis in (RIGHT, UP):
            states[ids, axis] += actions.eq(axis)
        finished = actions.eq(TERMINATE) | states[ids].ge(grid.height).any(-1)
        active[ids[finished]] = False
    width = int(tokens.ne(PAD).sum(1).max())
    tokens, old_logp = tokens[:, :width], old_logp[:, :width - 1]
    return tokens, old_logp, decode(tokens, grid)


def score(model, tokens, info):
    """Log-probability of every sampled action under the current model (with gradients)."""
    logp = model(tokens[:, :-1]).log_softmax(-1)
    safe = info['response'].masked_fill(~info['mask'], TERMINATE)
    return logp.gather(-1, safe[..., None]).squeeze(-1).masked_fill(~info['mask'], 0.)


@torch.no_grad()
def response_features(sft_actor, tokens, info):
    """Trajectory feature: the frozen SFT actor's mean final-layer hidden state over the emitted actions."""
    hidden = sft_actor.hidden(tokens)[:, 1:]
    return (hidden * info['mask'][..., None]).sum(1) / info['lengths'][:, None]
