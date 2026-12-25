"""Demonstrations for supervised pre-training: monotone routes that end on a peak."""
import math

import numpy as np
import torch

from .grid import PAD, RIGHT, TERMINATE, UP


def demonstrations(grid, seed, counts):
    """Draw `counts[i]` distinct random routes to peak i."""
    if len(counts) != 4 or any(type(c) is not int or c < 1 or c > math.comb(x + y, x)
                               for c, (x, y) in zip(counts, grid.peaks, strict=True)):
        raise ValueError("Each peak count must fit its number of distinct monotone paths")
    rng = np.random.default_rng(seed)
    routes = []
    for peak, ((x, y), count) in enumerate(zip(grid.peaks, counts, strict=True)):
        seen = set()
        while len(seen) < count:
            actions = tuple(rng.permutation([RIGHT] * x + [UP] * y).tolist())
            if actions in seen:
                continue
            seen.add(actions)
            routes.append(dict(peak=peak, endpoint=[x, y], actions=list(actions) + [TERMINATE]))
    return routes


def validate(routes, grid):
    """Every route must terminate exactly on the peak it declares, with no duplicates."""
    if not routes:
        raise ValueError("A demonstration dataset cannot be empty")
    seen = set()
    for route in routes:
        actions = route['actions']
        if (not actions or actions[-1] != TERMINATE or
                any(type(action) is not int or action not in (RIGHT, UP) for action in actions[:-1])):
            raise ValueError("Demonstrations must end with exactly one TERMINATE")
        endpoint = [actions.count(RIGHT), actions.count(UP)]
        if (type(route['peak']) is not int or not 0 <= route['peak'] < len(grid.peaks) or
                endpoint != route['endpoint'] or tuple(endpoint) != grid.peaks[route['peak']] or
                len(actions) > grid.max_new_tokens):
            raise ValueError("Demonstration does not reach its declared peak within the grid limit")
        if tuple(actions) in seen:
            raise ValueError("Duplicate demonstration trajectory")
        seen.add(tuple(actions))
    return routes


def batch(routes, grid, count, generator):
    """Sample `count` routes with replacement as padded token rows: prompt, actions, PAD."""
    indices = torch.randint(len(routes), (count,), generator=generator)
    selected = [routes[index] for index in indices.tolist()]
    width = max(len(route['actions']) + 1 for route in selected)
    tokens = torch.full((count, width), PAD, dtype=torch.long)
    for index, route in enumerate(selected):
        tokens[index, :len(route['actions']) + 1] = torch.tensor([grid.prompt_token] + route['actions'])
    return tokens
