"""Frozen response features for βBPO.

Hidden states are averaged over the response tokens and mapped to a low dimension by
one sparse random projection, drawn from the run seed.
"""

import os
from functools import cache, lru_cache

import numpy as np

from .encoding import EncodingConfig, ResponseFeatureEncoder


def pool_response(hidden, mask):
    """Mean over response tokens: a masked float32 sum divided on the hidden states' device."""
    import torch

    valid = mask.float().to(hidden.device)
    if len(hidden) == 0 or valid.sum() == 0:
        return torch.zeros(hidden.shape[-1], dtype=torch.float32)
    # Dividing by a Python integer can round differently on CUDA.
    return (hidden * valid.unsqueeze(-1)).sum(dim=0) / valid.sum()


class SparseProjection:
    """A sparse random map fixed by its seed for the lifetime of the worker."""

    def __init__(self, output_dim=32, *, seed):
        self.output_dim = output_dim
        self.seed = seed
        self.components = None
        self.input_dim = None

    def _draw(self, width):
        density = min(1.0, width**-0.5)
        generator = np.random.default_rng(self.seed)
        keep = generator.random((self.output_dim, width)) < density
        signs = generator.choice((-1.0, 1.0), size=keep.shape)
        scale = (density * self.output_dim) ** -0.5
        return (keep.astype(np.float64) * signs * scale).T

    def project(self, hidden_states):
        hidden = feature_matrix(hidden_states)
        width = hidden.shape[1]
        if self.input_dim is not None and self.input_dim != width:
            raise ValueError(f"Encoder hidden dimension changed from {self.input_dim} to {width}")
        self.input_dim = width
        if self.components is None:
            self.components = self._draw(width)
        projected = np.asarray(hidden @ self.components, dtype=np.float64)
        if not np.isfinite(projected).all():
            raise ValueError("Nonfinite projected response features")
        return projected


def feature_matrix(rows):
    try:
        matrix = np.asarray(rows, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Inconsistent response feature dimensions") from exc
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("Expected a nonempty group of response vectors")
    if not np.isfinite(matrix).all():
        raise ValueError("Response features contain nonfinite values")
    return matrix


@lru_cache(maxsize=1)
def encoder():
    url = os.environ.get("FROZEN_ENCODER_URL")
    if not url:
        raise ValueError("FROZEN_ENCODER_URL is required")
    return ResponseFeatureEncoder(EncodingConfig(server_url=url))


@cache
def projection(seed):
    return SparseProjection(seed=seed)


async def response_features(samples, *, projection_seed):
    """One projected vector per response, in the original sample order."""
    if len({s.group_index for s in samples}) != 1:
        raise ValueError("Expected responses from a single prompt")
    pooled = await encoder().encode_samples(samples)
    return projection(projection_seed).project(pooled)
