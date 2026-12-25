"""Training methods for the reasoning tasks."""

from . import beta_bpo, grpo

METHODS = {"beta-bpo": beta_bpo, "grpo": grpo}
