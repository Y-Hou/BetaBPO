"""Policy-gradient coefficients: what distinguishes one RL method from another.

A method is configured as {"name": NAME, **settings}, with NAME one of
grpo, ips-grpo, maxrl, rep-exp, iac-grpo or beta-bpo. Its module provides

  coefficients(rewards, outcomes, features, **settings)   one coefficient per trajectory of a group
  validate(**settings)                                     only if it has settings
  NEEDS_FEATURES = True                                    only if it reads the SFT actor's trajectory features
  SUMS_OVER_TOKENS = True                                  only betaBPO; see rl.policy_loss

Every method sees one complete group sampled from one prompt.
"""
import torch

from .beta_bpo import reward_post_process as beta_bpo
from .grpo import reward_post_process as grpo
from .iac_grpo import reward_post_process as iac_grpo
from .ips_grpo import reward_post_process as ips_grpo
from .maxrl import reward_post_process as maxrl
from .rep_exp import reward_post_process as rep_exp

IMPLEMENTATIONS = {"grpo": grpo, "ips-grpo": ips_grpo, "maxrl": maxrl, "rep-exp": rep_exp, "iac-grpo": iac_grpo,
                   "beta-bpo": beta_bpo}


def _split(method):
    settings = dict(method)
    name = settings.pop('name', None)
    if name not in IMPLEMENTATIONS:
        raise ValueError(f'Unknown RL method: {name}. Choose one of {", ".join(IMPLEMENTATIONS)}')
    return IMPLEMENTATIONS[name], settings


def _no_settings():
    """Stands in for validate() in modules whose method has no settings."""


def validate(method):
    module, settings = _split(method)
    try:
        getattr(module, 'validate', _no_settings)(**settings)
    except TypeError as error:   # a missing or misspelt setting
        raise ValueError(f'Bad settings for method {method}: {error}') from None
    return method


def needs_features(method):
    return getattr(_split(method)[0], 'NEEDS_FEATURES', False)


def sums_over_tokens(method):
    return getattr(_split(method)[0], 'SUMS_OVER_TOKENS', False)


@torch.no_grad()
def coefficients(method, rewards, outcomes, features=None):
    module, settings = _split(method)
    result = module.coefficients(rewards, outcomes, features, **settings)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite policy-gradient coefficient")
    return result.detach().float()
