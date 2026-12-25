"""Evaluation rollout that works with group reward models.

slime's eval asserts that --group-rm is off, while training uses a group RM.
Evaluation only needs per-sample validity, so it runs slime's own eval loop on a copy of the
args with the group RM off and the plain HypoSpace verifier as the reward. Training rollouts
are untouched.

  --eval-function-path src.reasoning.tasks.hypospace.eval_rollout.generate_rollout
"""

from __future__ import annotations

import copy

from slime.rollout.sglang_rollout import GenerateState, eval_rollout
from slime.rollout.sglang_rollout import generate_rollout as slime_generate_rollout
from slime.utils.async_utils import run


def generate_rollout(args, rollout_id, data_source, evaluation: bool = False):
    if not evaluation:
        return slime_generate_rollout(args, rollout_id, data_source, evaluation=False)
    # GenerateState is a singleton that keeps the args of its first construction and training
    # rollouts read group_rm and the RM path from it. Build it from the training args first so
    # the eval copy below can never leak into training.
    GenerateState(args)
    eval_args = copy.copy(args)
    eval_args.group_rm = False
    eval_args.custom_rm_path = "src.reasoning.tasks.hypospace.evaluation.eval_reward_fn"
    output, _ = run(eval_rollout(eval_args, rollout_id))
    return output
