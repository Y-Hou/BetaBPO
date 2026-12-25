"""Task configurations and binary verification."""

import asyncio

from . import hypospace, math

TASKS = {"math": math, "hypospace": hypospace}


def verify(response: str, label: str) -> float:
    from .hypospace import verifier

    if verifier.is_label(label):
        return verifier.reward(response, label)
    from .math.verifier import reward

    return reward(response, label)


async def grade_samples(samples, grader):
    """Run the selected verifier on a group or a single response."""
    loop = asyncio.get_running_loop()
    if isinstance(samples, list):
        return await asyncio.gather(*(loop.run_in_executor(None, grader, s.response, s.label) for s in samples))
    return await loop.run_in_executor(None, grader, samples.response, samples.label)


async def reward_fn(args, samples, **kwargs):
    return await grade_samples(samples, verify)
