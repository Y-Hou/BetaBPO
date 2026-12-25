"""Prompt groups in Slime rollout batches."""

from collections import defaultdict


def group_indices(samples):
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[sample.group_index].append(index)
    return groups
