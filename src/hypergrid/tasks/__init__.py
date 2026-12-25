"""Choose the prompt and reward setup shared by SFT and RL."""

from . import single_task, two_task

TASKS = {'single_task': single_task, 'two_task': two_task}
