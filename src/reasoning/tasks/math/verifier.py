"""Binary answer verification for MATH, DAPO and math evaluation."""

from .grader import math_equal
from .utils import extract_answer_math


def reward(response: str, label: str) -> float:
    pred_answer = extract_answer_math(response)
    gold_answer = extract_answer_math(label) if "\\boxed" in label else label
    return 1.0 if math_equal(pred_answer, gold_answer, timeout=True) else 0.0
