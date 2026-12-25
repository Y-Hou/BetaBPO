"""Test verification, aggregation, resumption and split-specific input conventions."""

import json
from types import SimpleNamespace

import pytest

from src.reasoning.tasks import verify
from src.reasoning.tasks.hypospace.dataset import row
from src.reasoning.tasks.hypospace.evaluation import evaluate, log_eval_rollout_data
from src.reasoning.tasks.hypospace.verifier import boolean_key
from src.reasoning.tasks.math import evaluation as math_eval


def test_math_answers():
    assert verify(r"First 2, then \boxed{42}.", "42") == 1
    assert verify(r"\boxed{3}", r"\boxed{4}") == 0
    assert verify("The answer is 0.5", "50%") == 1
    assert verify("No solution", "42") == 0
    assert verify("No solution", "") == 1  # Two original MATH training labels are empty.


def test_hypospace_verifiers():
    voxel = row("3d", "a", "", ["3d:1000@2x2"], {})
    assert verify("Structure:\nLayer 1:\n1 0\n0 0", voxel["label"]) == 1
    spec = dict(variables=["x", "y"], operators=["AND", "OR", "NOT"], max_depth=2)
    boolean = row("boolean", "b", "", [boolean_key("x AND y", spec)], spec)
    assert verify("y AND x<|im_end|>", boolean["label"]) == 1
    assert verify("x OR y", boolean["label"]) == 0


def test_hypospace_means_and_duplicates(monkeypatch, tmp_path):
    def sample(name, response):
        task = row("causal", name, "", ["causal:A->B", "causal:B->A"], {"nodes": ["A", "B"]})
        return SimpleNamespace(label=task["label"], metadata=task["metadata"], response=response)

    data = {
        "causal": {
            "samples": [
                sample("a", "A -> B"),
                sample("b", "A -> B, B -> A"),
                sample("a", "A -> B"),
                sample("b", "<think>unfinished"),
            ]
        }
    }
    expected = dict(problems=2, accuracy=0.5, coverage=0.25)
    assert evaluate(data, 2) == dict(**expected, domains={"causal": expected})
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate(data, 3)
    monkeypatch.setenv("HYPOSPACE_EVAL_LOG", str(tmp_path / "eval.jsonl"))
    args = SimpleNamespace(n_samples_per_eval_prompt=2)
    with pytest.raises(ValueError, match="domain counts"):
        log_eval_rollout_data(0, args, data, {})
    monkeypatch.setattr("src.reasoning.tasks.hypospace.evaluation.TEST_SIZES", {"causal": 2})
    for rollout in (0, 16, 33):
        log_eval_rollout_data(rollout, args, data, {})
    assert [json.loads(line)["updates"] for line in (tmp_path / "eval.jsonl").read_text().splitlines()] == [
        0,
        17,
        34,
    ]

    short = tmp_path / "one-step.jsonl"
    monkeypatch.setenv("HYPOSPACE_EVAL_LOG", str(short))
    args.skip_eval_before_train = True
    log_eval_rollout_data(0, args, data, {})
    assert json.loads(short.read_text())["updates"] == 1


def test_math_pass_at_k_and_resume(monkeypatch, tmp_path):
    assert math_eval.pass_at_k([0, 2], 4) == pytest.approx({"pass@1": 0.25, "pass@2": 5 / 12, "pass@4": 0.5})
    assert math_eval.pass_at_k([0, 1, 1024], 1024)["pass@1024"] == pytest.approx(2 / 3)
    # The original evaluator multiplies the failure probabilities in ascending order.
    assert math_eval.pass_at_k([1, 2, 3, 508, 621, 1023], 1024)["pass@32"] == 0.5306233197623973
    with pytest.raises(ValueError):
        math_eval.pass_at_k([3], 2)
    calls = []

    def generate(client, url, prompt, count, max_tokens):
        calls.append(count)
        return ["42"] + ["0"] * (count - 1)

    monkeypatch.setattr(math_eval, "generate", generate)
    tokenizer = SimpleNamespace(apply_chat_template=lambda prompt, **kwargs: prompt)
    rows = [{"extra_info": {"index": 1}, "prompt": "6 x 7", "label": "42"}]
    args = rows, tmp_path, tokenizer, "http://localhost", 5, 3072, 3
    assert math_eval.evaluate(*args)["pass@1"] == pytest.approx(0.4)
    assert math_eval.evaluate(*args) == pytest.approx({"pass@1": 0.4, "pass@2": 0.7, "pass@4": 1})
    assert calls == [3, 2]
    rows[0]["label"] = "0"
    with pytest.raises(ValueError, match="does not match"):
        math_eval.evaluate(*args)


def test_hypospace_seed_summary(tmp_path):
    from src.reasoning.tasks.hypospace.evaluation import summarize

    runs = []
    for seed in (42, 43, 44):
        run = tmp_path / str(seed)
        run.mkdir()
        profile = dict(task="hypospace", seed=seed, method="grpo")
        record = dict(
            problems=139, updates=34, samples_per_prompt=64, accuracy=(seed - 40) / 10, coverage=0.25
        )
        (run / "plan.json").write_text(json.dumps({"run": profile}))
        (run / "eval.jsonl").write_text(json.dumps(record) + "\n")
        runs.append(run)
    assert summarize(runs)["accuracy"] == pytest.approx({"mean": 0.3, "std": 0.1})
    with pytest.raises(ValueError, match="distinct seeds"):
        summarize([runs[0], runs[1], runs[1]])
    record["updates"] = 17
    (runs[2] / "eval.jsonl").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="full final"):
        summarize(runs)

    for run in runs:
        plan = json.loads((run / "plan.json").read_text())
        plan["run"].update(num_rollout=6, n_samples_per_eval_prompt=4)
        (run / "plan.json").write_text(json.dumps(plan))
        record.update(updates=6, samples_per_prompt=4)
        (run / "eval.jsonl").write_text(json.dumps(record))
    assert summarize(runs)["settings"]["num_rollout"] == 6
