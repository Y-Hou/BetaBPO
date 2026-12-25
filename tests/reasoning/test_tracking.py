"""Exercise logging hooks without a W&B account or a GPU."""

import ast
import importlib
import json
import os
import logging
from types import SimpleNamespace

import pytest

from src.reasoning.methods import METHODS
from src.reasoning.methods.beta_bpo.formula import LEVERAGE_METADATA_KEY
from src.reasoning.tasks.hypospace import evaluation
from src.reasoning.tasks.hypospace.dataset import row
from src.reasoning.train import parse_args, training_plan
from src.reasoning.utils import tracking
from src.reasoning.utils.runtime import SLIME


def plan(*options):
    return training_plan(parse_args(["train", "--print-plan", *options]))


def value(cmd, name):
    return cmd[cmd.index("--" + name) + 1]


def slime_function(module, name):
    """Read the bundled function without importing the GPU training stack."""
    tree = ast.parse((SLIME / "slime" / module).read_text())
    return next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == name)


def test_training_worker_flushes_once_after_final_metrics():
    fn = slime_function("backends/megatron_utils/actor.py", "train_actor")
    tail = compile(ast.Module(fn.body[-2:], type_ignores=[]), "actor.py", "exec")
    events = []
    args = SimpleNamespace(use_wandb=True, num_rollout=3)
    scope = dict(self=SimpleNamespace(args=args), log_perf_data=lambda i, args: events.append(i),
                 finish_tracking=lambda args: events.append("finished"))
    for i in (1, 2):
        exec(tail, scope, {"rollout_id": i})
    assert events == [1, 2, "finished"]
    args.use_wandb = False
    exec(tail, scope, {"rollout_id": 2})
    assert events[-1] == 2


@pytest.mark.parametrize("fail", [False, True])
def test_tracking_service_stops_after_flush_and_reports_failures(fail, caplog):
    events = []

    def finish():
        events.append("finished")
        client.run = None

    def teardown():
        events.append("stopped")
        # W&B propagates a nonzero service exit with sys.exit().
        if fail:
            raise SystemExit(1)

    client = SimpleNamespace(run=object(), finish=finish, teardown=teardown)
    scope = {"wandb": client, "logging": logging, "__name__": __name__}
    fn = slime_function("utils/logging_utils.py", "finish_tracking")
    exec(compile(ast.Module([fn], type_ignores=[]), "logging_utils.py", "exec"), scope)
    close = scope["finish_tracking"]
    close(SimpleNamespace(use_wandb=False))
    assert not events
    close(SimpleNamespace(use_wandb=True))
    close(SimpleNamespace(use_wandb=True))
    assert events == ["finished", "stopped"]
    assert ("Failed to finish wandb run" in caplog.text) == fail


def test_tracking_modes_and_credentials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("WANDB_MODE", "WANDB_API_KEY", "WANDB_KEY", "WANDB_DIR", "WANDB_GROUP",
                "WANDB_PROJECT", "WANDB_INIT_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    default = plan("--output", "run")
    assert value(default["train"], "wandb-mode") == "offline"
    assert value(default["train"], "wandb-dir") == str(tmp_path / "run")
    assert value(default["train"], "wandb-project") == "beta-bpo-math"
    assert default["env"]["WANDB_INIT_TIMEOUT"] == "300"
    monkeypatch.setenv("WANDB_KEY", "legacy-secret")
    legacy = plan()
    assert value(legacy["train"], "wandb-mode") == "online"
    assert "legacy-secret" not in json.dumps(legacy)
    assert "WANDB_API_KEY" not in os.environ
    monkeypatch.setenv("WANDB_API_KEY", "example-secret")
    monkeypatch.setenv("WANDB_PROJECT", "my-project")
    monkeypatch.setenv("WANDB_GROUP", "my-group")
    monkeypatch.setenv("WANDB_DIR", "data with spaces")
    tracked = plan("--task", "hypospace")
    assert value(tracked["train"], "wandb-mode") == "online"
    assert value(tracked["train"], "wandb-project") == "my-project"
    assert value(tracked["train"], "wandb-group") == "my-group"
    assert value(tracked["train"], "wandb-dir") == str(tmp_path / "data with spaces")
    assert "example-secret" not in json.dumps(tracked)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert "--use-wandb" not in plan()["train"]
    assert "--custom-rollout-log-function-path" not in plan()["train"]
    overridden = plan("--wandb-mode", "offline", "--wandb-project", "override")
    assert value(overridden["train"], "wandb-mode") == "offline"
    assert value(overridden["train"], "wandb-project") == "override"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("task", ["math", "hypospace"])
def test_rollout_logger_keeps_slime_metrics_and_rewards(monkeypatch, method, task):
    args = SimpleNamespace()
    run = plan("--method", method, "--task", task, "--wandb-mode", "offline")
    cmd = run["train"]
    assert {"--use-wandb", "--log-correct-samples", "--wandb-always-use-train-step"} <= set(cmd)
    path = value(cmd, "custom-rollout-log-function-path")
    assert path == METHODS[method].ROLLOUT_LOG
    log = importlib.import_module(path.rsplit(".", 1)[0]).log_rollout_data
    monkeypatch.setenv("BETA_BPO_BETA", "2")
    captured = []
    monkeypatch.setattr(tracking, "log_metrics", lambda *vals: captured.append(vals))
    samples = []
    for i, binary in enumerate([1, 0, 0, 0]):
        samples.append(SimpleNamespace(group_index=i % 2, metadata={LEVERAGE_METADATA_KEY: 0.2 + 0.1 * i},
                                       get_reward_value=lambda args, v=binary: v))
    before = [(s.get_reward_value(args), s.metadata.copy()) for s in samples]
    assert log(7, args, samples, {}, 0.5) is False
    assert [(s.get_reward_value(args), s.metadata) for s in samples] == before
    assert len(captured) == 1 and captured[0][:3] == (args, 7, "rollout")
    metrics = captured[0][-1]
    assert metrics["rollout/accuracy"] == 0.25
    if method == "grpo":
        assert metrics == {"rollout/accuracy": 0.25}
        return
    prefix = "rollout/beta_bregman_v2"
    assert metrics[f"{prefix}/beta"] == 2
    assert metrics[f"{prefix}/leverage/mean"] == pytest.approx(0.35)
    assert metrics[f"{prefix}/correction_sum_residual_abs_max"] < 1e-12


def test_hypospace_tracking_preserves_scores_and_keeps_examples_local(monkeypatch, tmp_path):
    def sample(index, problem, response):
        keys = ["causal:A->B", "causal:B->A"] if problem == "a" else ["causal:A->B"]
        task = row("causal", problem, "", keys, {"nodes": ["A", "B"]})
        return SimpleNamespace(index=index, label=task["label"], metadata=task["metadata"], response=response)

    samples = [
        sample(1, "a", "B -> A"),
        sample(3, "b", "A -> B"),
        sample(0, "a", ""),
        sample(2, "b", "A -> B"),
    ]
    data = {"causal": dict(samples=samples, truncated=[False, True, False, False])}
    monkeypatch.setattr(evaluation, "TEST_SIZES", {"causal": 2})
    log = tmp_path / "eval.jsonl"
    monkeypatch.setenv("HYPOSPACE_EVAL_LOG", str(log))
    args = SimpleNamespace(n_samples_per_eval_prompt=2, use_wandb=False)
    assert evaluation.log_eval_rollout_data(16, args, data, {})
    assert list(tmp_path.iterdir()) == [log]
    captured = []

    def capture(config, rollout, prefix, values):
        assert (config, rollout, prefix) == (args, 16, "eval")
        captured.append(values)
        return 16

    monkeypatch.setattr(tracking, "log_metrics", capture)
    args.use_wandb = True
    assert evaluation.log_eval_rollout_data(16, args, data, {})
    original, tracked = log.read_text().splitlines()
    assert tracked == original
    assert [sample.index for sample in samples] == [1, 3, 0, 2]
    metrics, = captured
    assert all(isinstance(value, (int, float)) for value in metrics.values())
    assert metrics["eval/updates"] == 17
    assert metrics["eval/accuracy"] == metrics["eval/causal/validity"] == 0.75
    assert metrics["eval/coverage"] == metrics["eval/causal/recovery"] == 0.75
    assert metrics["eval/causal/recovery@1"] == 0.5
    assert metrics["eval/causal/recovery@2"] == 0.75
    assert metrics["eval/causal/recovery_micro"] == 2 / 3
    assert metrics["eval/causal/uniqueness"] == 0.75
    assert metrics["eval/causal/truncated"] == 0.25
    assert metrics["eval/causal/gibberish"] == 0.25
    assert json.loads((tmp_path / "eval_diag.jsonl").read_text())["step"] == 16
    examples = (tmp_path / "eval_samples" / "step16_causal.jsonl").read_text().splitlines()
    assert len(examples) == 4
    assert json.loads(examples[0]) == {"problem_id": "a", "valid": 0.0, "response": ""}
