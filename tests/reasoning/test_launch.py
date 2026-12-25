"""Check the published model, task and method combinations without loading weights."""

import importlib
import json
import subprocess
from pathlib import Path

import pytest

from src.reasoning.methods import METHODS, beta_bpo
from src.reasoning.train import parse_args, training_plan
from src.reasoning.utils.models import megatron_args, read_config

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run-reasoning.sh"


def test_setup_help_does_not_download(tmp_path):
    result = subprocess.check_output([SCRIPT, "setup", "--help"], cwd=tmp_path, text=True)
    assert "Megatron-Bridge-dev_rl" in result
    assert not list(tmp_path.iterdir())


def test_distributed_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    args = parse_args(["train", "--print-plan", "--model", "LocalModel"])
    for key in ("NCCL_NVLS_ENABLE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    env = training_plan(args)["env"]
    assert env["NCCL_NVLS_ENABLE"] == "0"
    assert (env["MASTER_ADDR"], env["MASTER_PORT"]) == ("127.0.0.1", "29500")
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/sh\n[ "$*" = "topo -m" ] && echo "GPU0 X NV18"\n')
    smi.chmod(0o755)
    assert training_plan(args)["env"]["NCCL_NVLS_ENABLE"] == "1"
    smi.write_text('#!/bin/sh\necho "GPU0 X PHB"\n')
    assert training_plan(args)["env"]["NCCL_NVLS_ENABLE"] == "0"
    for key, value in [("NCCL_NVLS_ENABLE", "1"), ("MASTER_ADDR", "localhost"), ("MASTER_PORT", "29501")]:
        monkeypatch.setenv(key, value)
        assert training_plan(args)["env"][key] == value


@pytest.mark.parametrize("method", METHODS)
def test_existing_ray_cluster(method, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    options = ["--actor-num-nodes", "2", "--gpus", "4", "--tp", "2",
               "--pipeline-model-parallel-size", "2", "--rollout-num-gpus-per-engine", "8"]
    if method == "beta-bpo":
        options += ["--encoder-url", "http://encoder:30001"]
    plan = training_plan(parse_args(["train", "--method", method, "--print-plan", *options]))
    command = plan["train"]
    assert plan["run"]["ray_address"] == "auto"
    assert "MASTER_ADDR" not in plan["env"]
    assert not plan["encoder"]
    assert plan["env"].get("FROZEN_ENCODER_URL") == ("http://encoder:30001" if method == "beta-bpo" else None)
    for key, expected in (("actor-num-nodes", 2), ("actor-num-gpus-per-node", 4), ("num-gpus-per-node", 4),
                          ("pipeline-model-parallel-size", 2), ("rollout-num-gpus-per-engine", 8)):
        assert command[command.index("--" + key) + 1] == str(expected)


def test_frozen_encoder_placement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = ["train", "--print-plan", "--task", "hypospace"]
    local = training_plan(parse_args(base + ["--encoder-gpu", "1,2"]))
    assert local["encoder"][-2:] == ["--device", "auto"]
    assert local["env"]["FROZEN_ENCODER_URL"] == "http://127.0.0.1:30001"
    external = training_plan(parse_args(base + ["--encoder-url", "http://127.0.0.1:30123"]))
    assert not external["encoder"]
    assert external["env"]["FROZEN_ENCODER_URL"] == "http://127.0.0.1:30123"
    assert local["train"] == external["train"]


@pytest.mark.parametrize(
    "task,model,split,length",
    [
        ("math", "Qwen2.5-Math-1.5B", "math", 3072),
        ("math", "Qwen3-4B", "dapo", 3072),
        ("math", "Qwen3-8B", "dapo", 8192),
        ("hypospace", "Qwen3-4B", "train", 2048),
    ],
)
def test_paper_plans(task, model, split, length, isolated_workspace):
    args = parse_args(["train", "--print-plan", "--task", task, "--model", model])
    plan = training_plan(args)
    assert plan["run"]["model"] == model
    cmd = plan["train"]

    def option(flag):
        return cmd[cmd.index("--" + flag) + 1]

    data_dir = isolated_workspace / "data" / task
    assert Path(option("prompt-data")) == data_dir / f"{split}.jsonl"
    assert Path(cmd[0]) == SCRIPT.parents[1] / "slime/train.py"
    assert "--use-dynamic-batch-size" in cmd and option("max-tokens-per-gpu") == "9216"
    assert (option("eps-clip"), option("weight-decay"), option("adam-beta1"), option("adam-beta2")) == (
        "0.2", "0.1", "0.9", "0.98"
    )
    assert option("eps-clip-high") == option("eps-clip")
    assert "--use-dynamic-global-batch-size" not in cmd
    assert option("global-batch-size") == ("128" if task == "hypospace" else "256")
    assert option("num-steps-per-rollout") == ("1" if task == "hypospace" else "4")
    assert option("num-epoch") == "1"
    assert int(option("rollout-max-response-len")) == length
    assert "--seed" not in cmd and "--rollout-seed" not in cmd
    assert plan["encoder"]
    assert "--group-rm" in cmd
    for flag, hook in [
        ("custom-rm-path", "reward_fn"),
        ("custom-reward-post-process-path", "reward_post_process"),
        ("custom-pg-loss-reducer-function-path", "loss_reducer"),
    ]:
        module, function = option(flag).rsplit(".", 1)
        assert module == f"{beta_bpo.__name__}.{hook}"
        assert callable(getattr(importlib.import_module(module), function))
    if task == "hypospace":
        assert cmd.count("--start-rollout-id") == 1
        assert option("start-rollout-id") == "0"
        assert (option("rollout-batch-size"), option("n-samples-per-prompt")) == ("8", "16")
        assert (option("num-rollout"), option("eval-interval"), option("n-samples-per-eval-prompt")) == (
            "34",
            "17",
            "64",
        )
        assert option("eval-function-path").startswith("src.reasoning.tasks.hypospace.")
        assert json.loads(option("apply-chat-template-kwargs")) == {"enable_thinking": False}
        assert plan["env"]["BETA_BPO_BETA"] == "2.0"
    else:
        assert "--start-rollout-id" not in cmd
        assert (option("rollout-batch-size"), option("n-samples-per-prompt")) == ("128", "8")
        assert option("save-interval") == "75"
        assert plan["env"]["BETA_BPO_BETA"] == ("1.0" if model == "Qwen3-8B" else "1.5")
        assert "--eval-function-path" not in cmd


@pytest.mark.parametrize("task", ["math", "hypospace"])
def test_grpo_uses_native_normalization(task):
    options = ["train", "--print-plan", "--task", task, "--wandb-mode", "offline", "--model", "Qwen3-8B"]
    args = parse_args([*options, "--method", "grpo"])
    plan = training_plan(args)
    command = plan["train"]
    assert plan["run"]["method"] == "grpo" and plan["run"]["beta"] is None
    assert args.output.name.endswith("-grpo-s42")
    assert not plan["encoder"]
    assert not [key for key in plan["env"] if key.startswith(("BETA_BPO", "MAXRL", "FROZEN"))]
    assert command[command.index("--advantage-estimator") + 1] == "grpo"
    # Slime standardizes the rewards when no hook replaces it.
    for flag in ("custom-reward-post-process-path", "custom-pg-loss-reducer-function-path",
                 "disable-rewards-normalization", "disable-grpo-std-normalization", "normalize-advantages"):
        assert "--" + flag not in command
    for flag in ("custom-rm-path", "custom-rollout-log-function-path"):
        module, function = command[command.index("--" + flag) + 1].rsplit(".", 1)
        assert callable(getattr(importlib.import_module(module), function))
    assert command[command.index("--save-interval") + 1] == ("100000" if task == "hypospace" else "25")
    assert parse_args(options).method == "beta-bpo"


@pytest.mark.parametrize("task", ["math", "hypospace"])
def test_nondefault_seed_scope(task):
    args = parse_args(["train", "--print-plan", "--task", task, "--seed", "43"])
    plan = training_plan(args)
    assert plan["env"]["BETA_BPO_PROJECTION_SEED"] == "43"
    for flag in ("--seed", "--rollout-seed"):
        if task == "hypospace":
            assert plan["train"][plan["train"].index(flag) + 1] == "43"
        else:
            assert flag not in plan["train"]


def test_cli_in_external_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIME_DIR", str(tmp_path / "stale install"))

    def run(*args):
        output = subprocess.check_output([SCRIPT, *args, "--print-plan"], cwd=tmp_path, text=True)
        return json.loads(output)

    converted = run("convert", "--model", "Qwen3-8B")
    assert "--hidden-size" in converted  # Preview the bundled Slime definition before downloading.
    plan = run(
        "train",
        "--model",
        "Qwen3-8B",
        "--maxrl-prompt-weighting",
        "--beta",
        "1.5",
        "--seed",
        "43",
        "--entropy-coef",
        "0.001",
        "--output",
        "results with spaces",
    )
    assert str(tmp_path / "results with spaces" / "checkpoints") in plan["train"]
    assert converted[converted.index("--save") + 1] == plan["train"][plan["train"].index("--load") + 1]
    assert converted[converted.index("--hidden-size") + 1] == plan["train"][plan["train"].index("--hidden-size") + 1]
    assert plan["env"]["BETA_BPO_PROJECTION_SEED"] == "43"
    assert plan["env"]["MAXRL_PROMPT_REWEIGHTING"] == "true"
    assert plan["train"][plan["train"].index("--entropy-coef") + 1] == "0.001"
    exported = run("export", "--model", "Qwen3-8B", "--checkpoint", "iter_0000001", "--output", "exported")
    assert str(tmp_path / "exported") in exported
    slime = SCRIPT.parents[1] / "slime"
    assert plan["train"][0] == str(slime / "train.py")
    assert str(slime / "tools/convert_hf_to_torch_dist.py") in converted
    assert str(slime / "tools/convert_torch_dist_to_hf.py") in exported
    result = run("evaluate", "--model", "Qwen3-8B", "--model-path", "exported", "--output", "eval")
    assert result["samples"] == 512
    assert result["datasets"] == ["aime25", "aime26", "beyond_aime"]
    assert not list(tmp_path.iterdir())


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "other model"
    path.mkdir()
    config = {
        "model_type": "qwen3", "num_hidden_layers": 6, "hidden_size": 192, "intermediate_size": 512,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024,
        "rms_norm_eps": 1e-5, "rope_theta": 50000.0, "tie_word_embeddings": False,
    }
    (path / "config.json").write_text(json.dumps(config))
    return path


def test_checkpoint_is_architecture_source(checkpoint, tmp_path):
    def run(*args):
        return json.loads(subprocess.check_output(
            [SCRIPT, *args, "--print-plan", "--model-path", checkpoint], cwd=tmp_path, text=True
        ))

    converted = run("convert")
    plan = run("train", "--task", "hypospace")
    assert plan["run"]["model"] == checkpoint.name
    assert converted[converted.index("--save") + 1] == str(tmp_path / "models/megatron" / checkpoint.name)
    # Even when a paper preset is requested, the supplied checkpoint determines all dimensions.
    math = run("train", "--model", "Qwen3-8B")
    for command in (converted, plan["train"], math["train"]):
        for flag, value in {"num-layers": 6, "hidden-size": 192, "ffn-hidden-size": 512,
                            "num-attention-heads": 4, "num-query-groups": 2, "kv-channels": 64,
                            "vocab-size": 1024, "rotary-base": 50000, "norm-epsilon": 1e-5}.items():
            assert float(command[command.index("--" + flag) + 1]) == value
        assert "--untie-embeddings-and-output-weights" in command
        assert "--qk-layernorm" in command and "--add-qkv-bias" not in command
    args = parse_args(["train", "--model", str(checkpoint), "--gpus", "4", "--tp", "4"])
    with pytest.raises(ValueError, match="query groups"):
        training_plan(args)


def test_other_model_families(checkpoint):
    config = read_config(checkpoint, print_plan=False)
    config.update(model_type="qwen2", tie_word_embeddings=True)
    del config["head_dim"]
    config["rope_parameters"] = {"rope_theta": config.pop("rope_theta")}
    flags = megatron_args(config)
    assert "--add-qkv-bias" in flags and "--qk-layernorm" not in flags
    assert "--kv-channels" not in flags and "--untie-embeddings-and-output-weights" not in flags
    config.update(model_type="llama", rope_scaling={"rope_type": "llama3", "factor": 32.0})
    flags = megatron_args(config)
    assert "--qk-layernorm" not in flags and "--add-qkv-bias" not in flags
    assert flags[flags.index("--rotary-scaling-factor") + 1] == "32.0"


def test_named_checkpoint_symlink(checkpoint, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("models/hf/Qwen3-8B")
    path.parent.mkdir(parents=True)
    path.symlink_to(checkpoint)
    for options in (["--model", "Qwen3-8B"], ["--model", str(path)], ["--model-path", str(path)]):
        args = parse_args(["train", *options])
        assert args.model_path == checkpoint and args.checkpoint == tmp_path / "models/megatron/Qwen3-8B"
        assert args.model == "Qwen3-8B" and args.max_response_len == 8192
        command = training_plan(args)["train"]
        assert command[command.index("--hidden-size") + 1] == "192"


def test_training_requires_local_config(tmp_path):
    args = parse_args(["train", "--model-path", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="config.json"):
        training_plan(args)


def test_hardware_and_response_overrides(monkeypatch, checkpoint):
    # Settings come from the command line only. Similarly named shell variables have no effect.
    for key, value in {"TRAIN_GPUS": "4", "NUM_GPUS": "8", "TENSOR_MODEL_PARALLEL_SIZE": "2",
                       "MAX_RESPONSE_LEN": "512", "MAX_TOKENS_PER_GPU": "4096",
                       "ROLLOUT_NUM_GPUS_PER_ENGINE": "2"}.items():
        monkeypatch.setenv(key, value)
    assert parse_args(["convert"]).gpus == 4
    assert parse_args(["convert", "--gpus", "1"]).gpus == 1
    for task in ("math", "hypospace"):
        base = ["train", "--model-path", str(checkpoint), "--task", task]
        overrides = ["--gpus", "2", "--tp", "2", "--max-response-len", "128", "--max-tokens-per-gpu", "2048",
                     "--rollout-num-gpus-per-engine", "2"]
        default = [1, 1, 2048, 9216, 1] if task == "hypospace" else [4, 1, 3072, 9216, 1]
        for options, expected in [([], default), (overrides, [2, 2, 128, 2048, 2])]:
            cmd = training_plan(parse_args(base + options))["train"]
            keys = ["actor-num-gpus-per-node", "tensor-model-parallel-size", "rollout-max-response-len",
                    "max-tokens-per-gpu", "rollout-num-gpus-per-engine"]
            assert [int(cmd[cmd.index("--" + k) + 1]) for k in keys] == expected
            if task == "hypospace":
                assert int(cmd[cmd.index("--eval-max-response-len") + 1]) == expected[2]


def test_evaluation_hardware_and_response_overrides(monkeypatch, checkpoint, tmp_path):
    monkeypatch.setenv("MAX_TOKENS", "512")
    monkeypatch.setenv("TP_SIZE", "1")
    args = [SCRIPT, "evaluate", "--print-plan", "--model-path", checkpoint, "--output", tmp_path / "out"]
    for options, tokens, tp in [([], 3072, "2"), (["--max-response-len", "256", "--tp", "1"], 256, "1")]:
        plan = json.loads(subprocess.check_output(args + options))
        assert plan["max_tokens"] == tokens
        assert plan["server"][plan["server"].index("--tp") + 1] == tp
    assert subprocess.run(args + ["--tp", "3"], capture_output=True, check=False).returncode == 2


def test_existing_eval_server_only_needs_local_tokenizer(tmp_path):
    server = "http://localhost:30000"
    result = subprocess.run(
        [SCRIPT, "evaluate", "--print-plan", "--model-path", tmp_path, "--server-url", server,
         "--max-response-len", "123", "--output", tmp_path / "out"],
        check=True, capture_output=True, text=True,
    )
    plan = json.loads(result.stdout)
    assert (plan["server"], plan["max_tokens"]) == (server, 123)
    assert "config.json" not in result.stderr


def test_custom_server_and_export_options(checkpoint, tmp_path):
    common = ["--model-path", checkpoint, "--print-plan", "--output", tmp_path / "out"]
    flags = ["--max-running-requests", "128", "--served-model-name", "my local model"]
    plan = json.loads(subprocess.check_output(
        [SCRIPT, "evaluate", *common, "--trust-remote-code", "--", *flags]
    ))
    command = plan["server"]
    assert command[-len(flags)-1:] == [*flags, "--trust-remote-code"]
    exported = json.loads(subprocess.check_output(
        [SCRIPT, "export", *common, "--checkpoint", "iter_0000001", "--", "--model-name", "my_provider"]
    ))
    assert exported[-2:] == ["--model-name", "my_provider"]
    invalid = [SCRIPT, "evaluate", *common, "--server-url", "http://localhost:30000", "--", *flags]
    assert subprocess.run(invalid, capture_output=True, check=False).returncode == 2


@pytest.mark.parametrize("task", ["math", "hypospace"])
def test_training_overrides(task, checkpoint):
    options = ["train", "--task", task, "--model-path", str(checkpoint),
               "--lr", "3e-6", "--beta", "0", "--ridge", "0.2", "--rollout-temperature", "0.7",
               "--eps-clip", "0.15", "--weight-decay", "0", "--adam-beta1", "0.8", "--adam-beta2", "0.99",
               "--rollout-batch-size", "4", "--n-samples-per-prompt", "8", "--global-batch-size", "16",
               "--save-interval", "5"]
    expected = {"lr": 3e-6, "rollout-temperature": 0.7, "rollout-batch-size": 4, "n-samples-per-prompt": 8,
                "eps-clip": 0.15, "eps-clip-high": 0.15, "weight-decay": 0, "adam-beta1": 0.8, "adam-beta2": 0.99,
                "global-batch-size": 16, "num-steps-per-rollout": 2, "save-interval": 5}
    if task == "hypospace":
        options.extend(["--num-rollout", "6", "--n-samples-per-eval-prompt", "4", "--eval-interval", "3"])
        expected.update({"num-rollout": 6, "n-samples-per-eval-prompt": 4, "eval-interval": 3})
    else:
        options.extend(["--num-epoch", "2"])
        expected["num-epoch"] = 2
    plan = training_plan(parse_args(options))
    for option, value in expected.items():
        assert float(plan["train"][plan["train"].index("--" + option) + 1]) == value
    assert plan["env"]["BETA_BPO_BETA"] == "0.0"
    assert plan["env"]["BETA_BPO_RIDGE"] == "0.2"


def test_feature_run_memory_and_clip_overrides(monkeypatch, checkpoint):
    for name, value in {"ROLLOUT_MEM_FRACTION": "0.4", "LOG_PROBS_CHUNK_SIZE": "8",
                        "ENCODING_MAX_BATCH_TOKENS": "512", "PPO_EPSILON": "0.1"}.items():
        monkeypatch.setenv(name, value)
    options = ["train", "--model-path", str(checkpoint)]
    overrides = ["--sglang-mem-fraction-static", "0.3", "--log-probs-chunk-size", "4",
                 "--encoder-batch-tokens", "256", "--eps-clip", "0.25"]
    for extra, expected in [([], ["0.7", "16", "0.2", "0.2", "32768"]), (overrides, ["0.3", "4", "0.25", "0.25", "256"])]:
        plan = training_plan(parse_args(options + extra))
        cmd = plan["train"]
        keys = ["sglang-mem-fraction-static", "log-probs-chunk-size", "eps-clip", "eps-clip-high"]
        values = [cmd[cmd.index("--" + k) + 1] for k in keys]
        assert values + [plan["encoder"][-1]] == expected


@pytest.mark.parametrize(
    "options",
    [
        ["--entropy-coef", "0.01"],
        ["--entropy-coef", "-1"],
        ["--method", "grpo", "--entropy-coef", "-1"],
        ["--method", "grpo", "--beta", "2"],
        ["--method", "grpo", "--ridge", "0.1"],
        ["--method", "grpo", "--maxrl-prompt-weighting"],
        ["--method", "unknown"],
        ["--model", "4B"],
        ["--task", "hypospace", "--train-set", "math"],
        ["--tp", "3"],
        ["--actor-num-nodes", "2"],
        ["--ray-address", "auto"],
        ["--max-response-len", "0"],
        ["--max-tokens-per-gpu", "-1"],
        ["--gpus", "0"],
        ["--gpus", "2", "--rollout-num-gpus-per-engine", "3"],
        ["--ridge", "0"],
        ["--ridge", "inf"],
        ["--beta", "nan"],
        ["--task", "hypospace", "--maxrl-prompt-weighting"],
        ["--lr", "nan"],
        ["--weight-decay", "-0.1"],
        ["--adam-beta1", "1"],
        ["--adam-beta2", "nan"],
        ["--sglang-mem-fraction-static", "1"],
        ["--eps-clip", "0"],
        ["--global-batch-size", "4"],
        ["--global-batch-size", "263"],
        ["--num-rollout", "2", "--num-epoch", "1"],
    ],
)
def test_invalid_plans(options):
    with pytest.raises(SystemExit):
        parse_args(["train", *options])


def test_model_name_is_not_a_size_alias(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("Qwen3-4B", "Qwen3.5-4B", "Another-4B", "Qwen3-30B-A3B"):
        for model in (name, f"org/{name}"):
            args = parse_args(["train", "--model", model, "--print-plan"])
            assert args.model == name
            assert args.model_path == tmp_path / "models/hf" / name
            assert args.checkpoint == tmp_path / "models/megatron" / name
            assert args.output.name.startswith(name + "-")
