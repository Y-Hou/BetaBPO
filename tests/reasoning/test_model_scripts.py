"""The launcher must preserve every Slime model definition, including external ones."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.reasoning import train
from src.reasoning.utils.models import find_model_script, load_model_script
from src.reasoning.utils.runtime import SLIME

SCRIPTS = sorted(SLIME.glob("**/scripts/models/*.sh"))
LAUNCHER = SLIME.parent / "scripts/run-reasoning.sh"


def launch(action, options, monkeypatch, capsys):
    args = [action, "--print-plan", *options]
    monkeypatch.setattr(sys, "argv", ["run-reasoning", *args])
    train.main()
    result = json.loads(capsys.readouterr().out)
    return result["train"] if action == "train" else result


def model_flags(command):
    start = "--colocate" if "--colocate" in command else str(SLIME / "tools/convert_hf_to_torch_dist.py")
    return command[command.index(start) + 1:command.index("--hf-checkpoint")]


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_slime_recipes(script, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # Read the array with the same expansion that a Slime launch script uses.
    expected = subprocess.check_output([
        "bash", "-c", r'source "$1" >&2 && printf "%s\0" "${MODEL_ARGS[@]}"', "bash", script
    ]).decode().split("\0")[:-1]
    assert find_model_script(script.stem.swapcase()) == script
    assert expected and expected[0].startswith("--")
    hf = tmp_path / "models/hf" / script.stem
    for action in ("convert", "train"):
        options = expected if action == "train" else [v for v in expected if v != "--allgather-cp"]
        for source in (["--model", script.stem], ["--model-script", str(script)],
                       ["--model", script.stem, "--model-args", *expected]):
            command = launch(action, source, monkeypatch, capsys)
            assert model_flags(command) == options
            assert command[command.index("--hf-checkpoint") + 1] == str(hf)


def test_external_slime_definition(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "model with spaces.sh"
    script.write_text(
        'echo "Loading recipe"\n'
        'MODEL_ARGS=(--spec my_package.my_model make_spec --num-layers "$LAYERS" '
        '--moe-layer-freq "[0, 1]" --extra "value with spaces" --literal "*")\n'
    )
    monkeypatch.setenv("LAYERS", "2")
    expected = ["--spec", "my_package.my_model", "make_spec", "--num-layers", "2",
                "--moe-layer-freq", "[0, 1]", "--extra", "value with spaces", "--literal", "*"]
    for action in ("convert", "train"):
        for source in (["--model-script", str(script)], ["--model-args", *expected]):
            flags = ["--model", "Unlisted-Decoder", *source, "--", "--megatron-to-hf-mode", "bridge"]
            command = launch(action, flags, monkeypatch, capsys)
            assert model_flags(command) == expected
            assert command[-2:] == ["--megatron-to-hf-mode", "bridge"]


def test_supplied_slime_checkout(tmp_path):
    checkout = tmp_path / "custom Slime"
    for directory in ("slime", "scripts/models", "tools"):
        (checkout / directory).mkdir(parents=True)
    (checkout / "scripts/models/LocalModel.sh").write_text("MODEL_ARGS=(--spec external.layer make_spec)")
    (checkout / "slime/__init__.py").write_text("PROVIDER = 'external.provider'")
    (checkout / "tools/convert_torch_dist_to_hf.py").write_text(
        "import os, slime\n"
        "print(slime.PROVIDER, os.environ['PYTHONPATH'].split(os.pathsep)[0], sep='\\n')\n"
    )
    options = ["--slime-dir", checkout.name, "--model", "LocalModel"]
    for action, flags in (("convert", []), ("train", [])):
        output = subprocess.check_output([LAUNCHER, action, *options, *flags, "--print-plan"], cwd=tmp_path)
        plan = json.loads(output)
        cmd = plan if action == "convert" else plan["train"]
        entry = cmd[cmd.index("--spec") - 1] if action == "convert" else cmd[0]
        assert Path(entry).is_relative_to(checkout)
        assert cmd[cmd.index("--spec") + 1:cmd.index("--hf-checkpoint")] == ["external.layer", "make_spec"]
    result = subprocess.check_output(
        [LAUNCHER, "export", *options, "--checkpoint", "iter_0000001", "--output", "hf"], cwd=tmp_path, text=True
    )
    assert result.splitlines() == ["external.provider", str(checkout)]


def test_no_implicit_script_from_download(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "local.sh").write_text("touch ran")
    (tmp_path / "config.json").write_text('{"model_type": "custom", "num_experts": 8}')
    with pytest.raises(ValueError, match="--model-script"):
        launch("train", ["--model", "local", "--model-path", str(tmp_path)], monkeypatch, capsys)
    assert not (tmp_path / "ran").exists()


def test_empty_model_script(tmp_path):
    script = tmp_path / "empty.sh"
    script.write_text("MODEL_ARGS=()")
    with pytest.raises(subprocess.CalledProcessError):
        load_model_script(script)


def test_misplaced_preview_cannot_launch(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for flags in (["--model-args", "--swiglu"], ["--", "--extra"]):
        with pytest.raises(SystemExit):
            train.parse_args(["train", *flags, "--print-plan"])
    assert not list(tmp_path.iterdir())


def test_native_arguments_do_not_leak_credentials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in (["--wandb-key", "secret"], ["--wandb-key=secret"]):
        args = train.parse_args(["train", "--print-plan", "--", *key])
        with pytest.raises(ValueError, match="WANDB_API_KEY"):
            train.training_plan(args)


def test_multilatent_attention_preserves_native_kv_channels(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    script = find_model_script("glm5-744B-A40B")
    (tmp_path / "config.json").write_text('{"head_dim": 64}')
    options = ["--model", script.stem, "--model-path", str(tmp_path)]
    command = launch("train", options, monkeypatch, capsys)
    assert model_flags(command) == load_model_script(script)


def test_expert_parallel_launch(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # Override the script's dimensions to ensure the automatic path reads config.json.
    cfg = {"num_experts": 64, "num_experts_per_tok": 4, "moe_intermediate_size": 256, "hidden_size": 1024}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    options = ["--model", "Qwen3-30B-A3B", "--model-path", str(tmp_path), "--gpus", "8", "--tp", "4",
               "--expert-model-parallel-size", "8", "--rollout-num-gpus-per-engine", "8"]
    training = launch("train", options, monkeypatch, capsys)
    conversion = launch("convert", options[:4], monkeypatch, capsys)
    assert model_flags(training) == model_flags(conversion)
    for key, value in {"num-experts": 64, "moe-router-topk": 4, "moe-ffn-hidden-size": 256,
                       "expert-model-parallel-size": 8, "tensor-model-parallel-size": 4, "hidden-size": 1024}.items():
        assert training[training.index("--" + key) + 1] == str(value)
    assert "--moe-grouped-gemm" in training and "--moe-layer-freq" in training


def test_script_names_ignore_separators():
    script = SLIME / "scripts/models/llama3.1-8B-Instruct.sh"
    assert find_model_script("Llama-3.1-8B-Instruct") == script
    assert find_model_script("Qwen2.5-Math-1.5B") is None
    assert find_model_script("Qwen3-4B") != find_model_script("Qwen3-4B-Instruct-2507")


def write_config(directory, **config):
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config))
    return directory


DENSE = dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
             num_key_value_heads=2, rms_norm_eps=1e-5, rope_theta=10000, vocab_size=256, tie_word_embeddings=False)


def test_inference_requires_a_supported_family(tmp_path, monkeypatch, capsys):
    gemma = write_config(tmp_path / "gemma-like", model_type="gemma3_text", hidden_activation="gelu_pytorch_tanh", **DENSE)
    with pytest.raises(ValueError, match="--model-script"):
        launch("convert", ["--model-path", str(gemma)], monkeypatch, capsys)
    llama = write_config(tmp_path / "llama-like", model_type="llama", hidden_act="silu", max_position_embeddings=4096, **DENSE)
    command = launch("convert", ["--model-path", str(llama)], monkeypatch, capsys)
    flags = model_flags(command)
    assert flags[flags.index("--max-position-embeddings") + 1] == "4096"
    assert "--qk-layernorm" not in flags and "--add-qkv-bias" not in flags
