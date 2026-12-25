"""Default directories follow the workspace, and explicit paths take precedence."""

import json
import subprocess
from fnmatch import fnmatch
from pathlib import Path

import pytest

from src.reasoning.train import parse_args
from src.reasoning.utils import download
from src.reasoning.utils.runtime import REPOSITORY

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run-reasoning.sh"


def test_repository_is_the_default_workspace(monkeypatch, tmp_path):
    monkeypatch.delenv("BETABPO_WORKSPACE")
    monkeypatch.chdir(tmp_path)
    args = parse_args(["train", "--model", "Qwen3-4B", "--print-plan"])
    # resolve() follows links, for example a models/ directory that points to larger storage.
    assert args.model_path == (REPOSITORY / "models/hf/Qwen3-4B").resolve()
    assert args.checkpoint == (REPOSITORY / "models/megatron/Qwen3-4B").resolve()
    assert args.data_dir == (REPOSITORY / "data/math").resolve()
    assert args.output.parent == (REPOSITORY / "runs/reasoning").resolve()


def test_workspace_option_and_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("BETABPO_WORKSPACE", str(tmp_path / "from-variable"))
    for options, root in (([], tmp_path / "from-variable"), (["--workspace", str(tmp_path / "from-option")], tmp_path / "from-option")):
        args = parse_args(["train", "--task", "hypospace", "--model", "Qwen3-4B", *options])
        assert args.model_path == root / "models/hf/Qwen3-4B"
        assert args.checkpoint == root / "models/megatron/Qwen3-4B"
        assert args.data_dir == root / "data/hypospace"
        assert args.output == root / "runs/reasoning/Qwen3-4B-hypospace-train-beta-bpo-2-s42"
        convert = parse_args(["convert", "--model", "Qwen3-4B", *options])
        assert convert.checkpoint == args.checkpoint


def test_explicit_paths_win_over_the_workspace(tmp_path):
    args = parse_args(["train", "--workspace", str(tmp_path / "workspace"),
                       "--model-path", str(tmp_path / "hf"), "--checkpoint", str(tmp_path / "mcore"),
                       "--data-dir", str(tmp_path / "data"), "--output", str(tmp_path / "run")])
    assert (args.model_path, args.checkpoint, args.data_dir, args.output) == (
        tmp_path / "hf", tmp_path / "mcore", tmp_path / "data", tmp_path / "run")


def test_export_and_evaluation_defaults_stay_with_the_run(tmp_path):
    run = tmp_path / "runs/reasoning/example"
    checkpoint = run / "checkpoints/iter_0000149"
    checkpoint.mkdir(parents=True)
    args = parse_args(["export", "--model", "Qwen3-4B", "--checkpoint", str(checkpoint)])
    assert args.output == run / "hf/iter_0000149"
    with pytest.raises(SystemExit):
        parse_args(["export", "--model", "Qwen3-4B", "--checkpoint", str(tmp_path / "iter_0000001")])

    def evaluation(*options):
        output = subprocess.check_output([SCRIPT, "evaluate", "--print-plan", *options], cwd=tmp_path, text=True)
        return json.loads(output)

    exported = run / "hf/iter_0000149"
    exported.mkdir(parents=True)
    assert evaluation("--model-path", str(exported))["output"] == str(run / "eval/iter_0000149")
    base = evaluation("--model", "Qwen3-4B")
    assert base["output"] == str(tmp_path / "runs/eval/Qwen3-4B")
    assert base["model"] == str(tmp_path / "models/hf/Qwen3-4B")
    assert base["data_dir"] == str(tmp_path / "data/math")


def test_download_destination(tmp_path):
    def plan(*options):
        output = subprocess.check_output([SCRIPT, "download", "--print-plan", *options], cwd=tmp_path, text=True)
        return json.loads(output)

    assert plan("Qwen/Qwen3-4B")["destination"] == str(tmp_path / "models/hf/Qwen3-4B")
    assert plan("Qwen/Qwen3-4B", "--workspace", "elsewhere")["destination"] == str(tmp_path / "elsewhere/models/hf/Qwen3-4B")
    custom = plan("Qwen/Qwen3-4B", "--revision", "abc", "--model-path", "weights")
    assert (custom["destination"], custom["revision"]) == (str(tmp_path / "weights"), "abc")
    result = subprocess.run([SCRIPT, "download", "Qwen3-4B", "--print-plan"], cwd=tmp_path, capture_output=True)
    assert result.returncode == 2
    assert plan("Qwen/Qwen3-4B")["all_files"] is False
    assert plan("Qwen/Qwen3-4B", "--all-files")["all_files"] is True


def test_download_skips_unused_files():
    needed = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer.model", "merges.txt",
              "model.safetensors.index.json", "model-00001-of-00002.safetensors", "modeling_custom.py"]
    unused = ["onnx/model_q4.onnx", "model.gguf", "tf_model.h5", "flax_model.msgpack",
              "original/consolidated.00.pth", "runs/Jan01/events.out.tfevents"]
    pickled = ["pytorch_model.bin", "pytorch_model-00001-of-00002.bin", "training_args.bin"]
    with_safetensors = download.ignore_patterns(needed + unused + pickled)
    skipped = {f for f in needed + unused + pickled if any(fnmatch(f, p) for p in with_safetensors)}
    assert skipped == set(unused + pickled)
    # Without safetensors, the PyTorch weights are the model and must be kept.
    only_pickled = download.ignore_patterns(["config.json", *pickled, "pytorch_model.bin.index.json"])
    assert not any(fnmatch(f, p) for f in [*pickled, "pytorch_model.bin.index.json"] for p in only_pickled)


def test_hypergrid_workspace(tmp_path):
    hypergrid = ROOT / "scripts" / "run-hypergrid.sh"
    subprocess.run([hypergrid, "two-task", "--prepare-only", "--workspace", "storage"], cwd=tmp_path, check=True,
                   capture_output=True)
    assert (tmp_path / "storage/runs/hypergrid/two-task/plan.json").is_file()
