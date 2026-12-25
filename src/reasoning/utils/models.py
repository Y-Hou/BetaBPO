"""Resolve Hugging Face checkpoints and Slime model definitions."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .runtime import SLIME


def full_model_name(value):
    if re.fullmatch(r"\d+(?:\.\d+)?[bB]", value):
        raise argparse.ArgumentTypeError("Give a full model name such as Qwen3-4B, or use --model-path DIR")
    return value


def resolve_model(model, model_path, root):
    """Resolve a model name, repository ID or local path without guessing from parameter count.

    Names and repository IDs select ROOT/models/hf/NAME.
    """
    if model and "/" in model and model_path is None:
        path = Path(model)
        if path.is_absolute() or model.startswith(".") or path.is_dir():
            model_path = path
        model = path.name
    # Preserve the name of a symlink into a revision-specific Hugging Face cache.
    if not model:
        model = model_path.absolute().name if model_path else "Qwen3-4B"
    name = Path(model).name
    return name, (model_path or Path(root) / "models/hf" / name).resolve()


def read_config(directory, print_plan):
    path = directory / "config.json"
    if print_plan and not path.exists():
        print(f"Missing {path}. Showing run options only. Architecture checks require config.json.", file=sys.stderr)
        return None
    config = json.loads(path.read_text())
    return config.get("text_config", config)


# Dense decoders whose Megatron options we derive from config.json. The result
# matches Slime's own definitions for Qwen2.5, Qwen3 and Llama 3 checkpoints.
INFERRED_FAMILIES = ("llama", "qwen2", "qwen3")


def _script_key(name):
    """Ignore case, hyphens and underscores, so Llama-3.1-8B-Instruct matches llama3.1-8B-Instruct.sh."""
    return re.sub(r"[-_\s]", "", name.casefold())


def find_model_script(name, slime_dir=SLIME):
    """Match a complete Slime model name in either script directory."""
    for root in (slime_dir, slime_dir / "slime"):
        for script in sorted((root / "scripts/models").glob("*.sh")):
            if _script_key(script.stem) == _script_key(name):
                return script
    return None


def load_model_script(path):
    """Read a trusted Slime Bash array without splitting values or evaluating its output."""
    read_array = r'''
        source "$1" >&2
        if [[ $(declare -p MODEL_ARGS 2>/dev/null) != "declare -"*a*" MODEL_ARGS="* || ${#MODEL_ARGS[@]} == 0 ]]; then
            echo "Expected a nonempty MODEL_ARGS array in $1" >&2
            exit 2
        fi
        printf '%s\0' "${MODEL_ARGS[@]}"
    '''
    output = subprocess.check_output(["bash", "-e", "-c", read_array, "bash", path.resolve()])
    if not output.endswith(b"\0"):
        raise ValueError(f"{path} did not return MODEL_ARGS")
    return [os.fsdecode(value) for value in output[:-1].split(b"\0")]


def model_arguments(args):
    """Both conversion and training accept the same Slime model definition."""
    if args.model_script is not None:
        options = load_model_script(args.model_script)
    elif args.model_args is not None:
        options = args.model_args
    else:
        options = checkpoint_arguments(args)
    # Slime handles this flag in its batch and loss code. The Megatron
    # checkpoint converter has no such argument.
    if args.action == "convert":
        return [value for value in options if value != "--allgather-cp"]
    return options


def checkpoint_arguments(args):
    """Use the Slime definition when available and infer ordinary dense models otherwise."""
    script = find_model_script(args.model, args.slime_dir)
    if script and args.print_plan and not (args.model_path / "config.json").is_file():
        print(f"Previewing {script.name} without config.json. Checkpoint dimensions may differ.", file=sys.stderr)
        return load_model_script(script)
    config = read_config(args.model_path, args.print_plan)
    if config is None:
        return []
    if script is not None:
        return checkpoint_dimensions(load_model_script(script), config)
    groups = config.get("num_key_value_heads") or config.get("num_attention_heads")
    if args.action == "train" and groups and groups % args.tp:
        raise ValueError("--tp must divide the query groups in the model's config.json")
    family = config.get("model_type")
    if (config.get("num_experts") or config.get("n_routed_experts") or config.get("linear_num_value_heads")
            or family not in INFERRED_FAMILIES or config.get("hidden_act", "silu") != "silu"):
        raise ValueError(
            f"No Slime model definition matches {args.model}, and options are inferred only for dense "
            f"{', '.join(INFERRED_FAMILIES)} decoders (config.json has model_type {family!r}). "
            "Supply --model-script FILE, for example one from slime/scripts/models, or --model-args."
        )
    try:
        return megatron_args(config)
    except KeyError as exc:
        raise ValueError(f"Missing {exc} in config.json. Supply --model-script for {args.model}") from exc


def checkpoint_dimensions(options, config):
    """Keep Slime's architecture options, using checkpoint values for shared dimensions."""
    rope = config.get("rope_parameters") or {}
    fields = {
        "--num-layers": "num_hidden_layers", "--hidden-size": "hidden_size",
        "--ffn-hidden-size": "intermediate_size", "--num-attention-heads": "num_attention_heads",
        "--num-query-groups": "num_key_value_heads",
        "--norm-epsilon": "rms_norm_eps", "--vocab-size": "vocab_size",
        "--rotary-base": "rope_theta", "--rotary-percent": "partial_rotary_factor",
        "--num-experts": "num_experts", "--moe-ffn-hidden-size": "moe_intermediate_size",
        "--moe-router-topk": "num_experts_per_tok",
    }
    # With multi-latent attention, head_dim and kv_channels describe different dimensions.
    if "--multi-latent-attention" not in options:
        fields["--kv-channels"] = "head_dim"
    for index, option in enumerate(options):
        if option in fields:
            key = fields[option]
            value = rope.get(key, config.get(key))
            if value is not None and float(options[index + 1]) != value:
                options[index + 1] = str(int(value) if option == "--rotary-base" else value)
    untie = "--untie-embeddings-and-output-weights"
    if config.get("tie_word_embeddings") is True and untie in options:
        options.remove(untie)
    elif config.get("tie_word_embeddings") is False and untie not in options:
        options.append(untie)
    return options


def megatron_args(config):
    """Use the same model dimensions for HF conversion and Slime training."""
    heads = config["num_attention_heads"]
    rope = config.get("rope_parameters") or {}
    theta = rope.get("rope_theta", config.get("rope_theta"))
    if theta is None:
        raise ValueError("Expected rope_theta in the model's config.json or rope_parameters")
    if isinstance(theta, float) and theta.is_integer():
        theta = int(theta)
    options = [
        "--swiglu", "--num-layers", config["num_hidden_layers"], "--hidden-size", config["hidden_size"],
        "--ffn-hidden-size", config["intermediate_size"], "--num-attention-heads", heads,
        "--group-query-attention", "--num-query-groups", config.get("num_key_value_heads", heads),
        "--use-rotary-position-embeddings", "--disable-bias-linear",
        "--normalization", "RMSNorm", "--norm-epsilon", config["rms_norm_eps"],
        "--rotary-base", theta, "--vocab-size", config["vocab_size"],
    ]
    # These conventions are implicit in the HF model type for Qwen2 and Qwen3.
    family = config["model_type"]
    if config.get("attention_bias", family == "qwen2"):
        options.append("--add-qkv-bias")
    if config.get("head_dim") is not None:
        options += ["--kv-channels", config["head_dim"]]
    if config.get("qk_layernorm", family == "qwen3"):
        options.append("--qk-layernorm")
    if not config["tie_word_embeddings"]:
        options.append("--untie-embeddings-and-output-weights")
    scaling = config.get("rope_scaling") or rope
    if scaling.get("rope_type") == "llama3":
        options += ["--use-rope-scaling", "--rotary-scaling-factor", scaling["factor"]]
    if family == "llama" and config.get("max_position_embeddings"):
        # As in Slime's Llama definitions. Its Qwen definitions leave the Megatron default.
        options += ["--max-position-embeddings", config["max_position_embeddings"]]
    return list(map(str, options))
