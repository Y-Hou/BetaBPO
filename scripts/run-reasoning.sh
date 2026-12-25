#!/usr/bin/env bash
# A shared launcher for mathematical reasoning and HypoSpace.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MEGATRON_DIR="${MEGATRON_DIR:-$repo/Megatron-LM}"
export PYTHONPATH="$MEGATRON_DIR:$repo:$repo/slime:$repo/Megatron-Bridge-dev_rl/src${PYTHONPATH:+:$PYTHONPATH}"
python="${PYTHON:-python3}"

case "${1:-}" in
    setup)
        case "${2:-}" in
            "") exec git -C "$repo" submodule update --init --depth 1 -- Megatron-Bridge-dev_rl ;;
            -h|--help) echo "Usage: $0 setup   Initialize the Megatron-Bridge-dev_rl submodule" ;;
            *) echo "Usage: $0 setup" >&2; exit 2 ;;
        esac ;;
    prepare)
        case "${2:-}" in
            math|hypospace) task="$2"; shift 2; exec "$python" -m "src.reasoning.tasks.$task.dataset" "$@" ;;
            -h|--help) echo "Usage: $0 prepare {math|hypospace} [--output DIR] [--workspace DIR]" ;;
            *) echo "Usage: $0 prepare {math|hypospace}" >&2; exit 2 ;;
        esac ;;
    download) shift; exec "$python" -m src.reasoning.utils.download "$@" ;;
    convert|export|train) exec "$python" -m src.reasoning.train "$@" ;;
    evaluate) shift; exec "$python" -m src.reasoning.tasks.math.evaluation "$@" ;;
    divergence) shift; exec "$python" -m src.reasoning.tasks.math.divergence "$@" ;;
    ""|-h|--help)
        cat <<'HELP'
Usage: scripts/run-reasoning.sh COMMAND [OPTIONS]

  setup                     Initialize the Megatron Bridge submodule
  download REPOSITORY       Download a Hugging Face model, for example Qwen/Qwen3-4B
  prepare math|hypospace    Prepare training and evaluation data
  convert                   Convert the base model to Megatron format
  train                     Train βBPO on math or HypoSpace
  export                    Export a trained checkpoint to Hugging Face format
  evaluate                  Evaluate AIME 2025, AIME 2026 and BeyondAIME
  divergence                Score the saved math samples against the base model

Data, models and runs default to data/, models/ and runs/ in the repository.
Use --workspace DIR on any command, or set BETABPO_WORKSPACE, to keep them
elsewhere. Explicit paths such as --model-path, --data-dir and --output win.

Use --model NAME with a full model name such as Qwen3-4B, or --model-path DIR
for a local Hugging Face checkpoint. For conversion and training, supply a
Slime model definition with --model-script FILE or --model-args "${MODEL_ARGS[@]}".
Use --slime-dir DIR on convert, train and export for a compatible checkout
with custom providers. Arguments after -- go to Slime or the local SGLang server.
Place --print-plan before --model-args or -- to preview a launch without
running it. A preview still sources the selected model script.
Override the paper defaults with --gpus, --tp, --max-response-len, --lr and the
batch options in train --help. HypoSpace evaluation runs during training.
HELP
        ;;
    *) echo "Unknown command: $1. Use --help for commands." >&2; exit 2 ;;
esac
