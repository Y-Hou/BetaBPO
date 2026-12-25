#!/usr/bin/env bash
# Run the SFT and RL stages locally, or submit one Slurm array per stage.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: scripts/run-hypergrid.sh {single-task|two-task|CONFIG.json} [RUN_DIR] [OPTIONS]

  single-task   One prompt and one reward function
  two-task      Two prompts with distinct reward functions, including MaxRL

Both commands run SFT and RL locally for five methods and ten seeds.
  --experiment comparison       Run the five-method comparison (default)
  --experiment learning-curves  Single task, seed 33, evaluate every update
  --experiment group-size       Single task, sweep βBPO group sizes from 8 to 4096
  --prepare-only                Write demonstrations and plan.json without training
  --slurm                       Submit SFT and dependent RL arrays
  --workspace DIR               Root for the default run directory (default: $BETABPO_WORKSPACE,
                                otherwise the repository)

Use a new RUN_DIR or let the launcher choose WORKSPACE/runs/hypergrid/NAME.
HELP
}
mode=local
experiment=comparison
workspace="${BETABPO_WORKSPACE:-}"
args=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --slurm|--prepare-only)
            if [[ $mode != local ]]; then usage >&2; exit 2; fi
            mode="${1#--}" ;;
        --experiment) experiment="${2:?Choose comparison, learning-curves or group-size}"; shift ;;
        --workspace) workspace="${2:?Give a directory}"; shift ;;
        -*) usage >&2; exit 2 ;;
        *) args+=("$1") ;;
    esac
    shift
done
set -- "${args[@]}"
if (( $# < 1 || $# > 2 )); then usage >&2; exit 2; fi

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HYPERGRID_PYTHON="${HYPERGRID_PYTHON:-python3}"
name=$(basename "$1" .json)
case "$1/$experiment" in
    single-task/comparison|two-task/comparison|single-task/learning-curves|single-task/group-size)
        config="$repo/src/hypergrid/tasks/${1//-/_}/${experiment//-/_}.json"
        if [[ $experiment != comparison ]]; then name="$name-$experiment"; fi ;;
    *.json/comparison) config="$1" ;;
    *) usage >&2; exit 2 ;;
esac
export HYPERGRID_ROOT="${2:-${workspace:-$repo}/runs/hypergrid/$name}"
if [[ $mode == slurm ]]; then
    command -v sbatch >/dev/null || { echo "Slurm requires sbatch" >&2; exit 1; }
fi

train=("$HYPERGRID_PYTHON" -m src.hypergrid.train)
if [[ $mode == local ]]; then
    exec "${train[@]}" run --config "$config" --root "$HYPERGRID_ROOT"
fi
"${train[@]}" prepare --config "$config" --root "$HYPERGRID_ROOT"
if [[ $mode == prepare-only ]]; then
    echo "Prepared demonstrations and $HYPERGRID_ROOT/plan.json. No training started."
    exit 0
fi
mkdir -p "$HYPERGRID_ROOT/logs"

submit_stage() {
    export HYPERGRID_STAGE="$1"
    shift
    local count job
    count="$("$HYPERGRID_PYTHON" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))[sys.argv[2]]))' \
        "$HYPERGRID_ROOT/plan.json" "${HYPERGRID_STAGE}_tasks")"
    # Expand the exported variables on the worker.
    # shellcheck disable=SC2016
    job="$(sbatch --parsable --job-name="hg-$HYPERGRID_STAGE" --export=ALL \
        --cpus-per-task=1 --mem="${MEM:-8G}" --time="${TIME:-03:00:00}" \
        --output="$HYPERGRID_ROOT/logs/${HYPERGRID_STAGE}_%A_%a.out" \
        --array="0-$((count-1))%${CONCURRENCY:-120}" "$@" \
        --wrap='exec "$HYPERGRID_PYTHON" -m src.hypergrid.train "$HYPERGRID_STAGE" --root "$HYPERGRID_ROOT"')"
    echo "${job%%;*}"
}

sft_job="$(submit_stage sft)"
rl_job="$(submit_stage rl --dependency="afterok:$sft_job")"
echo "Submitted SFT array $sft_job and RL array $rl_job"
