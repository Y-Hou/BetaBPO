# Reasoning

The reasoning experiments train with βBPO or GRPO on two tasks:

| Task | Paper | Training data | Evaluation | Guide |
| --- | --- | --- | --- | --- |
| [Math](tasks/math) | Section 5.2 | MATH, DAPO-Math-17k | Pass@k on AIME 2025, AIME 2026 and BeyondAIME | [tasks/math/README.md](tasks/math/README.md) |
| [HypoSpace](tasks/hypospace) | Appendix C.3 | 139 HypoSpace questions | Accuracy and coverage on 139 test questions | [tasks/hypospace/README.md](tasks/hypospace/README.md) |

Both use one [trainer](train.py) built on the repository's
[Slime](../../slime) tree. Each [method](methods) has its own directory
with its Slime options and hooks. The [top-level README](../../README.md)
lists the commands for each experiment. This guide is the reference for what
the two tasks share: options, methods and deployment.

## Commands

All commands go through [scripts/run-reasoning.sh](../../scripts/run-reasoning.sh)
and accept `--help`.

| Command | What it does |
| --- | --- |
| `setup` | Initialize the Megatron Bridge submodule |
| `download REPOSITORY` | Download a Hugging Face checkpoint to `WORKSPACE/models/hf/NAME`: configuration, tokenizer and weights, preferring safetensors. It skips ONNX, GGUF, TensorFlow and other exports, `original/` checkpoints and logs; `--all-files` fetches everything |
| `prepare math` or `prepare hypospace` | Write `WORKSPACE/data/math` or `WORKSPACE/data/hypospace` |
| `convert` | Convert `models/hf/NAME` to the Megatron checkpoint `models/megatron/NAME` |
| `train` | Train one method on one task and write `WORKSPACE/runs/reasoning/RUN` |
| `export` | Convert `RUN/checkpoints/iter_N` to the Hugging Face directory `RUN/hf/iter_N` |
| `evaluate` | Sample AIME 2025, AIME 2026 and BeyondAIME and write pass@k to `RUN/eval/iter_N` |
| `divergence` | Score the saved evaluation responses against the base model |

`WORKSPACE` is the repository unless `--workspace DIR` or
`BETABPO_WORKSPACE` says otherwise. Explicit `--model-path`, `--checkpoint`,
`--data-dir` and `--output` take precedence. Relative paths given on the
command line are read from the working directory. Add `--print-plan` to
`download`, `convert`, `train`, `export` or `evaluate` to print what would
run, with every setting, without starting it.

The default run name combines the model, task, training set, method, $\beta$ for
βBPO, `-maxrl` and `-entropy` when those options are set, and the seed, for
example `Qwen3-4B-hypospace-train-beta-bpo-2-s42` or `Qwen3-4B-hypospace-train-grpo-s42`.

## Training options

Every setting is a command-line option, and `--print-plan` shows the value
each one takes for a given task, model and method.

| Option | What it controls |
| --- | --- |
| `--model`, `--model-path` | Base model name (default `Qwen3-4B`), or its Hugging Face directory (default `WORKSPACE/models/hf/NAME`) |
| `--checkpoint` | Converted Megatron checkpoint to start from (default `WORKSPACE/models/megatron/NAME`) |
| `--task`, `--method` | `math` (default) or `hypospace`; `beta-bpo` (default) or `grpo` |
| `--train-set` | Math training set, `math` or `dapo` |
| `--seed` | Run seed, also the βBPO projection seed (default 42) |
| `--beta` | βBPO exponent $\beta$ |
| `--ridge` | Ridge $\lambda$ in $\Sigma = \lambda I + \sum_j h_j h_j^\top$ for βBPO; other values than the default add `-ridgeVALUE` to the run name |
| `--maxrl-prompt-weighting` | Scale each βBPO prompt group by $N/K$ (Table 1) |
| `--entropy-coef` | Entropy coefficient: 0 by default, 0.001 in Appendix C.2.3 |
| `--gpus` | GPUs per training node, also for `convert` (default 1 for HypoSpace; 8 for Qwen3-8B and 4 otherwise) |
| `--tp` | Megatron tensor parallelism (default 2 for Qwen3-8B math on an even GPU count, otherwise 1) |
| `--max-response-len` | Generated tokens per response; on math 3072, or 8192 for Qwen3-8B (Section 5.2) |
| `--lr`, `--rollout-temperature` | Learning rate and sampling temperature; $10^{-6}$ and 1 on math (Section 5.2), learning rate $10^{-6}$ on HypoSpace (Appendix C.3) |
| `--eps-clip` | Symmetric PPO clipping radius |
| `--weight-decay`, `--adam-beta1`, `--adam-beta2` | Adam settings |
| `--rollout-batch-size`, `--n-samples-per-prompt`, `--global-batch-size` | Prompts per rollout, responses per prompt and responses per optimizer step; 8, 16 and 128 on HypoSpace (Appendix C.3) and 8 responses per prompt on math (Section 5.2) |
| `--num-epoch`, `--num-rollout` | Training length; two epochs (34 rollouts) on HypoSpace |
| `--save-interval` | Rollouts between checkpoints |
| `--eval-interval`, `--n-samples-per-eval-prompt` | HypoSpace evaluation schedule, with 64 responses per question |
| `--max-tokens-per-gpu`, `--log-probs-chunk-size` | Training microbatch token budget and log-probability chunk size (9216 and 16) |
| `--rollout-num-gpus-per-engine`, `--sglang-mem-fraction-static` | SGLang engine size and memory share |
| `--pipeline-model-parallel-size`, `--context-parallel-size`, `--expert-model-parallel-size`, `--expert-tensor-parallel-size` | Other Megatron parallelism (default 1 each) |

The number of optimizer steps per rollout is the number of prompts times the
responses per prompt, divided by the global batch size, so choose values that give a whole number. For βBPO the global
batch size must be a multiple of the responses per prompt, so
that each optimizer step sees whole prompt groups. Arguments after `--` go
to Slime unchanged.

The task guides explain what `--seed` controls on [math](tasks/math/README.md#training)
and [HypoSpace](tasks/hypospace/README.md#training). Slime's deterministic
inference is off, so sampled responses differ between runs.

## Methods

`--method grpo` is Slime's own GRPO: the binary rewards are standardized
within each prompt, and the clipped surrogate is averaged over response
tokens. [methods/grpo](methods/grpo) only selects the verifier and the
logging hook.

`--method beta-bpo` adds these hooks:

| Step | Code |
| --- | --- |
| Binary reward and leverage scores | [reward_fn.py](methods/beta_bpo/reward_fn.py) |
| Coefficients of Algorithm 3 | [formula.py](methods/beta_bpo/formula.py), called by [reward_post_process.py](methods/beta_bpo/reward_post_process.py) |
| Clipped surrogate summed over response tokens (Algorithm 2) | [loss_reducer.py](methods/beta_bpo/loss_reducer.py) |

The leverage scores use representations from a
[frozen encoder](utils/encoder_server.py): a copy of the base model whose
last-layer hidden states are averaged over the response tokens (prompt and
padding excluded). The [client](utils/encoding.py) batches requests, and
[features.py](utils/features.py) applies a random projection drawn from the
run seed.

The βBPO coefficients are computed over the whole prompt group, using the
equations in the [top-level README](../../README.md#methods). With
`--maxrl-prompt-weighting` the coefficients of a prompt are multiplied by
$N/K$, the group size over the number of correct responses, or set to zero
when no response is correct ([maxrl_scaling.py](methods/beta_bpo/maxrl_scaling.py)).

For both methods, the binary reward comes from the task's verifier: the
[math grader](tasks/math/README.md#grader) or the
[HypoSpace verifier](tasks/hypospace/README.md#verifier).

## Slime model definitions

[Conversion and training](utils/models.py) take the Megatron architecture
from one of three sources:

1. A Slime model script whose name matches the model, ignoring case,
   hyphens and underscores, in [slime/scripts/models](../../slime/scripts/models)
   or [slime/slime/scripts/models](../../slime/slime/scripts/models). The
   dimensions, vocabulary, rotary settings and weight tying are then read
   from the checkpoint's `config.json`.
2. `--model-script FILE` or `--model-args ...` with your own definition,
   used as given. Put `--model-args` after all other launcher options.
3. Otherwise, `config.json` for dense Llama, Qwen2 and Qwen3 decoders. Other
   architectures need option 1 or 2.

Use the same source for `convert` and `train`. For a checkpoint directory
with a different name, combine `--model NAME` with `--model-path DIR`.

```bash
scripts/run-reasoning.sh convert --model-path models/hf/my-model --model-script my-model.sh --gpus 4
scripts/run-reasoning.sh train --model-path models/hf/my-model --model-script my-model.sh \
    --task math --method beta-bpo --gpus 4 --tp 2 --train-set dapo --max-response-len 4096
```

Model scripts are Bash files and are executed, also by `--print-plan`, so
use only trusted ones. For custom model providers or weight converters,
point `convert`, `train` and `export` at a compatible Slime checkout with
`--slime-dir DIR`. For an existing Megatron checkpoint, skip conversion and
pass `--checkpoint DIR` to `train`. A model also needs a chat template and a
Transformers implementation that returns final hidden states.

If the image's Transformers version cannot read a newer checkpoint, install
a newer one into a separate directory and add it to `PYTHONPATH` on every
node, for example:

```bash
python3 -m pip install --no-deps --target .deps/hf53 transformers==5.3.0 huggingface-hub==1.5.0
export PYTHONPATH="$PWD/.deps/hf53${PYTHONPATH:+:$PYTHONPATH}"
```

## GPUs and clusters

Conversion and training need CUDA. `CUDA_VISIBLE_DEVICES` selects the local
GPUs. By default the launcher starts a private Ray instance and, for βBPO, a
frozen encoder on the last training GPU. `--encoder-gpu`,
`--encoder-port` and `--encoder-batch-tokens` set its GPU, port and token
budget (2048 on HypoSpace, 32768 on math). If training stops with HTTP 503
from the encoder, lower `--encoder-batch-tokens` or give the encoder its own
GPU. `--encoder-gpu 4,5` spreads the encoder over two GPUs.

The launcher reads `nvidia-smi topo -m` to set `NCCL_NVLS_ENABLE`. Explicit
values of `NCCL_NVLS_ENABLE`, `MASTER_ADDR` and `MASTER_PORT` take
precedence.

For several nodes, start Ray with the same image, paths and environment on
every node, then run the training command once with `--ray-address auto`
(the default when `--actor-num-nodes` is above one), `--actor-num-nodes`
and `--gpus` per node. For βBPO, start one encoder that all rollout workers can
reach on a trusted network and pass its address:

```bash
python3 -m src.reasoning.utils.encoder_server --model models/hf/Qwen3-4B \
    --host "$ENCODER_IP" --port 30001 --device auto --max-batch-tokens 2048
scripts/run-reasoning.sh train ... --encoder-url "http://$ENCODER_IP:30001"
```

The encoder has no authentication. Keep its default loopback address for
single-node runs.

## Training logs

Training logs to Weights & Biases through Slime: online when
`WANDB_API_KEY` is set (or after `wandb login` with `WANDB_MODE=online`),
otherwise offline in the run directory. `--wandb-mode disabled` turns it
off. `--wandb-project`, `--wandb-group` and `--wandb-dir`, or the standard
`WANDB_PROJECT`, `WANDB_GROUP` and `WANDB_DIR` variables, override the
defaults: projects `beta-bpo-hypospace` and `beta-bpo-math`, the run name
as group and the run directory. The API key never appears in `plan.json`.

Training logs `rollout/accuracy`, the share of correct responses. βBPO also logs
leverage scores, advantages and coefficients under
`rollout/beta_bregman_v2/`. HypoSpace runs add
[evaluation metrics](tasks/hypospace/README.md#evaluation).

Each run directory contains the checkpoints and `plan.json` with the exact
Slime command, environment and encoder command.
