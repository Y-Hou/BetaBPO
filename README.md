# Diversity-Preserving RLVR via Information Projection

Code for β-Bregman Policy Optimization (βBPO), from the paper
(ICLR 2027) by Yunlong Hou, Xintian Pan, Fengzhuo Zhang, Jiachun Pan,
Zhichao Hou, Dirk Bergemann and Zhuoran Yang. Section, figure and table
numbers below refer to the arXiv version.

The repository has two parts with separate trainers. Reasoning covers two
tasks, math and HypoSpace, which share one trainer built on [Slime](slime)
(Megatron-LM, SGLang, Ray).

| Experiment | Paper | What it trains | Hardware | Guide |
| --- | --- | --- | --- | --- |
| [HyperGrid](src/hypergrid) | Section 5.1 | A two-layer Transformer on an $8 \times 8$ grid, evaluated exactly | CPU | [src/hypergrid/README.md](src/hypergrid/README.md) |
| [Reasoning / Math](src/reasoning/tasks/math) | Section 5.2 | Qwen2.5-Math-1.5B, Qwen3-4B and Qwen3-8B on MATH and DAPO-Math-17k, evaluated on AIME 2025, AIME 2026 and BeyondAIME | NVIDIA GPUs | [tasks/math/README.md](src/reasoning/tasks/math/README.md) |
| [Reasoning / HypoSpace](src/reasoning/tasks/hypospace) | Appendix C.3 | Qwen3-4B on the HypoSpace benchmark | NVIDIA GPUs | [tasks/hypospace/README.md](src/reasoning/tasks/hypospace/README.md) |

The reasoning part trains with βBPO or GRPO
([src/reasoning/methods](src/reasoning/methods)). HyperGrid
implements βBPO and the methods it is compared with
([src/hypergrid/methods](src/hypergrid/methods)). The
[reasoning guide](src/reasoning/README.md) covers the options, methods and
deployment that math and HypoSpace share.

## Set up

### Docker (recommended)

Clone with submodules so that the bundled Megatron Bridge is available, then
build the image from the [Dockerfile](Dockerfile). It extends Slime's
`slimerl/slime:v0.2.4` image with the [task dependencies](requirements.txt).

```bash
git clone --recurse-submodules https://github.com/Y-Hou/BetaBPO.git
cd BetaBPO
docker build -t betabpo .
docker run --rm -it --gpus all --ipc=host --shm-size=16g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$PWD":/workspace betabpo
```

The repository is mounted at `/workspace`, which is also the working
directory. Run all commands below from there. For an existing clone without
submodules, run `scripts/run-reasoning.sh setup` once.

### Apptainer (optional)

On clusters without Docker, [apptainer.def](apptainer.def) builds the same
environment.

```bash
scripts/run-reasoning.sh setup
apptainer build betabpo.sif apptainer.def
apptainer exec --nv --bind "$PWD" betabpo.sif bash
```

### Python only, for HyperGrid

HyperGrid needs only NumPy and PyTorch on CPU.

```bash
python3 -m pip install numpy torch
```

## Choose where files go

Data, model weights and results go under one workspace. By default this is
the repository itself:

| Directory | Contents | Created by |
| --- | --- | --- |
| `data/math`, `data/hypospace` | Training and test data | `prepare` |
| `models/hf/NAME` | Hugging Face checkpoints | `download` |
| `models/megatron/NAME` | Converted Megatron checkpoints | `convert` |
| `runs/reasoning/RUN` | Training runs, with `checkpoints/`, `hf/` and `eval/` | `train`, `export`, `evaluate` |
| `runs/eval/NAME` | Evaluations of base models | `evaluate` |
| `runs/hypergrid/NAME` | HyperGrid runs | `run-hypergrid.sh` |

To keep large files elsewhere, set `BETABPO_WORKSPACE` or pass
`--workspace DIR` to any command. Explicit paths such as `--model-path`,
`--checkpoint`, `--data-dir` and `--output` take precedence. With Docker,
mount the storage and pass the variable:

```bash
docker run --rm -it --gpus all --ipc=host --shm-size=16g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$PWD":/workspace -v /path/to/storage:/storage \
    -e BETABPO_WORKSPACE=/storage betabpo
```

With Apptainer, bind the storage (`--bind "$PWD",/path/to/storage`) and
export `BETABPO_WORKSPACE=/path/to/storage` inside the container.

## Reproduce the experiments

| Result | Command | Details |
| --- | --- | --- |
| HyperGrid learning curves, Figures 2–3 | `scripts/run-hypergrid.sh single-task --experiment learning-curves` | [HyperGrid](#hypergrid) |
| Single-task HyperGrid comparison, Table 2, Figures 6–7 | `scripts/run-hypergrid.sh single-task` | [HyperGrid](#hypergrid) |
| Two-task HyperGrid comparison, Table 3, Figures 8–9 | `scripts/run-hypergrid.sh two-task` | [HyperGrid](#hypergrid) |
| Group-size ablation, Table 4, Figure 10 | `scripts/run-hypergrid.sh single-task --experiment group-size` | [HyperGrid](#hypergrid) |
| βBPO and GRPO pass@k and KL on math, Figures 4–5 and 11 | `train --task math --method beta-bpo` or `grpo`, then `export`, `evaluate`, `divergence` | [Math](#reasoning-math) |
| βBPO with MaxRL, Table 1 | `train --task math --maxrl-prompt-weighting` | [Math](#reasoning-math) |
| $\beta$ ablation and β-Bregman divergences, Figures 12–13 | `train --task math --beta 1`, `1.5` or `2` | [Math](#reasoning-math) |
| βBPO and GRPO with an entropy regularizer, Figure 14 | `train --task math --entropy-coef 0.001` | [Math](#reasoning-math) |
| βBPO and GRPO on HypoSpace, Table 5 | `train --task hypospace --method beta-bpo` or `grpo` | [HypoSpace](#reasoning-hypospace) |

`train`, `export`, `evaluate` and `divergence` are subcommands of
[scripts/run-reasoning.sh](scripts/run-reasoning.sh). Add `--print-plan` to
`download`, `convert`, `train`, `export` or `evaluate` to see what would run
without starting it, and `--help` for every option.

### HyperGrid

Each command runs SFT and then RL for every method and seed, and writes to
`runs/hypergrid/NAME`. Add `--slurm` to submit the jobs as Slurm arrays
instead of running them in sequence.

```bash
scripts/run-hypergrid.sh single-task
python3 -m src.hypergrid.summary runs/hypergrid/single-task

scripts/run-hypergrid.sh two-task
python3 -m src.hypergrid.summary runs/hypergrid/two-task

scripts/run-hypergrid.sh single-task --experiment learning-curves
scripts/run-hypergrid.sh single-task --experiment group-size
python3 -m src.hypergrid.summary runs/hypergrid/single-task-group-size --target 2.59
```

The summary reports the mean and standard deviation over seeds of the
expected reward, the KL divergence of the terminal distribution from the
SFT policy, and the number of peaks whose final probability is at least
0.05, as in Tables 2 and 3. For the group-size ablation, `--target 2.59`
reports the KL divergence when the expected reward reaches 2.59, as in
Table 4.

### Reasoning: math

The math experiments (Section 5.2) train Qwen2.5-Math-1.5B, Qwen3-4B and
Qwen3-8B on MATH and DAPO-Math-17k and evaluate pass@k on AIME 2025, AIME 2026 and
BeyondAIME. Training samples 8 responses per prompt at temperature 1, with
learning rate $10^{-6}$ and no KL or entropy term.

| Model | Generation length | Pass@k up to |
| --- | ---: | ---: |
| Qwen2.5-Math-1.5B | 3072 | 1024 |
| Qwen3-4B | 3072 | 1024 |
| Qwen3-8B | 8192 | 512 |

```bash
scripts/run-reasoning.sh download Qwen/Qwen3-4B
scripts/run-reasoning.sh convert --model Qwen3-4B
scripts/run-reasoning.sh prepare math
scripts/run-reasoning.sh train --task math --method beta-bpo --model Qwen3-4B
```

Use `--method grpo` for GRPO, and replace `--model` with `Qwen2.5-Math-1.5B` or
`Qwen3-8B` for the other models. `--train-set math` or `--train-set dapo` selects the training data.
For the ablations:

- **Table 1:** `--method beta-bpo --maxrl-prompt-weighting`, which scales
  each prompt group by MaxRL's $N/K$ factor. Evaluate with `--datasets aime25`.
- **Figures 12–13:** `--method beta-bpo --beta 1`, `--beta 1.5` or `--beta 2`.
- **Figure 14:** `--entropy-coef 0.001` with each method on Qwen3-4B.
  Evaluate with `--samples 256`.

Export the last checkpoint of a run to Hugging Face format, sample the
benchmarks with SGLang and score the token-level divergences from the base
model. Set `run` to the directory that `train` wrote under
`runs/reasoning`, and pass `--model` with the base model's name so that its
evaluation defaults apply.

```bash
run=runs/reasoning/RUN
iter=$(basename "$(ls -d "$run"/checkpoints/iter_* | sort | tail -1)")
scripts/run-reasoning.sh export --model Qwen3-4B --checkpoint "$run/checkpoints/$iter"
scripts/run-reasoning.sh evaluate --model Qwen3-4B --model-path "$run/hf/$iter"
scripts/run-reasoning.sh divergence "$run/eval/$iter" --base-model Qwen3-4B
```

`evaluate` writes `metrics.json` per benchmark and `summary.json` with
pass@k for $k = 1, 2, 4, \dots$ up to the number of samples, plus the average
over the three benchmarks. `divergence` writes `divergence.json` with the
token-level KL divergence and the β-Bregman divergences for $\beta = 1.5$ and $\beta = 2$
from the trained policy to the base policy, computed on 5 responses per
question (Figures 5 and 13). To evaluate a base model, use
`evaluate --model Qwen3-4B`. The
[math guide](src/reasoning/tasks/math/README.md) describes the data, grader and
metrics.

### Reasoning: HypoSpace

HypoSpace (Appendix C.3) has 139 training and 139 test questions over three
tasks: 50 causal inference, 50 3D reconstruction and 39 Boolean
interaction. Qwen3-4B trains for two epochs with a binary reward, learning
rate $10^{-6}$ and batches of 8 prompts with 16 responses each. Each test question is
evaluated with 64 responses.

```bash
scripts/run-reasoning.sh download Qwen/Qwen3-4B
scripts/run-reasoning.sh convert --model Qwen3-4B --gpus 1
scripts/run-reasoning.sh prepare hypospace

for method in beta-bpo grpo; do
    for seed in 42 43 44; do
        scripts/run-reasoning.sh train --task hypospace --method "$method" --model Qwen3-4B --seed "$seed"
    done
done
```

`prepare hypospace` generates the questions with a pinned revision of the
[HypoSpace benchmark](https://github.com/CTT-Pavilion/_HypoSpace). Each run
writes `eval.jsonl` with accuracy (pass@1) and coverage (the fraction of a
question's valid answers that appear among its 64 responses), averaged over
the 139 test questions. Table 5 reports the mean and standard deviation over
three seeds. Pass the three runs of one method:

```bash
python3 -m src.reasoning.tasks.hypospace.evaluation runs/reasoning/Qwen3-4B-hypospace-train-beta-bpo-2-s{42,43,44}
python3 -m src.reasoning.tasks.hypospace.evaluation runs/reasoning/Qwen3-4B-hypospace-train-grpo-s{42,43,44}
```

The [HypoSpace guide](src/reasoning/tasks/hypospace/README.md) describes the
data, verifier and metrics.

## Methods

| Method | Paper | Implementation |
| --- | --- | --- |
| βBPO | Algorithms 2–3 | [Reasoning](src/reasoning/methods/beta_bpo), [HyperGrid](src/hypergrid/methods/beta_bpo) |
| GRPO | Section 3 | [Reasoning](src/reasoning/methods/grpo), [HyperGrid](src/hypergrid/methods/grpo) |
| IPS-GRPO | Sinha et al. (2026) | [HyperGrid](src/hypergrid/methods/ips_grpo) |
| MaxRL | Tajwar et al. (2026) | [HyperGrid](src/hypergrid/methods/maxrl) |
| RepExp | Tuyls et al. (2026) | [HyperGrid](src/hypergrid/methods/rep_exp) |
| IAC-GRPO | Fan et al. (2026) | [HyperGrid](src/hypergrid/methods/iac_grpo) |

βBPO follows Algorithm 3. For the $G$ responses to one prompt, with features
$h_i$ and rewards $r_i$, it computes the leverage scores and normalizes them
to mean one:

$$
\Sigma = \lambda I + \sum_{j=1}^{G} h_j h_j^\top, \qquad
\ell_i = h_i^\top \Sigma^{-1} h_i, \qquad
\bar\zeta_i = \frac{\ell_i}{\frac{1}{G} \sum_{j=1}^{G} \ell_j}.
$$

It then forms the weighted baseline $b$, the advantage $A_i$ and the
correction $\mu$, which give the coefficient $c_i$ of each response:

$$
b = \frac{\sum_j \bar\zeta_j^{\beta-1} r_j}{\sum_j \bar\zeta_j^{\beta-1}}, \qquad
A_i = r_i - b, \qquad
\mu = \frac{\sum_j \bar\zeta_j^{\beta} A_j}{\sum_j \bar\zeta_j}, \qquad
c_i = \bar\zeta_i \left( \bar\zeta_i^{\beta-1} A_i - \mu \right).
$$

The clipped surrogate is summed over response tokens and averaged over
responses (Algorithm 2). On reasoning tasks, $h_i$ is a random projection of
the response's last-layer hidden states, averaged over its tokens. The
[reasoning guide](src/reasoning/README.md#methods) describes the hooks
that implement it.

## Use other models

The reasoning launcher works with other models that Slime supports. It
takes the Megatron architecture from a matching
[Slime model script](slime/scripts/models) (for example `--model
Llama-3.1-8B-Instruct`), from `--model-script FILE` or `--model-args`, or
infers it from `config.json` for dense Llama, Qwen2 and Qwen3 decoders.
Give a local checkpoint with `--model-path DIR`, or fetch one with
`download ORG/NAME`, which keeps only the files the model needs to run
(`--all-files` keeps everything). Use `--slime-dir DIR` for a
Slime checkout with custom model providers. Defaults that depend on the
model name, such as the training set and GPU count, fall back to the
Qwen3-4B values; override them with `--train-set`, `--gpus`, `--tp` and
`--max-response-len`. See [Slime model definitions](src/reasoning/README.md#slime-model-definitions).

## Tests

The CPU tests cover the paper configurations, the method formulas, both
task verifiers, the launch plans and short HyperGrid runs. They need no
model weights.

```bash
python3 -m pip install -r requirements.txt pytest
python3 -m pytest -q tests
```

## Acknowledgements

Training uses [Slime](https://github.com/THUDM/slime) (Apache License 2.0),
included in [slime/](slime). The HypoSpace prompts and verifiers are adapted
from [HypoSpace](https://github.com/CTT-Pavilion/_HypoSpace) under the
[MIT license](src/reasoning/tasks/hypospace/NOTICE).
