# Reasoning: math

The math experiments of Section 5.2 and Appendix C.2: Qwen2.5-Math-1.5B,
Qwen3-4B and Qwen3-8B trained with βBPO or GRPO on MATH and DAPO-Math-17k, and evaluated with
pass@k on AIME 2025, AIME 2026 and BeyondAIME. The
[top-level README](../../../../README.md#reasoning-math) lists the commands for each
figure and table. Options, methods and deployment are in the
[reasoning guide](../../README.md).

## Data

```bash
scripts/run-reasoning.sh prepare math
```

[dataset.py](dataset.py) downloads pinned revisions of the datasets and
writes them to `WORKSPACE/data/math`. It needs network access.

| Use | Datasets |
| --- | --- |
| Training, chosen with `--train-set math` or `--train-set dapo` | MATH, DAPO-Math-17k |
| Evaluation | AIME 2025, AIME 2026, BeyondAIME |

## Training

`train --task math` samples 8 responses per prompt at temperature 1 with
learning rate $10^{-6}$. Responses have up to 3072 tokens, or 8192 for Qwen3-8B.
`--seed` sets the βBPO projection seed and names the run; Slime keeps its
own seeds.

## Grader

The [grader](grader.py) extracts the final answer (the last `\boxed{}` when
present) and compares it with the label numerically and symbolically.

## Evaluation

[evaluation.py](evaluation.py), run by `evaluate`, starts an SGLang server
with tensor parallelism 2 (`--tp 1` for one GPU), or uses `--server-url` with
an existing server. It draws 1024 responses per question (512 for Qwen3-8B,
or `--samples N`), grades them and stores them per question, so an
interrupted evaluation resumes. `summary.json` reports the average over
benchmarks with equal weight and, for $k = 1, 2, 4, \dots$, the unbiased
estimate

$$
\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}},
$$

averaged over questions, where $c$ of the $n$ responses are correct. Options after `--` go to the
SGLang server. Use `--trust-remote-code` only for checkpoints whose code you
trust.

## Divergences

[divergence.py](divergence.py), run by `divergence`, loads the evaluated policy
and the base model, recomputes both next-token distributions over the full
vocabulary on 5 saved responses per question, and averages the token-level
KL, $D_{1.5}$ and $D_2$ divergences over tokens, responses, questions and
benchmarks. Add `--device-map auto` to spread large models over GPUs.
