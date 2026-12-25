# Reasoning: HypoSpace

The HypoSpace experiment of Appendix C.3 (Table 5): Qwen3-4B trained with βBPO or GRPO on
[HypoSpace](https://github.com/CTT-Pavilion/_HypoSpace), a benchmark whose
questions have several valid hypotheses, and evaluated on accuracy and
coverage. The [top-level README](../../../../README.md#reasoning-hypospace) lists the
commands. Options, methods and deployment are in the
[reasoning guide](../../README.md).

## Data

```bash
scripts/run-reasoning.sh prepare hypospace
```

[dataset.py](dataset.py) runs the generators of a pinned
[HypoSpace revision](https://github.com/CTT-Pavilion/_HypoSpace/tree/c69e9318577b34b5b896996571aefd4ba6053f58)
and writes the questions to `WORKSPACE/data/hypospace`. It needs network
access.

| Domain | Training questions | Test questions |
| --- | ---: | ---: |
| Causal inference | 50 | 50 |
| 3D reconstruction | 50 | 50 |
| Boolean interaction | 39 | 39 |
| Total | 139 | 139 |

## Training

`train --task hypospace` runs two epochs (34 rollouts) of 8 prompts with
16 responses each, at learning rate $10^{-6}$. `--seed` sets the βBPO projection seed
and, when it is not 42, Slime's model and rollout seeds.

## Verifier

The [verifier](verifier.py) accepts a response when its parsed hypothesis is
in the question's admissible set.

## Evaluation

Evaluation runs inside training, before the first update and every
`--eval-interval` rollouts, with 64 responses per test question. The run
directory holds:

| File | Contents |
| --- | --- |
| `eval.jsonl` | Accuracy (pass@1) and coverage (distinct valid answers found over all valid answers), per domain and over all 139 questions |
| `eval_diag.jsonl` | Text diagnostics |
| `eval_samples/` | The first two responses per question |

Weights & Biases shows the means over all questions as `eval/accuracy` and
`eval/coverage`, with per-domain coverage curves and the text diagnostics.

`python3 -m src.reasoning.tasks.hypospace.evaluation RUN RUN RUN` reports
the mean and sample standard deviation over three seeds.

## Credits

The prompts and verifiers are adapted from HypoSpace under the
[MIT license](NOTICE).
