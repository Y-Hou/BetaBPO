# HyperGrid

The $8 \times 8$ grid in Section 5.1 has four peaks. A two-layer decoder-only
Transformer learns routes to the peaks from demonstrations. Each RL method
starts from the same SFT actor for a given seed. Exact enumeration gives the
terminal distribution, including the probability of leaving the grid.

## Tasks

| Setup | Prompt tokens | Peak coordinates |
| --- | --- | --- |
| [Single task](tasks/single_task) | 3 | A has (2, 2), (2, 5), (5, 2), (5, 5) |
| [Two tasks](tasks/two_task) | 3 and 5 | A as above, B has (1, 4), (3, 1), (4, 6), (6, 3) |

In the two-task setup, the prompt selects the reward function, and the two
tasks are mixed equally. SFT samples equal numbers of routes from A and B,
and each RL update averages one group from each prompt. MaxRL reweights
across prompts, so the paper evaluates it only on the two-task setup
(Appendix C.1.1). A single-task MaxRL run prints a warning.

## Baseline adaptations

All HyperGrid baselines use the same [policy loss](rl.py). They average the
clipped surrogate over the valid tokens in each trajectory, then average
over trajectories. βBPO sums over tokens before averaging over trajectories.

- [MaxRL](methods/maxrl/reward_post_process.py) keeps the paper's
  mean-reward advantage estimator. Algorithm 1 sums token scores across
  the trajectory. HyperGrid's per-trajectory average gives each token a
  weight proportional to $1/T$ for a trajectory of length $T$ at a fixed
  advantage.
- [RepExp](methods/rep_exp/reward_post_process.py) uses one sparse random
  projection throughout training, fixed by `projection_seed` for
  reproducibility. The paper redraws the projection at each optimization
  step. HyperGrid still centers the projected features and recomputes the
  covariance separately for each prompt group.

## Run

Use Python 3.10+ with NumPy and PyTorch.

Choose the [single-task comparison](tasks/single_task/comparison.json) for
one prompt and one reward function. This reproduces Table 2 and Figures 6–7.

```bash
scripts/run-hypergrid.sh single-task
python3 -m src.hypergrid.summary runs/hypergrid/single-task
```

Choose the [two-task comparison](tasks/two_task/comparison.json) for two
prompts with distinct rewards. This reproduces Table 3 and Figures 8–9.

```bash
scripts/run-hypergrid.sh two-task
python3 -m src.hypergrid.summary runs/hypergrid/two-task
```

Table 2 compares GRPO, RepExp, IAC-GRPO and βBPO over ten seeds, with
RepExp bonus $b = 0.01$ (Appendix C.1.1). Table 3 adds MaxRL. The
single-task configuration also trains IPS-GRPO.

### Additional single-task experiments

The [learning curves](tasks/single_task/learning_curves.json) in Figures 2–3
compare GRPO, IPS-GRPO and βBPO. The [group-size sweep](tasks/single_task/group_size.json)
in Table 4 and Figure 10 trains βBPO with group sizes $G = 2^k \cdot 1024$ for
$k = -7, \dots, 2$, scaling the learning rate by $\sqrt{G / 1024}$ for $G < 1024$
(Appendix C.1.2).

```bash
scripts/run-hypergrid.sh single-task --experiment learning-curves
scripts/run-hypergrid.sh single-task --experiment group-size
```

### Execution options

The launcher runs serially on one CPU by default and writes to
`WORKSPACE/runs/hypergrid/NAME`, where the workspace is the repository
unless `--workspace DIR` or `BETABPO_WORKSPACE` names another directory.
Pass a new output directory after the task name to choose the destination
yourself; a relative path is read from the working directory. To change model
settings, seeds or hyperparameters, copy one of the linked JSON files and pass
its path in place of the task name.

Each configuration lists its methods as `{"name": NAME, ...settings}` with
`grpo`, `ips-grpo`, `maxrl`, `iac-grpo` (`alpha`), `rep-exp` (`bonus`,
`ridge`, `sparse_dim`, `projection_seed`) or `beta-bpo` (`beta`, `ridge`).
All settings are required, and `prepare` rejects invalid ones before
creating the run directory.

Use `--slurm` to submit one SFT array followed by one RL array with an
`afterok` dependency. Slurm uses the site's default partition. Set
`SBATCH_PARTITION`, `TIME`, `MEM`, `CONCURRENCY` or `HYPERGRID_PYTHON` as needed.

Use `--prepare-only` to write the demonstrations and `plan.json` without
starting training or submitting jobs. These examples use separate directories
so they can coexist with the full runs above.

```bash
scripts/run-hypergrid.sh single-task runs/hypergrid/setup-single --prepare-only
scripts/run-hypergrid.sh two-task runs/hypergrid/setup-two --prepare-only
```

To train individual jobs from a prepared plan, use zero-based indices. Run
the SFT job for the corresponding seed before its RL jobs.

```bash
python3 -m src.hypergrid.train sft --root runs/hypergrid/setup-two --index 0
python3 -m src.hypergrid.train rl  --root runs/hypergrid/setup-two --index 0
```

## Implementation

- [utils/grid.py](utils/grid.py) defines RIGHT, UP and TERMINATE. Sampling uses all three
  logits. The reward follows Section 5.1 with $R_0 = 0.1$, $R_1 = 0.5$ and $R_2 = 2$:
  peaks pay 2.6, their horizontal and vertical neighbours 0.6 and other
  cells 0.1. A move off the grid ends the trajectory with reward 0. The
  longest trajectory has 15 actions.
- [utils/dataset.py](utils/dataset.py), [model.py](model.py) and [sft.py](sft.py) build and
  train the initial policy. [utils/inference.py](utils/inference.py) samples, scores and
  extracts trajectory features with the frozen SFT actor.
- [methods](methods) contains a directory per method. Each method's
  `reward_post_process.py` supplies the coefficients used by [rl.py](rl.py).
- [evaluation.py](evaluation.py) enumerates every trajectory. The comparison
  uses terminal KL from the SFT actor in nats, over 64 cells and one invalid
  bucket. Trajectory KL is saved separately.

## Results

`plan.json` lists every SFT and RL job. Each `sft/seed_*` and `rl/task_*`
directory contains settings, progress, a training trace, a final checkpoint
and one pair of files per evaluation. `eval_STEP.json` gives expected
reward, probability by reward level, individual peak probabilities and RL
divergences. `terminal_STEP.npz` stores the distribution for each task in
cell order `x * H + y`, followed by the invalid bucket.

The summary reports the mean and sample standard deviation over seeds.
For a single seed the standard deviation is undefined and appears as `null`.
It counts peaks with probability at least 0.05 per task and adds these counts
over tasks. For the group-size ablation, `--target 2.59` selects the first
saved update at which the **mean across seeds** reaches 2.59, the reward
level of Table 4. If no evaluation reaches that threshold, the summary
returns the last update with `target_reached: false`.

```bash
python3 -m src.hypergrid.summary runs/hypergrid/single-task-group-size --target 2.59
```
