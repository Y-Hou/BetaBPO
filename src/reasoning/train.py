"""Run the reasoning experiments with Slime and Megatron."""

import argparse
import json
import os
import runpy
import subprocess
import sys
from contextlib import ExitStack
from math import isfinite
from pathlib import Path

from .methods import METHODS
from .tasks import TASKS, hypospace, math
from .utils.models import full_model_name, model_arguments, resolve_model
from .utils.runtime import (
    SLIME,
    local_server,
    nccl_nvls_enable,
    add_workspace_option,
    parse_launcher_args,
    positive_int,
    workspace,
)

# Default βBPO ridge λ in Σ = λI + Σ h hᵀ.
RIDGE = 0.1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("convert", "export", "train"):
        cmd = commands.add_parser(name, epilog="Pass extra arguments to Slime after --.")
        cmd.add_argument("--slime-dir", type=Path, default=SLIME, metavar="DIR",
                         help="Use a compatible Slime checkout with your model's providers and converters")
        cmd.add_argument("--model", type=full_model_name, help="Full model name or Hugging Face ID (default Qwen3-4B)")
        cmd.add_argument("--model-path", type=Path, help="Base Hugging Face directory")
        cmd.add_argument("--checkpoint", type=Path,
                         help="Megatron directory: the convert output and train input (default WORKSPACE/models/megatron/NAME), "
                              "or the iter_* directory to export")
        add_workspace_option(cmd)
        cmd.add_argument("--print-plan", action="store_true", help="Print the launch plan as JSON and exit without running it")
        if name != "export":
            model = cmd.add_mutually_exclusive_group()
            model.add_argument("--model-script", type=Path, metavar="FILE",
                               help="Source a trusted Slime Bash script defining MODEL_ARGS")
            model.add_argument("--model-args", nargs=argparse.REMAINDER,
                               help="Use a Slime MODEL_ARGS array. Put this after all launcher options.")
            cmd.add_argument("--gpus", type=positive_int, help="GPUs per training node or GPUs for conversion")
        if name == "train":
            cmd.add_argument("--output", type=Path, help="New run directory (default WORKSPACE/runs/reasoning/RUN_NAME)")
        elif name == "export":
            cmd.add_argument("--output", type=Path,
                             help="Hugging Face directory (default RUN/hf/iter_N for RUN/checkpoints/iter_N)")
    train = commands.choices["train"]
    train.description = "Override the experiment defaults here. Use --print-plan to inspect the resolved Slime arguments."
    cmd = train.add_argument_group("Task and method")
    cmd.add_argument("--method", choices=METHODS, default="beta-bpo", help="Training method (default %(default)s)")
    cmd.add_argument("--task", choices=TASKS, default="math")
    cmd.add_argument("--train-set", choices=["math", "dapo"], help="Math training split")
    cmd.add_argument("--data-dir", type=Path, help="Prepared data (default WORKSPACE/data/TASK)")
    cmd.add_argument("--seed", type=int, default=42)
    cmd.add_argument("--beta", type=float, help="βBPO exponent β (default 2 for HypoSpace, 1 for Qwen3-8B or with "
                     "--maxrl-prompt-weighting, 1.5 otherwise)")
    cmd.add_argument("--ridge", type=float, help="βBPO ridge λ in Σ = λI + Σ h hᵀ (default 0.1)")
    cmd.add_argument("--maxrl-prompt-weighting", action="store_true",
                     help="Scale each βBPO prompt group by MaxRL's N/K factor (Table 1)")
    cmd.add_argument("--entropy-coef", type=float, default=0.0,
                     help="Entropy bonus coefficient (default 0; Appendix C.2.3 uses 0.001)")

    cmd = train.add_argument_group("Parallelism and memory")
    cmd.add_argument("--actor-num-nodes", type=positive_int, default=1,
                     help="Slime training nodes. Multiple nodes use an existing Ray cluster.")
    cmd.add_argument("--ray-address", help="Connect to an existing Ray cluster, for example auto or HOST:PORT")
    cmd.add_argument("--tp", type=positive_int, help="Megatron tensor parallel size")
    cmd.add_argument("--pipeline-model-parallel-size", type=positive_int, default=1)
    cmd.add_argument("--context-parallel-size", type=positive_int, default=1)
    cmd.add_argument("--expert-model-parallel-size", type=positive_int, default=1)
    cmd.add_argument("--expert-tensor-parallel-size", type=positive_int, default=1)
    cmd.add_argument("--max-tokens-per-gpu", type=positive_int, default=9216,
                     help="Token budget per training microbatch on each GPU (default %(default)s)")
    cmd.add_argument("--rollout-num-gpus-per-engine", type=positive_int, default=1, help="GPUs per SGLang rollout engine")
    cmd.add_argument("--sglang-mem-fraction-static", type=float,
                     help="Fraction of GPU memory reserved for SGLang weights and KV cache")
    cmd.add_argument("--log-probs-chunk-size", type=positive_int, default=16)

    cmd = train.add_argument_group("Optimizer and clipping")
    cmd.add_argument("--lr", type=float, default=1e-6, help="Learning rate (default 1e-6)")
    cmd.add_argument("--weight-decay", type=float, default=0.1, help="Weight decay (default %(default)s)")
    cmd.add_argument("--adam-beta1", type=float, default=0.9, help="Adam β1 (default %(default)s)")
    cmd.add_argument("--adam-beta2", type=float, default=0.98, help="Adam β2 (default %(default)s)")
    cmd.add_argument("--eps-clip", type=float, default=0.2, help="Symmetric PPO clipping radius (default 0.2)")

    cmd = train.add_argument_group("Rollouts and training schedule")
    cmd.add_argument("--max-response-len", type=positive_int,
                     help="Generated tokens per response, including HypoSpace evaluation")
    cmd.add_argument("--rollout-temperature", type=float, default=1, help="Training sampling temperature")
    cmd.add_argument("--rollout-batch-size", type=positive_int, help="Prompts per rollout")
    cmd.add_argument("--n-samples-per-prompt", type=positive_int, help="Training responses per prompt")
    cmd.add_argument("--global-batch-size", type=positive_int, help="Responses per optimizer step")
    duration = cmd.add_mutually_exclusive_group()
    duration.add_argument("--num-epoch", type=positive_int, help="Math training epochs (default 1)")
    duration.add_argument("--num-rollout", type=positive_int, help="Total rollout count, overriding the epoch schedule")
    cmd.add_argument("--save-interval", type=positive_int, help="Rollouts between checkpoints")
    cmd.add_argument("--eval-interval", type=positive_int, help="HypoSpace evaluation interval in rollouts")
    cmd.add_argument("--n-samples-per-eval-prompt", type=positive_int, help="HypoSpace draws per test prompt")

    cmd = train.add_argument_group("Frozen encoder")
    placement = cmd.add_mutually_exclusive_group()
    placement.add_argument("--encoder-gpu", help="GPU ID or comma-separated IDs (default: last training GPU)")
    placement.add_argument("--encoder-url", help="Use a running encoder reachable from all rollout workers")
    cmd.add_argument("--encoder-port", type=int, default=30001)
    cmd.add_argument("--encoder-batch-tokens", type=positive_int,
                     help="Tokens the frozen encoder processes together (default 2048 for HypoSpace, 32768 for math)")

    cmd = train.add_argument_group("Weights & Biases")
    cmd.add_argument("--wandb-mode", choices=["online", "offline", "disabled"],
                     default=os.getenv("WANDB_MODE"), help="Use WANDB_MODE, or log locally without an API key")
    cmd.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT"))
    cmd.add_argument("--wandb-group", default=os.getenv("WANDB_GROUP"))
    cmd.add_argument("--wandb-dir", type=Path, default=os.getenv("WANDB_DIR"))

    args = parse_launcher_args(parser, argv)
    if getattr(args, "model_args", None) == []:
        parser.error("--model-args requires a Slime MODEL_ARGS array")
    if getattr(args, "model_script", None) and not (args.model or args.model_path):
        args.model = args.model_script.stem

    args.slime_dir = args.slime_dir.resolve()
    root = workspace(args)
    args.model, args.model_path = resolve_model(args.model, args.model_path, root)
    if args.action == "export":
        if not args.checkpoint:
            parser.error("export requires --checkpoint pointing to an iter_* directory")
        args.checkpoint = args.checkpoint.resolve()
        if args.output is None:
            if args.checkpoint.parent.name != "checkpoints":
                parser.error("Give --output for a checkpoint outside RUN/checkpoints/")
            args.output = args.checkpoint.parent.parent / "hf" / args.checkpoint.name
        args.output = args.output.resolve()
        return args
    args.checkpoint = (args.checkpoint or root / "models/megatron" / args.model).resolve()
    hypo = args.action == "train" and args.task == "hypospace"
    args.gpus = args.gpus or (1 if hypo else 8 if args.model == "Qwen3-8B" else 4)
    if args.action == "convert":
        return args

    if hypo and (args.train_set or args.entropy_coef or args.maxrl_prompt_weighting):
        parser.error("HypoSpace uses its own data. The entropy and βBPO + MaxRL ablations use math.")
    beta_bpo = args.method == "beta-bpo"
    if not beta_bpo and (args.beta is not None or args.ridge is not None or args.maxrl_prompt_weighting):
        parser.error("--beta, --ridge and --maxrl-prompt-weighting apply to beta-bpo")
    if not isfinite(args.entropy_coef) or args.entropy_coef < 0:
        parser.error("--entropy-coef must be nonnegative and finite")
    if beta_bpo and args.entropy_coef not in (0.0, 0.001):
        parser.error("βBPO supports --entropy-coef 0 or 0.001")
    if not 1 <= args.encoder_port <= 65535:
        parser.error("Invalid encoder port")
    if args.seed < 0:
        parser.error("Expected a nonnegative seed")
    if not isfinite(args.lr) or args.lr <= 0 or not isfinite(args.rollout_temperature) or args.rollout_temperature < 0:
        parser.error("Use a positive learning rate and a nonnegative sampling temperature")
    if not isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be nonnegative and finite")
    if not (0 <= args.adam_beta1 < 1 and 0 <= args.adam_beta2 < 1):
        parser.error("--adam-beta1 and --adam-beta2 must be in [0, 1)")
    if not 0 < args.eps_clip < 1:
        parser.error("--eps-clip must be in (0, 1)")
    if args.sglang_mem_fraction_static is None:
        args.sglang_mem_fraction_static = (0.5 if beta_bpo else 0.6) if hypo else 0.7
    if not 0 < args.sglang_mem_fraction_static < 1:
        parser.error("--sglang-mem-fraction-static must be in (0, 1)")
    args.tp = args.tp or (2 if args.model == "Qwen3-8B" and args.gpus % 2 == 0 and not hypo else 1)
    total_gpus = args.gpus * args.actor_num_nodes
    if total_gpus % args.tp or total_gpus % args.rollout_num_gpus_per_engine:
        parser.error("--tp and --rollout-num-gpus-per-engine must each divide the total training GPU count")
    if args.actor_num_nodes > 1:
        args.ray_address = args.ray_address or "auto"
    if args.ray_address and beta_bpo and not args.encoder_url:
        parser.error("With an existing Ray cluster, supply --encoder-url so workers can reach the frozen encoder")
    args.max_response_len = args.max_response_len or (
        hypospace.MAX_RESPONSE_LEN if hypo else math.default_max_response_len(args.model))
    task = TASKS[args.task]
    args.rollout_batch_size = args.rollout_batch_size or task.PROMPTS
    args.n_samples_per_prompt = args.n_samples_per_prompt or task.GROUP_SIZE
    args.global_batch_size = args.global_batch_size or task.GLOBAL_BATCH
    if args.rollout_batch_size * args.n_samples_per_prompt % args.global_batch_size:
        parser.error("--global-batch-size must divide --rollout-batch-size times --n-samples-per-prompt")
    if beta_bpo and args.global_batch_size % args.n_samples_per_prompt:
        parser.error("βBPO needs whole prompt groups. Use a multiple of --n-samples-per-prompt for --global-batch-size")
    if hypo:
        if args.num_epoch is not None:
            parser.error("Set --num-rollout for HypoSpace")
        args.num_rollout = args.num_rollout or hypospace.ROLLOUTS
        args.eval_interval = args.eval_interval or min(hypospace.EVAL_INTERVAL, args.num_rollout)
        args.n_samples_per_eval_prompt = args.n_samples_per_eval_prompt or hypospace.EVAL_SAMPLES
    elif args.eval_interval or args.n_samples_per_eval_prompt:
        parser.error("Use the evaluate command for math evaluation")
    args.train_set = "train" if hypo else args.train_set or ("math" if args.model == "Qwen2.5-Math-1.5B" else "dapo")
    args.data_dir = (args.data_dir or root / "data" / args.task).resolve()
    tag = f"{args.model}-{args.task}-{args.train_set}-{args.method}"
    if beta_bpo:
        if args.beta is None:
            args.beta = 2.0 if hypo else 1.0 if args.maxrl_prompt_weighting or args.model == "Qwen3-8B" else 1.5
        if not isfinite(args.beta):
            parser.error("Use a finite --beta")
        if args.ridge is None:
            args.ridge = RIDGE
        if not isfinite(args.ridge) or args.ridge <= 0:
            parser.error("Use a positive finite --ridge")
        tag += f"-{args.beta:g}"
        if args.maxrl_prompt_weighting:
            tag += "-maxrl"
        if args.ridge != RIDGE:
            tag += f"-ridge{args.ridge:g}"
    if args.entropy_coef:
        tag += "-entropy"
    args.output = (args.output or root / "runs/reasoning" / f"{tag}-s{args.seed}").resolve()
    has_key = bool(os.getenv("WANDB_API_KEY") or os.getenv("WANDB_KEY"))
    args.wandb_mode = args.wandb_mode or ("online" if has_key else "offline")
    args.wandb_project = args.wandb_project or ("beta-bpo-hypospace" if hypo else "beta-bpo-math")
    args.wandb_group = args.wandb_group or f"{tag}-s{args.seed}"
    args.wandb_dir = (args.wandb_dir or args.output).resolve()
    return args


def training_plan(args):
    """Construct a single slime invocation with the method and task hooks."""
    hypo = args.task == "hypospace"
    task = TASKS[args.task]
    prompts, group, batch = args.rollout_batch_size, args.n_samples_per_prompt, args.global_batch_size
    method = METHODS[args.method]
    data = args.data_dir / f"{args.train_set}.jsonl"
    train = [
        args.slime_dir / "train.py", "--actor-num-nodes", args.actor_num_nodes,
        "--actor-num-gpus-per-node", args.gpus, "--colocate",
        *model_arguments(args), "--hf-checkpoint", args.model_path, "--load", args.checkpoint,
        "--save", args.output / "checkpoints",
        "--prompt-data", data, "--input-key", "prompt", "--label-key", "label", "--apply-chat-template",
        "--rollout-shuffle", "--rollout-batch-size", prompts, "--n-samples-per-prompt", group,
        "--rollout-temperature", args.rollout_temperature, "--global-batch-size", batch,
        "--num-steps-per-rollout", prompts * group // batch, "--balance-data", "--group-rm",
        "--advantage-estimator", "grpo", "--kl-coef", "0.0",
        "--entropy-coef", args.entropy_coef, "--eps-clip", args.eps_clip,
        *method.training_args(args),
        "--tensor-model-parallel-size", args.tp, "--sequence-parallel",
        "--pipeline-model-parallel-size", args.pipeline_model_parallel_size,
        "--context-parallel-size", args.context_parallel_size,
        "--expert-model-parallel-size", args.expert_model_parallel_size,
        "--expert-tensor-parallel-size", args.expert_tensor_parallel_size,
        "--recompute-granularity", "full", "--recompute-method", "uniform", "--recompute-num-layers", 1,
        "--use-dynamic-batch-size", "--max-tokens-per-gpu", args.max_tokens_per_gpu,
        "--log-probs-chunk-size", args.log_probs_chunk_size,
        "--optimizer", "adam", "--lr", args.lr, "--lr-decay-style", "constant",
        "--weight-decay", args.weight_decay, "--adam-beta1", args.adam_beta1, "--adam-beta2", args.adam_beta2,
        "--rollout-num-gpus-per-engine", args.rollout_num_gpus_per_engine,
        "--sglang-mem-fraction-static", args.sglang_mem_fraction_static,
        "--attention-dropout", "0.0", "--hidden-dropout", "0.0", "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32", "--attention-backend", "flash",
    ]
    train += task.training_args(args)
    # On HypoSpace, seeds other than 42 also set Slime's model and rollout seeds.
    if hypo and args.seed != 42:
        train += ["--seed", args.seed, "--rollout-seed", args.seed]
    env = {"CUDA_DEVICE_MAX_CONNECTIONS": "1"}
    if args.ray_address:
        train += ["--num-gpus-per-node", args.gpus]
        if os.getenv("NCCL_NVLS_ENABLE"):
            env["NCCL_NVLS_ENABLE"] = os.environ["NCCL_NVLS_ENABLE"]
    else:
        env.update(NCCL_NVLS_ENABLE=nccl_nvls_enable(), MASTER_ADDR=os.getenv("MASTER_ADDR") or "127.0.0.1",
                   MASTER_PORT=os.getenv("MASTER_PORT") or "29500")
    if args.wandb_mode != "disabled":
        # Leave authentication to W&B. Neither the command nor plan.json should contain a key.
        train += [
            "--use-wandb", "--wandb-mode", args.wandb_mode,
            "--wandb-project", args.wandb_project, "--wandb-group", args.wandb_group,
            "--wandb-dir", args.wandb_dir, "--disable-wandb-random-suffix",
            "--wandb-always-use-train-step", "--log-correct-samples",
            "--custom-rollout-log-function-path", method.ROLLOUT_LOG,
        ]
        env["WANDB_INIT_TIMEOUT"] = os.getenv("WANDB_INIT_TIMEOUT", "300")
    if hypo:
        env["HYPOSPACE_EVAL_LOG"] = str(args.output / "eval.jsonl")
    encoder = []
    if args.method == "beta-bpo":
        env.update(BETA_BPO_BETA=str(args.beta), BETA_BPO_RIDGE=str(args.ridge), BETA_BPO_PROJECTION_SEED=str(args.seed),
                   MAXRL_PROMPT_REWEIGHTING=str(args.maxrl_prompt_weighting).lower(),
                   FROZEN_ENCODER_URL=args.encoder_url or f"http://127.0.0.1:{args.encoder_port}")
        if not args.encoder_url:
            encoder = [sys.executable, "-m", "src.reasoning.utils.encoder_server", "--model", args.model_path,
                       "--port", args.encoder_port, "--max-batch-tokens", args.encoder_batch_tokens or task.ENCODER_BATCH_TOKENS]
            if args.encoder_gpu and "," in args.encoder_gpu:
                encoder += ["--device", "auto"]
    run = {key: getattr(args, key) for key in
           ("task", "method", "model", "seed", "beta", "train_set", "maxrl_prompt_weighting", "entropy_coef")}
    if args.ray_address:
        run["ray_address"] = args.ray_address
    if hypo:
        run.update(num_rollout=args.num_rollout, n_samples_per_eval_prompt=args.n_samples_per_eval_prompt,
                   max_response_len=args.max_response_len, lr=args.lr, ridge=args.ridge,
                   rollout_temperature=args.rollout_temperature,
                   eps_clip=args.eps_clip, weight_decay=args.weight_decay,
                   adam_beta1=args.adam_beta1, adam_beta2=args.adam_beta2,
                   rollout_batch_size=prompts, n_samples_per_prompt=group, global_batch_size=batch)
    train.extend(args.native_args)
    if any(str(arg).split("=", 1)[0] == "--wandb-key" for arg in train):
        raise ValueError("Set WANDB_API_KEY in the environment to keep credentials out of plan.json and Slime logs")
    return {"run": run, "train": list(map(str, train)), "encoder": list(map(str, encoder)), "env": env}


def train(args):
    plan = training_plan(args)
    if args.print_plan:
        print(json.dumps(plan, indent=2))
        return
    for path in (args.slime_dir / "train.py", args.checkpoint,
                 *(Path(x) for x in plan["train"] if x.endswith(".jsonl"))):
        if not path.exists():
            raise FileNotFoundError(path)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(args.gpus)))).split(",")
    if not args.ray_address:
        if len(visible) < args.gpus:
            raise ValueError("Too few visible GPUs for this training plan")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(visible[:args.gpus])
    os.environ.update(plan["env"])
    if args.wandb_mode == "online" and not os.getenv("WANDB_API_KEY") and os.getenv("WANDB_KEY"):
        os.environ["WANDB_API_KEY"] = os.environ["WANDB_KEY"]
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = "localhost,127.0.0.1," + os.environ.get(name, "")
    import ray
    import torch

    if not args.ray_address and torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"Training needs {args.gpus} visible CUDA devices")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with ExitStack() as stack:
        if plan["encoder"]:
            gpu = args.encoder_gpu or visible[args.gpus-1]
            stack.enter_context(local_server(plan["encoder"], args.encoder_port, {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}))
        if args.ray_address:
            worker_env = {**plan["env"], "PYTHONPATH": os.environ.get("PYTHONPATH", "")}
            ray.init(address=args.ray_address, runtime_env={"env_vars": worker_env})
        else:
            ray.init(address="local", num_gpus=args.gpus, include_dashboard=False)
        stack.callback(ray.shutdown)
        sys.argv = plan["train"]
        runpy.run_path(sys.argv[0], run_name="__main__")


def main():
    args = parse_args()
    if args.slime_dir != SLIME:
        # The driver, torchrun subprocesses and Ray workers must all import the
        # same Slime code as the selected entry point.
        sys.path.insert(0, str(args.slime_dir))
        paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        os.environ["PYTHONPATH"] = os.pathsep.join([str(args.slime_dir), *(p for p in paths if p and p != str(SLIME))])
    if args.action == "train":
        return train(args)
    if args.action == "convert":
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", args.gpus,
                   args.slime_dir / "tools/convert_hf_to_torch_dist.py", *model_arguments(args),
                   "--hf-checkpoint", args.model_path, "--save", args.checkpoint]
        destination = args.checkpoint
    else:
        command = [sys.executable, args.slime_dir / "tools/convert_torch_dist_to_hf.py",
                   "--input-dir", args.checkpoint, "--output-dir", args.output,
                   "--origin-hf-dir", args.model_path]
        destination = args.output
    command = list(map(str, command)) + args.native_args
    if args.print_plan:
        print(json.dumps(command, indent=2))
        return
    if destination.exists():
        raise FileExistsError(f"Choose a new destination: {destination}")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
