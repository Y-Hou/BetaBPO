"""Sample math responses with SGLang and report unbiased pass@k by benchmark."""

import argparse
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import httpx

from ...utils.models import full_model_name, read_config, resolve_model
from ...utils.runtime import add_workspace_option, local_server, parse_launcher_args, positive_int, workspace
from . import average_benchmarks, default_max_response_len
from .dataset import BENCHMARKS
from .grader import math_equal
from .utils import extract_answer_math


def pass_at_k(counts, n):
    """Average the without-replacement success probability over questions."""
    if not counts or n <= 0 or any(c < 0 or c > n for c in counts):
        raise ValueError("Expected one correct count in [0, n] per question")
    # Preserve the published evaluator's product and question accumulation order.
    metrics = {}
    for i in range(n.bit_length()):
        k = 1 << i
        total = 0.0
        for c in counts:
            if n - c < k:
                prob = 1.0
            else:
                prob = 1.0 - math.prod(1.0 - k / x for x in range(n - c + 1, n + 1))
            total += prob
        metrics[f"pass@{k}"] = total / len(counts)
    return metrics


def generate(client, url, prompt, count, max_tokens):
    response = client.post(
        f"{url.rstrip('/')}/v1/completions",
        json=dict(prompt=prompt, n=count, temperature=1.0, top_p=1.0, max_tokens=max_tokens),
    )
    response.raise_for_status()
    texts = [c["text"] for c in response.json()["choices"]]
    if len(texts) != count:
        raise ValueError(f"Received {len(texts)} of {count} requested completions")
    return texts


def evaluate(rows, output, tokenizer, url, n, max_tokens, chunk_size):
    """Store and resume complete, matching chunks in one file per prompt."""
    output.mkdir(parents=True, exist_ok=True)
    counts = []
    with httpx.Client(timeout=1200, trust_env=False) as client:
        for row in rows:
            qid = row["extra_info"]["index"]
            prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            answer = row["label"]
            path = output / f"question_{qid:05d}.json"
            record = dict(question_id=qid, prompt=prompt, answer=answer)
            samples = []
            if path.exists():
                previous = json.loads(path.read_text())
                samples = previous.pop("samples")
                if previous != record or len(samples) > n:
                    raise ValueError(f"Existing data in {path} does not match the evaluation")
            while len(samples) < n:
                batch = generate(client, url, prompt, min(chunk_size, n - len(samples)), max_tokens)
                for text in batch:
                    correct = math_equal(extract_answer_math(text), answer, timeout=True)
                    samples.append(dict(response=text, correct=correct))
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps({**record, "samples": samples}) + "\n")
                temporary.replace(path)
            counts.append(sum(s["correct"] for s in samples))
            print(f"{output.name} {len(counts)}/{len(rows)} questions", flush=True)
    metrics = pass_at_k(counts, n)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Pass extra options to the local SGLang server after --.")
    parser.add_argument("--model", type=full_model_name, help="Full base model name for evaluation defaults")
    parser.add_argument("--model-path", type=Path, help="Base or exported Hugging Face directory")
    parser.add_argument("--data-dir", type=Path, help="Prepared benchmarks (default WORKSPACE/data/math)")
    parser.add_argument("--output", type=Path,
                        help="Results directory (default RUN/eval/iter_N for RUN/hf/iter_N, otherwise WORKSPACE/runs/eval/NAME)")
    add_workspace_option(parser)
    parser.add_argument("--datasets", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--samples", type=int, help="Responses per question, default 1024 or 512 for Qwen3-8B")
    parser.add_argument("--chunk-size", type=int, help="Responses per request, default all draws for one question")
    parser.add_argument("--server-url", help="Use an existing SGLang server instead of starting one")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Allow custom tokenizer and model code from a trusted checkpoint")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tp", type=positive_int, default=2, help="Tensor parallel size of the local SGLang server")
    parser.add_argument("--max-response-len", type=positive_int,
                        help="Maximum generated tokens per response (default 8192 for Qwen3-8B, 3072 otherwise)")
    parser.add_argument("--print-plan", action="store_true", help="Print the evaluation plan as JSON and exit")
    args = parse_launcher_args(parser)
    if args.server_url and args.native_args:
        parser.error("Options after -- configure a local SGLang server. Omit them when using --server-url.")
    root = workspace(args)
    model, args.model_path = resolve_model(args.model, args.model_path, root)
    args.data_dir = args.data_dir or root / "data/math"
    if args.output is None:
        exported = args.model_path.parent.name == "hf" and (args.model_path.parent.parent / "checkpoints").is_dir()
        args.output = (args.model_path.parent.parent / "eval" / args.model_path.name if exported
                       else root / "runs/eval" / args.model_path.name)
    args.output = args.output.resolve()
    if not args.server_url:
        config = read_config(args.model_path, args.print_plan)
        if config and config.get("num_attention_heads") and config["num_attention_heads"] % args.tp:
            parser.error("--tp must divide the model's attention heads")
    n = args.samples if args.samples is not None else (512 if model == "Qwen3-8B" else 1024)
    chunk_size = n if args.chunk_size is None else args.chunk_size
    if min(n, chunk_size) < 1:
        parser.error("Sample and chunk sizes must be positive")
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(args.model_path),
               "--host", "127.0.0.1", "--port", str(args.port), "--tp", str(args.tp),
               "--mem-fraction-static", "0.9", "--dtype", "bfloat16", *args.native_args]
    if args.trust_remote_code and "--trust-remote-code" not in command:
        command.append("--trust-remote-code")
    settings = {"model": str(args.model_path.resolve()),
                "max_tokens": args.max_response_len or default_max_response_len(model),
                "data_dir": str(args.data_dir.resolve()), "datasets": args.datasets}
    if args.print_plan:
        print(json.dumps({**settings, "output": str(args.output), "server": args.server_url or command, "samples": n},
                         indent=2))
        return

    from transformers import AutoTokenizer

    tokenizer_args = {"trust_remote_code": True} if "--trust-remote-code" in command else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, **tokenizer_args)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        parser.error("A different evaluation already exists in --output")
    manifest.write_text(json.dumps(settings, indent=2) + "\n")
    server = nullcontext(args.server_url) if args.server_url else local_server(command, args.port)
    results = {}
    with server as url:
        for name in args.datasets:
            path = args.data_dir / f"{name}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            metrics = evaluate(rows, args.output / name, tokenizer, url, n, settings["max_tokens"], chunk_size)
            results[name] = metrics
            print(name, metrics)
    if len(results) > 1:
        results["average"] = average_benchmarks(results)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
