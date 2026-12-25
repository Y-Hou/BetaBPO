"""Download a Hugging Face checkpoint into the workspace.

  scripts/run-reasoning.sh download Qwen/Qwen3-4B [--revision REV] [--model-path DIR] [--workspace DIR] [--all-files]

The default destination WORKSPACE/models/hf/NAME is where convert, train and
evaluate look for --model NAME. Set HF_TOKEN for gated repositories.

Only the files Slime, SGLang and Transformers read are fetched: exports for
other runtimes, Meta's original/ checkpoints and training logs are skipped,
and so are PyTorch pickles when the repository has safetensors weights.
Pass --all-files to fetch everything.
"""

import argparse
import json
from pathlib import Path

from .models import resolve_model
from .runtime import add_workspace_option, workspace

# fnmatch patterns matched against repository paths; "*" also matches "/".
UNUSED = ["*.onnx", "*.onnx_data", "onnx/*", "*.gguf", "*.h5", "*.msgpack", "*.ot", "*.tflite",
          "*.mlmodel", "*.mlpackage/*", "openvino/*", "original/*", "runs/*"]
PICKLED = ["*.bin", "*.pt", "*.pth"]


def ignore_patterns(files):
    """Patterns to skip for a repository with these files."""
    return UNUSED + (PICKLED if any(f.endswith(".safetensors") for f in files) else [])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scripts/run-reasoning.sh download", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repository", help="Hugging Face repository ID, for example Qwen/Qwen3-4B")
    parser.add_argument("--revision", help="Branch, tag or commit to download (default: the repository's default branch)")
    parser.add_argument("--model-path", type=Path, help="Destination (default WORKSPACE/models/hf/NAME)")
    parser.add_argument("--all-files", action="store_true", help="Download every file in the repository")
    add_workspace_option(parser)
    parser.add_argument("--print-plan", action="store_true", help="Print the destination and exit")
    args = parser.parse_args(argv)
    if args.repository.count("/") != 1 or Path(args.repository).exists():
        parser.error("Give a Hugging Face repository ID such as Qwen/Qwen3-4B")
    name, destination = resolve_model(args.repository, args.model_path, workspace(args))
    plan = {"repository": args.repository, "revision": args.revision, "model": name, "destination": str(destination),
            "all_files": args.all_files}
    if args.print_plan:
        print(json.dumps(plan, indent=2))
        return
    from huggingface_hub import HfApi, snapshot_download

    skip = None if args.all_files else ignore_patterns(HfApi().list_repo_files(args.repository, revision=args.revision))
    snapshot_download(repo_id=args.repository, revision=args.revision, local_dir=destination, ignore_patterns=skip)
    print(f"Downloaded {args.repository} to {destination}")


if __name__ == "__main__":
    main()
