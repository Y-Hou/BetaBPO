"""Locate the bundled Slime runtime and manage local model servers."""

import argparse
import os
import re
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

REPOSITORY = Path(__file__).resolve().parents[3]
SLIME = REPOSITORY / "slime"
WORKSPACE_VARIABLE = "BETABPO_WORKSPACE"


def add_workspace_option(parser):
    parser.add_argument(
        "--workspace", type=Path, metavar="DIR",
        help=f"Root of the default data/, models/ and runs/ directories (default: ${WORKSPACE_VARIABLE}, "
             "otherwise the repository)",
    )


def workspace(args):
    """Default locations live under one root so that large files can be kept outside the repository."""
    return Path(args.workspace or os.environ.get(WORKSPACE_VARIABLE) or REPOSITORY).resolve()


def parse_launcher_args(parser, argv=None):
    """Keep native command arguments after -- separate from the launcher's options."""
    argv = sys.argv[1:] if argv is None else argv
    end = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:end])
    args.native_args = list(argv[end + 1:])
    if "--print-plan" in args.native_args or "--print-plan" in (getattr(args, "model_args", None) or ()):
        parser.error("Put --print-plan before --model-args and --")
    return args


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nccl_nvls_enable():
    """NCCL_NVLS_ENABLE if set, otherwise 1 when `nvidia-smi topo -m` shows NVLink and 0 if not."""
    if value := os.getenv("NCCL_NVLS_ENABLE"):
        return value
    try:
        topology = subprocess.check_output(["nvidia-smi", "topo", "-m"], stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return "0"
    return "1" if re.search(rb"NV[0-9]+", topology) else "0"


@contextmanager
def local_server(command, port, env=None, timeout=600):
    url = f"http://127.0.0.1:{port}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    client = build_opener(ProxyHandler({}))
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if process.poll() is not None:
                raise RuntimeError(f"Server exited before becoming ready (code {process.returncode})")
            try:
                with client.open(f"{url}/health", timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError(f"Timed out waiting for {url}/health")
        yield url
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
