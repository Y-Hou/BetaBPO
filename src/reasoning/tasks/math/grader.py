"""
Math answer grading with numerical, symbolic, and structural comparison.

Ported from RLVR-Decomposed/grader.py.
Original sources:
- Hendrycks' MATH release (math_equivalence)
- https://github.com/microsoft/ProphetNet/tree/master/CRITIC
- https://github.com/openai/prm800k
- https://github.com/microsoft/ToRA/blob/main/src/eval/grader.py
- https://github.com/deepseek-ai/DeepSeek-Math/blob/main/evaluation/eval/eval_utils.py
"""

import multiprocessing
import os
import re
import signal
import threading
from math import isclose
from typing import Union

import regex
from sympy import N, simplify
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr

try:
    from latex2sympy2 import latex2sympy
except ImportError:
    latex2sympy = None


def parse_digits(num):
    num = regex.sub(",", "", str(num))
    try:
        return float(num)
    except Exception:
        if num.endswith("%"):
            num = num[:-1]
            if num.endswith("\\"):
                num = num[:-1]
            try:
                return float(num) / 100
            except Exception:
                pass
    return None


def is_digit(num):
    return parse_digits(num) is not None


def str_to_pmatrix(input_str):
    input_str = input_str.strip()
    matrix_str = re.findall(r"\{.*,.*\}", input_str)
    pmatrix_list = []
    for m in matrix_str:
        m = m.strip("{}")
        pmatrix = r"\begin{pmatrix}" + m.replace(",", "\\") + r"\end{pmatrix}"
        pmatrix_list.append(pmatrix)
    return ", ".join(pmatrix_list)


def numeric_equal(prediction: float, reference: float):
    return isclose(reference, prediction, rel_tol=1e-4)


def symbolic_equal(a, b):
    def _parse(s):
        parsers = [parse_latex, parse_expr]
        if latex2sympy is not None:
            parsers.append(latex2sympy)
        for f in parsers:
            try:
                return f(s.replace("\\\\", "\\"))
            except Exception:
                try:
                    return f(s)
                except Exception:
                    pass
        return s

    a = _parse(a)
    b = _parse(b)

    # direct equal
    try:
        if str(a) == str(b) or a == b:
            return True
    except Exception:
        pass

    # simplify equal
    try:
        if a.equals(b) or simplify(a - b) == 0:
            return True
    except Exception:
        pass

    # equation equal
    try:
        if (abs(a.lhs - a.rhs)).equals(abs(b.lhs - b.rhs)):
            return True
    except Exception:
        pass

    try:
        if numeric_equal(float(N(a)), float(N(b))):
            return True
    except Exception:
        pass

    # matrix
    try:
        if a.shape == b.shape:
            _a = a.applyfunc(lambda x: round(x, 3))
            _b = b.applyfunc(lambda x: round(x, 3))
            if _a.equals(_b):
                return True
    except Exception:
        pass

    return False


def symbolic_equal_process(a, b, output_queue):
    result = symbolic_equal(a, b)
    output_queue.put(result)


# Concurrency limit for grading subprocesses. This is a *threading* semaphore
# (process-local) on purpose: a multiprocessing.Semaphore is a shared kernel
# object that can be left permanently acquired if a worker dies or a fork
# happens while it is held, which deadlocks every future grading call. A
# threading.Semaphore is always released by the owning thread's context manager.
MAX_PROCESSES = max(1, int(os.environ.get("GRADER_MAX_PROCESSES", "1")))
semaphore = threading.Semaphore(MAX_PROCESSES)

# Grace period (seconds) to wait after terminate()/SIGKILL before giving up.
_TERMINATE_GRACE_S = 0.5


def _make_grading_context():
    """Return a fork-safe multiprocessing context.

    The grading subprocesses are spawned from inside ML rollout workers that
    have already initialized CUDA and many helper threads (httpx, numpy/MKL,
    OpenMP, etc.). Calling os.fork() from such a process is unsafe and can
    deadlock the child (and, transitively, the whole reward pipeline).
    "forkserver" forks children from a clean, single-threaded helper process,
    and "spawn" starts fresh interpreters; both avoid the multithreaded-fork
    hazard. We prefer forkserver and preload this module so the (expensive)
    sympy import happens once in the helper rather than on every call.
    """
    for method in ("forkserver", "spawn"):
        try:
            ctx = multiprocessing.get_context(method)
        except ValueError:
            continue
        if method == "forkserver":
            try:
                ctx.set_forkserver_preload(["src.reasoning.tasks.math.grader"])
            except Exception:
                pass
        return ctx
    return multiprocessing.get_context()


_MP_CTX = _make_grading_context()


def _kill_process(process):
    """Ensure a grading subprocess is fully gone without ever blocking forever."""
    if process is None:
        return
    try:
        if process.is_alive():
            process.terminate()
            process.join(_TERMINATE_GRACE_S)
        if process.is_alive():
            try:
                os.kill(process.pid, signal.SIGKILL)
            except Exception:
                pass
            process.join(_TERMINATE_GRACE_S)
    except Exception:
        pass


def call_with_timeout_original(func, *args, timeout=1, **kwargs):
    output_queue = _MP_CTX.Queue()
    process_args = args + (output_queue,)
    process = None
    with semaphore:
        try:
            process = _MP_CTX.Process(target=func, args=process_args, kwargs=kwargs)
            process.daemon = True
            process.start()
            process.join(timeout)
            if process.is_alive():
                return False
            if process.exitcode == 0:
                try:
                    return output_queue.get(block=False)
                except Exception:
                    return False
            return False
        except Exception:
            return False
        finally:
            _kill_process(process)
            try:
                output_queue.close()
            except Exception:
                pass


def math_equal(
    prediction: Union[bool, float, str],
    reference: Union[float, str],
    include_percentage: bool = True,
    is_close: bool = True,
    timeout: bool = False,
) -> bool:
    if str(prediction) == str(reference):
        return True

    try:  # 1. numerical equal
        if is_digit(prediction) and is_digit(reference):
            prediction = parse_digits(prediction)
            reference = parse_digits(reference)
            if include_percentage:
                gt_result = [reference / 100, reference, reference * 100]
            else:
                gt_result = [reference]
            for item in gt_result:
                try:
                    if is_close:
                        if numeric_equal(prediction, item):
                            return True
                    else:
                        if item == prediction:
                            return True
                except Exception:
                    continue
            return False
    except Exception:
        pass

    if not prediction and prediction not in [0, False]:
        return False

    # 2. symbolic equal
    reference = str(reference).strip()
    prediction = str(prediction).strip()

    ## pmatrix (amps)
    if "pmatrix" in prediction and "pmatrix" not in reference:
        reference = str_to_pmatrix(reference)

    ## deal with [], (), {}
    pred_str, ref_str = prediction, reference
    if (
        prediction.startswith("[")
        and prediction.endswith("]")
        and not reference.startswith("(")
    ) or (
        prediction.startswith("(")
        and prediction.endswith(")")
        and not reference.startswith("[")
    ):
        pred_str = pred_str.strip("[]()")
        ref_str = ref_str.strip("[]()")
    for s in ["{", "}", "(", ")"]:
        ref_str = ref_str.replace(s, "")
        pred_str = pred_str.replace(s, "")
    if pred_str.lower() == ref_str.lower():
        return True

    ## [a, b] vs. [c, d], return a==c and b==d
    if regex.match(r"(\(|\[).+(\)|\])", prediction) is not None and regex.match(
        r"(\(|\[).+(\)|\])", reference
    ) is not None:
        pred_parts = prediction[1:-1].split(",")
        ref_parts = reference[1:-1].split(",")
        if len(pred_parts) == len(ref_parts):
            if all(
                math_equal(pred_parts[i], ref_parts[i], include_percentage, is_close)
                for i in range(len(pred_parts))
            ):
                return True

    if (
        prediction.startswith("\\begin{pmatrix}")
        or prediction.startswith("\\begin{bmatrix}")
    ) and (
        prediction.endswith("\\end{pmatrix}")
        or prediction.endswith("\\end{bmatrix}")
    ) and (
        reference.startswith("\\begin{pmatrix}")
        or reference.startswith("\\begin{bmatrix}")
    ) and (
        reference.endswith("\\end{pmatrix}") or reference.endswith("\\end{bmatrix}")
    ):
        pred_lines = [
            line.strip()
            for line in prediction[
                len("\\begin{pmatrix}") : -len("\\end{pmatrix}")
            ].split("\\\\")
            if line.strip()
        ]
        ref_lines = [
            line.strip()
            for line in reference[
                len("\\begin{pmatrix}") : -len("\\end{pmatrix}")
            ].split("\\\\")
            if line.strip()
        ]
        matched = True
        if len(pred_lines) == len(ref_lines):
            for pred_line, ref_line in zip(pred_lines, ref_lines):
                pred_parts = pred_line.split("&")
                ref_parts = ref_line.split("&")
                if len(pred_parts) == len(ref_parts):
                    if not all(
                        math_equal(
                            pred_parts[i], ref_parts[i], include_percentage, is_close
                        )
                        for i in range(len(pred_parts))
                    ):
                        matched = False
                        break
                else:
                    matched = False
                if not matched:
                    break
        else:
            matched = False
        if matched:
            return True

    if prediction.count("=") == 1 and reference.count("=") == 1:
        pred = prediction.split("=")
        pred = f"{pred[0].strip()} - ({pred[1].strip()})"
        ref = reference.split("=")
        ref = f"{ref[0].strip()} - ({ref[1].strip()})"
        if symbolic_equal(pred, ref) or symbolic_equal(f"-({pred})", ref):
            return True
    elif (
        prediction.count("=") == 1
        and len(prediction.split("=")[0].strip()) <= 2
        and "=" not in reference
    ):
        if math_equal(
            prediction.split("=")[1], reference, include_percentage, is_close
        ):
            return True
    elif (
        reference.count("=") == 1
        and len(reference.split("=")[0].strip()) <= 2
        and "=" not in prediction
    ):
        if math_equal(
            prediction, reference.split("=")[1], include_percentage, is_close
        ):
            return True

    # symbolic equal with sympy
    if timeout:
        if call_with_timeout_original(symbolic_equal_process, prediction, reference):
            return True
    else:
        if symbolic_equal(prediction, reference):
            return True

    return False
