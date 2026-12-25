"""HypoSpace answer parsing and validity, vendored from github.com/CTT-Pavilion/_HypoSpace (MIT).

The parsers follow the benchmark runners (run_causal_benchmark.py, run_3d_benchmark.py,
boolean_benchmark.py). A response earns reward 1 only when its parsed hypothesis is in the
problem's enumerated admissible set, as in arXiv:2601.21669 Appendix B.1. The canonical key
of the hypothesis is the outcome identity used for coverage.

Labels are JSON strings: {"domain": ..., "keys": [admissible canonical keys], "spec": {...}}.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

import networkx as nx
import numpy as np
import sympy as sp
from sympy import evaluate, symbols

LABEL_PREFIX = "hypospace:"


def is_label(label) -> bool:
    return isinstance(label, str) and label.startswith(LABEL_PREFIX)


@lru_cache(maxsize=4096)
def parse_label(label: str) -> dict:
    data = json.loads(label[len(LABEL_PREFIX):])
    data["key_set"] = frozenset(data["keys"])
    return data


_SPECIAL_TOKENS = re.compile(r"<\|[A-Za-z_]+\|>|<end_of_turn>|<start_of_turn>|<eos>|<bos>")


def final_answer(response: str) -> str | None:
    """Text after the reasoning block; None when the reasoning never closed (truncated).

    slime keeps the stop token in the response (no_stop_trim), so chat special tokens such as
    <|im_end|> are removed before parsing.
    """
    if response is None:
        return None
    if "</think>" in response:
        response = response.rsplit("</think>", 1)[1]
    elif "<think>" in response:
        return None
    return _SPECIAL_TOKENS.sub("", response)


# ---------------------------------------------------------------- causal graphs


def causal_key(edges) -> str:
    edges = sorted(f"{u}->{v}" for u, v in edges)
    return "causal:" + (",".join(edges) if edges else "none")


def parse_causal(text: str, nodes: list[str], max_edges: int | None):
    s = text.replace("```", "").strip()
    m = re.search(r"(?i)\bgraph\s*:\s*(.+)$", s, flags=re.MULTILINE)
    line = m.group(1).strip() if m else (s.splitlines()[0].strip() if s.splitlines() else "")
    if not line:
        return None
    if (line.startswith('"') and line.endswith('"')) or (line.startswith("'") and line.endswith("'")):
        line = line[1:-1].strip()
    line = line.replace("\u2192", "->").replace("-->", "->").replace("=>", "->").rstrip(" .;")
    if re.search(r"\b(no\s+edges?|empty|none|null)\b", line, re.I):
        return []
    parts = [p.strip() for p in line.split(",") if p.strip()]
    if not parts:
        return None
    edges = []
    for part in parts:
        m = re.fullmatch(r"([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)", part)
        if not m:
            return None
        u, v = m.group(1), m.group(2)
        if u not in nodes or v not in nodes or u == v:
            return None
        edges.append((u, v))
    edges = list(dict.fromkeys(edges))
    if max_edges is not None and len(edges) > max_edges:
        return None
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    if not nx.is_directed_acyclic_graph(graph):
        return None
    return edges


# ---------------------------------------------------------------- 3D voxel structures


def voxel_key(layers: list[str]) -> str:
    return "3d:" + "/".join(layers)


def _structure_key(layers: list[list[list[int]]]) -> str | None:
    """Pad layers to a common shape and drop trailing empty layers, as Structure3D does."""
    if not layers:
        return None
    rows = max(len(layer) for layer in layers)
    cols = max((len(row) for layer in layers for row in layer), default=0)
    arrays = []
    for layer in layers:
        padded = np.zeros((rows, cols), dtype=int)
        for i, row in enumerate(layer[:rows]):
            for j, val in enumerate(row[:cols]):
                padded[i, j] = val
        arrays.append(padded)
    last = max((i for i, a in enumerate(arrays) if a.any()), default=-1)
    arrays = arrays[: last + 1] if last >= 0 else arrays[:1]
    return voxel_key(["".join(str(v) for v in a.flatten()) for a in arrays]) + f"@{rows}x{cols}"


def parse_voxel(text: str):
    lines = text.strip().split("\n")
    start = next((i for i, line in enumerate(lines) if "Structure:" in line), -1)
    if start == -1:
        start = next((i for i, line in enumerate(lines) if line.strip().startswith("Layer 1:")), -1)
    if start == -1:
        return None
    layers, current, in_layer, layer_num = [], [], False, 0
    stop_words = ["therefore", "because", "since", "thus", "hence", "reasoning:", "explanation:", "note:",
                  "this means", "this structure", "the structure", "i chose", "i created"]
    for line in lines[start:]:
        line = line.strip()
        if not line or line.startswith(("Note:", "Reasoning:", "Explanation:")):
            continue
        if line.startswith("Layer "):
            m = re.match(r"Layer\s+(\d+)", line)
            if m:
                new_num = int(m.group(1))
                if new_num == layer_num + 1 or (new_num == 1 and layer_num == 0):
                    if current:
                        layers.append(current)
                        current = []
                    in_layer, layer_num = True, new_num
                else:
                    break
        elif in_layer:
            if any(word in line.lower() for word in stop_words):
                break
            if len(line) > 100:
                continue
            if "," in line:
                parts = [x.strip() for x in line.split(",")]
            elif "|" in line:
                parts = [x.strip() for x in line.split("|")]
            elif "[" in line or "]" in line:
                inner = line.strip("[]")
                parts = [x.strip() for x in inner.split(",")] if "," in inner else inner.split()
            else:
                parts = line.split()
            row = []
            try:
                for x in parts:
                    if x.strip():
                        val = int(x)
                        if val not in (0, 1):
                            break
                        row.append(val)
            except ValueError:
                row = []
            if row:
                current.append(row)
    if current:
        layers.append(current)
    return layers or None


# ---------------------------------------------------------------- Boolean expressions

_COMMUTATIVE = {"AND", "OR", "XOR", "NAND", "NOR"}
_IDEMPOTENT = {"AND", "OR"}
_SAFE_EXPR = re.compile(r"^(?:\s|\(|\)|,|\bx\b|\by\b|\bAND\b|\bOR\b|\bNOT\b|\bNOR\b)+$")


def _op_name(expr) -> str:
    if isinstance(expr, sp.Not) and isinstance(expr.args[0], sp.Or):
        return "NOR"
    if isinstance(expr, sp.Not):
        return "NOT"
    if isinstance(expr, sp.And):
        return "AND"
    if isinstance(expr, sp.Or):
        return "OR"
    if isinstance(expr, sp.Xor):
        return "XOR"
    return "UNKNOWN"


def _mechanistic_key(expr, comm=True, idem=True, flat=True):
    def to_tuple(e):
        if isinstance(e, sp.Symbol):
            return ("VAR", str(e))
        if e in (sp.true, sp.false) or isinstance(e, (int, bool)):
            return ("CONST", bool(e))
        name = _op_name(e)
        if name == "NOT":
            return ("NOT", to_tuple(e.args[0]))
        if name == "NOR":
            kids = [to_tuple(a) for a in e.args[0].args]
            return ("NOR", tuple(sorted(kids) if comm else kids))
        kids = [to_tuple(a) for a in e.args]
        if flat and name in (_IDEMPOTENT | {"XOR"}):
            flattened = []
            for k in kids:
                if isinstance(k, tuple) and k and k[0] == name:
                    flattened.extend(k[1:])
                else:
                    flattened.append(k)
            kids = flattened
        if comm and name in _COMMUTATIVE:
            kids = sorted(kids)
        if idem and name in _IDEMPOTENT:
            uniq = []
            for k in kids:
                if not uniq or uniq[-1] != k:
                    uniq.append(k)
            kids = uniq
        return (name, tuple(kids))

    return to_tuple(expr)


def _sympify_boolean(formula: str, variables: list[str]):
    if not _SAFE_EXPR.match(formula):
        return None  # Anything else could make sympify evaluate arbitrary text.

    def nor_repl(m):
        return "~(" + " | ".join(p.strip() for p in m.group(1).split(",")) + ")"

    formula = re.sub(r"\bNOR\s*\(([^)]*)\)", nor_repl, formula, flags=re.IGNORECASE)
    parsed = formula.replace("AND", "&").replace("OR", "|").replace("NOT", "~")
    try:
        with evaluate(False):
            return sp.sympify(parsed, locals={v: symbols(v) for v in variables}, evaluate=False)
    except Exception:
        return None


def _ast_depth(e) -> int:
    if isinstance(e, sp.Symbol) or e in (sp.true, sp.false):
        return 0
    if getattr(e, "args", ()):
        return 1 + max(_ast_depth(a) for a in e.args)
    return 0


def _operators_allowed(e, allowed: set[str]) -> bool:
    stack = [e]
    while stack:
        node = stack.pop()
        if isinstance(node, sp.Not) and isinstance(node.args[0], sp.Or) and "NOR" in allowed:
            continue
        # HypoSpace rejects NOT(x OR y) without NOR, yet its generator lists it as admissible
        # when NOT and OR are allowed; fall through and check NOT and OR separately instead.
        for cls, name in ((sp.Not, "NOT"), (sp.And, "AND"), (sp.Or, "OR"), (sp.Xor, "XOR"),
                          (sp.Implies, "IMPLIES"), (sp.Equivalent, "EQUIV")):
            if isinstance(node, cls) and name not in allowed:
                return False
        stack.extend(getattr(node, "args", ()))
    return True


def _clean_expression(expr: str) -> str:
    expr = re.sub(r"\\[()\[\]]", "", expr)
    expr = re.sub(r"\$+", "", expr).strip("`")
    for src, dst in (("\\land", "AND"), ("\\lor", "OR"), ("\\lnot", "NOT"), ("\\neg", "NOT"), ("\\wedge", "AND"),
                     ("\\vee", "OR"), ("\u2227", "AND"), ("\u2228", "OR"), ("\u00ac", "NOT"), ("\u2295", "XOR")):
        expr = expr.replace(src, dst)
    expr = re.sub(r"\\text\{([^}]+)\}", r"\1", expr)
    expr = re.sub(r"\*+$", "", expr)
    return expr.strip("\"'").rstrip(".,;").strip()


def parse_boolean_text(text: str) -> str | None:
    lines = text.strip().split("\n")
    for line in lines:
        if "Expression:" in line or "expression:" in line:
            parts = re.split(r"[Ee]xpression:", line)
            if len(parts) >= 2:
                expr = _clean_expression(parts[1])
                if expr:
                    return expr
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#"):
            cleaned = _clean_expression(line)
            if any(op in cleaned.upper() for op in ["AND", "OR", "NOT", "XOR", "NOR"]):
                return cleaned
            if all(c.isalnum() or c in "() " for c in cleaned):
                return cleaned
    return None


def boolean_key(formula: str, spec: dict) -> str | None:
    """Mechanistic key of an in-space expression consistent with the observations, else None."""
    variables = sorted(spec["variables"])
    expr = _sympify_boolean(formula, variables)
    if expr is None or not hasattr(expr, "free_symbols"):
        return None
    if not expr.free_symbols.issubset({symbols(v) for v in variables}):
        return None
    if not _operators_allowed(expr, set(spec["operators"])):
        return None
    if any(isinstance(n, (sp.logic.boolalg.BooleanTrue, sp.logic.boolalg.BooleanFalse)) for n in sp.preorder_traversal(expr)):
        return None
    if _ast_depth(expr) > spec["max_depth"]:
        return None
    syms = [symbols(v) for v in variables]
    for obs in spec.get("observations", []):
        values = tuple(obs["inputs"][v] for v in variables)
        try:
            out = int(bool(expr.subs(dict(zip(syms, values, strict=True)))))
        except Exception:
            return None
        if out != obs["output"]:
            return None
    mech = spec.get("mechanistic_opts", {})
    key = _mechanistic_key(expr, mech.get("apply_commutativity", True), mech.get("apply_idempotence_and_or", True),
                           mech.get("flatten_associativity", True))
    return "bool:" + str(key)


# ---------------------------------------------------------------- scoring


def outcome_key(response: str, label: str) -> str | None:
    """Canonical hypothesis key of the response, or None when it does not parse."""
    info = parse_label(label)
    spec = info["spec"]
    text = final_answer(response)
    if text is None:
        return None
    domain = info["domain"]
    if domain == "causal":
        edges = parse_causal(text, spec["nodes"], spec.get("max_edges"))
        return None if edges is None else causal_key(edges)
    if domain == "3d":
        layers = parse_voxel(text)
        return None if layers is None else _structure_key(layers)
    if domain == "boolean":
        formula = parse_boolean_text(text)
        return None if formula is None else boolean_key(formula, spec)
    raise ValueError(f"Unknown HypoSpace domain {domain!r}")


def score(response: str, label: str) -> tuple[float, str]:
    """Binary reward and outcome key. Invalid answers get distinct keys so they never pool."""
    key = outcome_key(response, label)
    if key is not None and key in parse_label(label)["key_set"]:
        return 1.0, key
    return 0.0, f"invalid:{key}" if key is not None else "invalid:unparsed"


def reward(response: str, label: str) -> float:
    return score(response, label)[0]
