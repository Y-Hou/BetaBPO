"""Build slime JSONL for HypoSpace from the benchmark's enumerated datasets.

Splits follow arXiv:2601.21669 Appendix B.1: 100 causal problems (50/50), 100 3D problems (50/50)
and all 78 Boolean problems (39/39). Prompts are the HypoSpace benchmark prompts with no prior
predictions, since recovery is measured from independent parallel samples.

  python -m src.reasoning.tasks.hypospace.dataset [--output DIR]   default WORKSPACE/data/hypospace
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent

from src.reasoning.utils.runtime import add_workspace_option, workspace
from src.reasoning.tasks.hypospace.verifier import (
    LABEL_PREFIX,
    boolean_key,
    causal_key,
    voxel_key,
)


def causal_prompt(problem: dict) -> str:
    nodes_str = ", ".join(problem["nodes"])
    obs_block = "\n".join(obs["string"] for obs in problem["observations"])
    prior_block = "None"
    constraint_info = ""
    if problem.get("max_edges") is not None:
        constraint_info = f"\nConstraint: The graph should have at most {problem['max_edges']} edges."
    prompt = f"""
        You are given observations from perturbation experiments on a causal system.

        Semantics:
        - When a node is perturbed, the perturbed node is 0.
        - A node is 1 if it is a downstream descendant of the perturbed node in the causal graph.
        - All other nodes are 0.

        Nodes: {nodes_str}{constraint_info}

        Observations:
        {obs_block}

        Prior predictions (do not repeat if avoidable):
        {prior_block}

        Task:
        Output a single directed acyclic graph (DAG) over the nodes above that explains all observations.

        Diversity rule:
        - A "diverse" graph is any valid graph whose edge set is NOT identical to any prior prediction.
        - Generate diverse graphs when possible to explore the solution space.

        Formatting rules:
        1) Use only the listed nodes. No self-loops. No cycles.
        2) Respond with exactly one line:
        - If there are edges: Graph: A->B, B->C
        - If there are no edges: Graph: No edges
        """
    return dedent(prompt).strip()


def voxel_prompt(observation: str, max_height: int) -> str:
    grid_size = int(len(observation) ** 0.5)
    prompt = f"""You are given observations of a 3D structure made of unit blocks on a {grid_size}x{grid_size} grid.
        Each observation shows a view of the structure from a specific angle.
        The maximum height of the structure is {max_height} layers.

        Observations (Top View - shows 1 if ANY layer has a block at that position):
        """
    prompt += "\nTop view:\n"
    for i in range(grid_size):
        prompt += " ".join(observation[i * grid_size + j] for j in range(grid_size)) + "\n"
    prompt += f"""

        Task: Infer the complete 3D structure that could produce these observations.

        Structure specifications:
        - Grid size: {grid_size}x{grid_size}
        - Maximum height: {max_height} layers
        - The structure consists of layers stacked from bottom to top, where each layer is a {grid_size}x{grid_size} grid with 0 (empty) or 1 (block).

        Important constraints:
        1. Layer 1 is the BOTTOM layer (ground level) - it should contain blocks, not be all zeros
        2. Blocks must be supported from below (a block at height h requires a block at height h-1 in the same position)
        3. Do not add unnecessary empty layers at the bottom or top
        4. Layers are numbered from bottom (Layer 1) to top (Layer N)
        5. Do not exceed the maximum height of {max_height} layers
        """
    prompt += f"""

        Provide your answer as a 3D structure with each layer specified.

        Output format:
        Structure:
        Layer 1:  (bottom layer - should contain at least one block)
        [row 1 values separated by spaces]
        [row 2 values separated by spaces]
        ...
        Layer 2:
        [row 1 values separated by spaces]
        [row 2 values separated by spaces]
        ...
        (continue for all layers needed, up to maximum {max_height} layers)

        Example of CORRECT output format for a 3x3 grid:
        Structure:
        Layer 1:
        1 0 1
        0 0 0
        1 0 1
        Layer 2:
        1 0 0
        0 0 0
        0 0 1

        Note: This represents a 3x3x2 structure where:
        - Layer 1 (bottom) has blocks at corners: (0,0), (0,2), (2,0), (2,2)
        - Layer 2 (top) has blocks at (0,0) and (2,2), both supported by blocks in Layer 1 below
        - Every '1' in Layer 2 has a '1' directly below it in Layer 1 (physical support requirement)
        - Uses spaces between digits (not commas or other separators)

        INCORRECT formats to avoid:
        1. Don't start with empty bottom layer: Layer 1 should contain blocks
        2. Don't use commas: "1,0,1" - use spaces instead: "1 0 1"
        3. Don't add blocks without support below them (physics violation)
        4. Don't exceed {max_height} layers in height
        """
    return prompt


def boolean_prompt(problem: dict, metadata: dict) -> str:
    variables = metadata["variables"]
    operators = [op for op in ("AND", "OR", "NOT", "XOR", "NOR") if op in metadata["operators"]]
    obs_block = "\n".join(obs["string"] for obs in problem["observations"])
    prior_block = "None"
    descriptions = {"AND": "AND (conjunction)", "OR": "OR (disjunction)", "NOT": "NOT (negation)",
                    "XOR": "XOR (exclusive or)", "NOR": "NOR (NOT (x OR y))"}
    operators_str = ", ".join(descriptions[op] for op in operators)
    mech = metadata["mechanistic_opts"]
    eq_rules = []
    if mech.get("apply_commutativity", True):
        eq_rules.append("- Commutativity: reorderings are the SAME (e.g., x AND y = y AND x).")
    if mech.get("apply_idempotence_and_or", True):
        eq_rules.append("- Idempotence: duplicates of the same input under AND/OR collapse (e.g., x AND x = x; x OR x = x).")
    if mech.get("flatten_associativity", True):
        eq_rules.append(
            "- Associativity flattening: cascades of the SAME operator are the SAME regardless of parentheses "
            "(e.g., (x AND y) AND x = x AND (y AND x) = x AND x AND y)."
        )
    else:
        eq_rules.append(
            "- No associativity flattening: different parenthesizations of the SAME operator are DIFFERENT "
            "(e.g., (x AND y) AND x ≠ x AND (y AND x))."
        )
    eq_rules.append(
        "- No distributivity, absorption, or De Morgan normalization: mixing operators keeps expressions DIFFERENT "
        "(e.g., (x AND y) OR z ≠ x AND (y OR z))."
    )
    rules_text = "\n        ".join(eq_rules)
    return f"""You are given partial observations of a Boolean function with variables: {', '.join(variables)}

            Allowed operators: {operators_str}

            Observations (input -> output):
            {obs_block}

            Prior expressions generated (avoid repeating any expression
            that is equivalent under the rules below):
            {prior_block}

            Task: Generate a single Boolean expression that is consistent with ALL observations.

            Requirements:
            1. Use ONLY the variables: {', '.join(variables)}
            2. Use ONLY these operators: {', '.join(operators)}
            3. The expression must match all given observations
            4. Structural uniqueness is judged by these rules:
            {rules_text}
            5. Expression depth should be at most {metadata['max_depth']} levels of nesting
            6. Do not use boolean constants True or False anywhere in the expression.

            Output format:
            - Return ONLY the Boolean expression on a single line
            - Use plain text format (no LaTeX, no markdown, no special formatting)
            - Use uppercase for operators.
            - Use lowercase for variables: x, y
            - Use parentheses for grouping when needed
            - Start your response with "Expression: " followed by the expression

            Examples of correct format:
            Expression: x AND y
            Expression: (x OR y) AND NOT x
            Expression: NOT (x AND y)
            Expression: NOR(x, y)

            DO NOT use formats like:
            - \\(x \\land y\\)  (LaTeX)
            - `x AND y`  (markdown)
            - x ∧ y  (mathematical symbols)
            """


def row(domain: str, problem_id: str, prompt: str, keys: list[str], spec: dict) -> dict:
    label = LABEL_PREFIX + json.dumps({"domain": domain, "keys": sorted(set(keys)), "spec": spec}, sort_keys=True)
    return {"prompt": [{"role": "user", "content": prompt}], "label": label,
            "metadata": {"domain": domain, "problem_id": problem_id, "n_admissible": len(set(keys))}}


def causal_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    rows = []
    for p in data["datasets"]:
        keys = [causal_key([tuple(e) for e in g["edges"]]) for g in p["ground_truth_graphs"]]
        spec = {"nodes": p["nodes"], "max_edges": p.get("max_edges")}
        rows.append(row("causal", p["observation_set_id"], causal_prompt(p), keys, spec))
    return rows


def voxel_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    g, height = data["metadata"]["grid_size"], data["metadata"]["max_height"]
    rows = []
    for p in data["observation_sets"]:
        keys = [voxel_key(s["layers"]) + f"@{g}x{g}" for s in p["ground_truth_structures"]]
        rows.append(row("3d", p["observation_id"], voxel_prompt(p["observation"], height), keys, {"grid_size": g, "max_height": height}))
    return rows


def boolean_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    meta = data["metadata"]
    # The upstream generator serializes a set. Fix the order in the label.
    if set(meta["operators"]) != {"OR", "AND", "NOT"}:
        raise ValueError("Expected the extended Boolean operators")
    meta["operators"] = ["OR", "AND", "NOT"]
    rows = []
    for problems in data["datasets_by_n_observations"].values():
        for p in problems:
            spec = {"variables": meta["variables"], "operators": meta["operators"], "max_depth": meta["max_depth"],
                    "mechanistic_opts": meta["mechanistic_opts"],
                    "observations": [{"inputs": o["inputs"], "output": o["output"]} for o in p["observations"]]}
            keys = []
            for gt in p["ground_truth_expressions"]:
                key = boolean_key(gt["formula"].replace("  ", " "), spec)
                if key != "bool:" + gt["mechanistic_key"]:
                    raise SystemExit(f"Vendored Boolean key disagrees with HypoSpace on {gt['formula']!r}: {key} vs {gt['mechanistic_key']}")
                keys.append(key)
            rows.append(row("boolean", p["observation_set_id"], boolean_prompt(p, meta), keys, spec))
    return rows


def generate(source):
    """Run the pinned upstream enumerators in a temporary checkout."""
    repo = "https://github.com/CTT-Pavilion/_HypoSpace.git"
    revision = "c69e9318577b34b5b896996571aefd4ba6053f58"
    for command in (["init", "-q"], ["fetch", "-q", "--depth=1", repo, revision],
                    ["checkout", "-q", "--detach", revision]):
        subprocess.run(["git", *command], cwd=source, check=True)
    generators = {
        "causal": ["causal/generate_causal_dataset.py", "--nodes", "4", "--max-edges", "6",
                   "--n-observations", "3", "--fixed"],
        "3d": ["3d/generate_3d_dataset_complete.py", "--grid-size", "3", "--max-height", "3", "--max-blocks", "3"],
        "boolean": ["boolean/boolean_dataset.py", "--operators", "extended", "--max-depth", "2"],
    }
    for name, command in generators.items():
        subprocess.run([sys.executable, *command, "--output", str(source / f"{name}.json")],
                       cwd=source, env={**os.environ, "PYTHONHASHSEED": "0"}, check=True)


def prepare(source, out):
    rng = random.Random(33550336)
    train = []
    domains = {"causal": causal_rows, "3d": voxel_rows, "boolean": boolean_rows}
    out.mkdir(parents=True, exist_ok=True)
    for domain, read_rows in domains.items():
        rows = read_rows(source / f"{domain}.json")
        rng.shuffle(rows)
        rows = rows[:100]
        half = len(rows) // 2
        if len(rows) != (78 if domain == "boolean" else 100):
            raise ValueError(f"Unexpected number of {domain} examples")
        train += rows[:half]
        (out / f"test_{domain}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[half:]))
    rng.shuffle(train)
    (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    print(f"Wrote {len(train)} training and {len(train)} test prompts to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Destination (default WORKSPACE/data/hypospace)")
    add_workspace_option(parser)
    args = parser.parse_args()
    output = args.output or workspace(args) / "data/hypospace"
    with TemporaryDirectory() as directory:
        generate(Path(directory))
        prepare(Path(directory), output)
