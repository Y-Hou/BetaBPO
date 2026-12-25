"""Prepare the two training sets and three held-out math benchmarks."""

import argparse
import io
import json
import re
from pathlib import Path
from urllib.request import urlopen

from ...utils.runtime import add_workspace_option, workspace

# Immutable dataset revisions keep the source order and the training subset stable.
SOURCES = {
    'math': ('DigitalLearningGmbH/MATH-lighteval', '0530c78699ea5e8eb5530600900e1f328b48acad',
             'data/train-00000-of-00001.parquet', 7500),
    'dapo': ('zhuzilin/dapo-math-17k', '2e65612930298bde4c5d58fd97b3f23a483aaff9',
             'dapo-math-17k.jsonl', 17398),
    'aime25': ('MathArena/aime_2025', 'c94da77eb22bbd6439e62a323bec18493a421302',
               'data/train-00000-of-00001.parquet', 30),
    'aime26': ('math-ai/aime26', '79037aebdb6580008fb960d17cb21fd3099083e3', 'aime2026.jsonl', 30),
    'beyond_aime': ('ByteDance-Seed/BeyondAIME', 'c705198ae1043810b1e1693bd879250b51a7a523',
                    'data/test.parquet', 100),
}
BENCHMARKS = ('aime25', 'aime26', 'beyond_aime')
# These seven source rows were absent from the 7,493-example MATH training file.
MATH_EXCLUDED = {2347, 2616, 2903, 3037, 3058, 5723, 6636}
INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def _extract_boxed_answer(solution: str) -> str:
    """Extract answer from \\boxed{...} in solution string."""
    # Find the last \boxed occurrence.
    idx = solution.rfind("\\boxed")
    if idx < 0:
        return solution.strip()

    # Skip optional whitespace after \boxed.
    i = idx + len("\\boxed")
    while i < len(solution) and solution[i].isspace():
        i += 1

    if i >= len(solution):
        return solution.strip()

    # Standard LaTeX form: \boxed{...}
    if solution[i] != "{":
        # Fallback for non-braced form (e.g., "\boxed 42").
        m = re.match(r"([^\s]+)", solution[i:])
        return m.group(1).strip() if m else solution.strip()

    depth = 0
    start = i
    for j in range(i, len(solution)):
        if solution[j] == "{":
            depth += 1
        elif solution[j] == "}":
            depth -= 1
            if depth == 0:
                return solution[start + 1 : j]
    return solution[start + 1 :]


def _has_boxed_answer_instruction(text: str) -> bool:
    lower = text.lower()
    return "\\boxed" in text and ("answer" in lower or "final" in lower or "last line" in lower)


def _ensure_instruction(text: str) -> str:
    text = text.strip()
    if _has_boxed_answer_instruction(text):
        return text
    return f"{text}\n\n{INSTRUCTION}" if text else INSTRUCTION


def prepare(name, output):
    repo, revision, path, count = SOURCES[name]
    with urlopen(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}", timeout=120) as response:
        contents = response.read()
    if path.endswith('.jsonl'):
        rows = [json.loads(line) for line in contents.splitlines() if line.strip()]
    else:
        import pyarrow.parquet as pq
        rows = pq.read_table(io.BytesIO(contents)).to_pylist()
    if len(rows) != count:
        raise ValueError(f"{repo} has {len(rows)} rows, expected {count}")
    examples = []
    for i, row in enumerate(rows):
        if name == 'dapo':
            examples.append(row)
            continue
        if name == 'math':
            if i in MATH_EXCLUDED:
                continue
            prompt = row['problem'] + ' ' + INSTRUCTION
            answer = _extract_boxed_answer(row['solution'])
        else:
            prompt = _ensure_instruction(row['problem'])
            answer = str(row['answer']).strip()
        examples.append({'prompt': [{'role': 'user', 'content': prompt}], 'label': answer,
                         'extra_info': {'split': 'test' if name in BENCHMARKS else 'train',
                                        'index': i, 'data_source': repo}})
    if name == 'math':
        empty = [row['extra_info']['index'] for row in examples if not row['label']]
        if empty != [5341, 5343]:
            raise ValueError(f'Unexpected empty labels in the MATH training split: {empty}')
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f'{name}.jsonl'
    dest.write_text(''.join(json.dumps(row) + '\n' for row in examples))
    print(f'{dest} ({len(examples)} prompts)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Destination (default WORKSPACE/data/math)')
    add_workspace_option(parser)
    parser.add_argument('--datasets', nargs='+', choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    for name in args.datasets:
        prepare(name, args.output or workspace(args) / 'data/math')
