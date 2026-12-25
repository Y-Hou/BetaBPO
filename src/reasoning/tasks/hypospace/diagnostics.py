"""HypoSpace tracking metrics and local examples from the same verifier pass."""

import json
import re


def rep4(text):
    words = text.split()
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def is_gibberish(text):
    if not text.strip():
        return True
    non_ascii = sum(not (32 <= ord(c) < 127 or c in "\n\t") for c in text) / len(text)
    return non_ascii > 0.3 or bool(re.search(r"(.)\1{39,}", text, re.S))


def summarize(domain, problems, batch):
    responses = [s.response for s in batch["samples"]]
    reps = [rep4(text) for text in responses]
    summary = {
        "validity": domain["accuracy"],
        "recovery": domain["coverage"],
        "recovery_micro": sum(p["distinct"] for p in problems) / sum(p["admissible"] for p in problems),
        "uniqueness": sum(p["uniqueness"] for p in problems) / len(problems),
        "rep4": sum(reps) / len(reps),
        "repetition": sum(r > 0.5 for r in reps) / len(reps),
        "gibberish": sum(map(is_gibberish, responses)) / len(responses),
    }
    if "truncated" in batch:
        summary["truncated"] = sum(batch["truncated"]) / len(batch["truncated"])
    for k in next(iter(problems))["curve"]:
        summary[f"recovery@{k}"] = sum(p["curve"][k] for p in problems) / len(problems)
    return summary


def save(log, rollout_id, step, details, values):
    folder = log.with_name(log.stem + "_samples")
    folder.mkdir(exist_ok=True)
    with log.with_name(log.stem + "_diag.jsonl").open("a") as stream:
        for name, groups in details.items():
            record = dict(rollout_id=rollout_id, step=step, dataset=name)
            for key in ("rep4", "repetition", "gibberish"):
                record[key] = values[f"eval/{name}/{key}"]
            stream.write(json.dumps(record) + "\n")
            with (folder / f"step{step}_{name}.jsonl").open("w") as samples:
                for (problem_id, _), problem in groups.items():
                    for example in problem["examples"]:
                        samples.write(json.dumps(dict(problem_id=problem_id, **example)) + "\n")
