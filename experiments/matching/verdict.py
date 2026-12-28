"""Rules M1 to M3 and what follows from them, read from the answers of finished runs.

    python -m experiments.matching.verdict --runs experiments/matching/out --out VERDICT.json

`--runs` holds one folder for each run, with the `result.json` and `answers.jsonl` that `run`
wrote: P0 and C0, then P1 and P2 or C1 and C2, or `large` for the larger P. Every slice is judged
again. A folder is refused if its record shows another run than its name says, other settings than
the plan registers, or marks that its answers do not give. Needs only the standard library.
"""

import argparse
import json
from pathlib import Path

from ananta.sleb import matching

SETTINGS = {
    "tokens": 75_000_000, "batch_tokens": 6_144, "pad_multiple": 16, "chunk_items": 768,
    "learning_rate": 3e-4, "final_rate": 3e-5, "warmup_steps": 1_000, "weight_decay": 0.1,
    "clip": 1.0, "validate_every": 15_000_000, "checkpoint_every": 5_000_000,
    "first_reading": 51}
SMALL = {"width": 256, "layers": 4, "heads": 4, "context": 2048, "budgets": 6}
LARGE = {"width": 384, "layers": 8, "heads": 6, "context": 2048, "budgets": 6}
RUNS = {f"{arm}{seed}": (arm, seed, SMALL) for arm in matching.ARMS for seed in range(3)} | {
    "large": ("P", 0, LARGE)}


def read(folder: Path, name: str, sets: dict) -> tuple[str, list[dict], dict]:
    """The arm, the answers and the marks of a run."""
    arm, seed, config = RUNS[name]
    found = json.loads((folder / name / "result.json").read_text())
    wanted = SETTINGS | {"arm": arm, "seed": seed, "config": config}
    if found["settings"] != wanted or found["tokens"] < SETTINGS["tokens"]:
        raise ValueError(f"{folder / name} is not the registered run {name}")
    lines = (folder / name / "answers.jsonl").read_text().splitlines()
    rows = list(map(json.loads, lines))
    marks = matching.marks(arm, sets, rows)
    if found["marks"] != marks:
        raise ValueError(f"the answers of {folder / name} do not give the marks of its record")
    return arm, rows, marks


def by_lemma(arm: str, rows: list[dict], sets: dict) -> dict:
    return {label: matching.by_lemma(arm, items, [row for row in rows if row["set"] == label])
            for label, items in sets.items()}


def missed(runs: dict[str, dict], names: tuple[str, ...]) -> str:
    return ", ".join(f"{name} misses {' and '.join(rules)}" for name in names
                     if (rules := [rule for rule in ("M1", "M2", "M3")
                                   if not runs[name][rule]["passes"]]))


def follows(runs: dict[str, dict]) -> str:
    """What section 7 of the plan asks for after these runs."""
    if not {"P0", "C0"} <= runs.keys():
        raise ValueError("the plan reads P0 and C0 together, so both runs must be there")
    passes = {name: mark["passes"] for name, mark in runs.items()}
    if not passes["P0"] and not passes["C0"]:
        if any(runs[name]["M1"]["passes"] for name in ("P0", "C0")):
            return f"stop: {missed(runs, ('P0', 'C0'))}"
        if "large" not in runs:
            return "run the larger P once"
        if passes["large"]:
            return "ask for a go-ahead to confirm the larger P on seeds 1 and 2"
        if runs["large"]["M1"]["passes"]:
            return f"stop: {missed(runs, ('large',))}"
        return "stop asking a small model to write maps"
    arm = "P" if passes["P0"] else "C"
    later = [passes.get(f"{arm}{seed}") for seed in (1, 2)]
    if False in later:
        names = tuple(name for name in (f"{arm}1", f"{arm}2") if name in runs)
        return f"stop: arm {arm} did not repeat its pass, {missed(runs, names)}"
    return f"arm {arm} passes" if all(later) else f"confirm arm {arm} on seeds 1 and 2"


def record(folder: Path) -> dict:
    """The marks of every finished run under `folder`, the next step, and the scores by lemma."""
    sets = matching.sets()
    found = {name: read(folder, name, sets) for name in RUNS
             if (folder / name / "result.json").exists()}
    runs = {name: marks for name, (_, _, marks) in found.items()}
    return {"runs": runs, "next": follows(runs),
            "by_lemma": {name: by_lemma(arm, rows, sets) for name, (arm, rows, _) in found.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found = record(args.runs)
    args.out.write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps({"runs": found["runs"], "next": found["next"]}))


if __name__ == "__main__":
    main()
