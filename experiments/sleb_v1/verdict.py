"""Rules G1 to G3, read from the searches of finished runs. The kernel proves every solve again.

    python -m experiments.sleb_v1.verdict --runs experiments/sleb_v1/out --out VERDICT.json

`--runs` holds one folder for each run, named by its arm and seed, with the `result.json` and
`searches.jsonl` that `run` wrote: T0 and H0, and for rule G3 also T1, H1, T2 and H2. A folder is
refused if it is missing, holds another run than its name says, or was not trained and scored as
the redesign registers. Needs only the standard library.
"""

import argparse
import json
from pathlib import Path

from ananta.rls import standing
from ananta.sleb import scored

from . import admit

SEEDS = 3


def settings(folder: Path, arm: str, seed: int) -> dict:
    """What the run in `folder` was trained with, apart from its arm and seed."""
    record = json.loads((folder / "result.json").read_text())
    found = record["settings"]
    given = [found.pop("arm"), found.pop("seed"), found["tokens"], record["ontology"],
             record["new_lemmas"]]
    wanted = [arm, seed, scored.RUN_TOKENS, standing.ANCHOR, admit.ANCHOR]
    if given != wanted:
        raise ValueError(f"{folder} holds the run {given}, and the rules read {wanted}")
    return found


def solved(folder: Path, cases: dict) -> dict:
    """Which cases of each set the run in `folder` solved in its final searches."""
    lines = (folder / "searches.jsonl").read_text().splitlines()
    rows = [row for row in map(json.loads, lines) if row["final"]]
    return {name: scored.solved(mine, {row["id"]: row["proof"] for row in rows
                                       if row["set"] == name})
            for name, mine in cases.items()}


def runs(folder: Path, cases: dict) -> dict[str, list[dict]]:
    """What each run of arms T and H solved: seed 0 alone, or all the seeds once a later one has
    a folder."""
    later = any((folder / f"{arm}{seed}").exists() for arm in "TH" for seed in range(1, SEEDS))
    seeds = range(SEEDS if later else 1)
    trained = [settings(folder / f"{arm}{seed}", arm, seed) for arm in "TH" for seed in seeds]
    if any(other != trained[0] for other in trained):
        raise ValueError(f"the runs in {folder} were not all trained with the same settings")
    return {arm: [solved(folder / f"{arm}{seed}", cases) for seed in seeds] for arm in "TH"}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = {"K": scored.known(scored.validation_items()), "N": scored.new(admit.view())}
    found = runs(args.runs, cases)
    record = scored.verdict(found["T"], found["H"])
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
