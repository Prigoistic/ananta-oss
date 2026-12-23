"""What the best policy that ignores the goal solves on held-in A.affine items.

    PYTHONPATH=src python experiments/sleb_v0/blind_control.py --out blind_control.json

One check proves at most one goal. So a policy that knows an item's variable count and height, but
not its goal, does best by proposing the goals the generator makes most often. This script computes
the exact probability of every goal and counts the validation items that policy solves. A solve
rate near this control says nothing about reading maps off the goal.
"""

import argparse
import itertools
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from ananta.domains import sos
from ananta.domains.algebra import compose, linear
from ananta.rls.statement import statement

BUDGETS = (1, 4, 16, 64)
GROUPS = tuple(itertools.product((2, 3), (1, 2)))


def rows(arity: int, height: int) -> dict[tuple[int, ...], Fraction]:
    """The generator's affine forms, as coefficients then offset, with their probabilities."""
    values = range(-height, height + 1)
    supports = list(itertools.combinations(range(arity), 2))
    weights: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
    for support in supports:
        for drawn in itertools.product(values, repeat=3):
            row = [0] * arity + [drawn[2]]
            for index, coefficient in zip(support, drawn[:2], strict=True):
                row[index] = coefficient or 1
            weights[tuple(row)] += Fraction(1, len(supports) * len(values) ** 3)
    return weights


def independent(one, other, arity: int) -> bool:
    return any(one[i] * other[j] != one[j] * other[i]
               for i in range(arity) for j in range(i + 1, arity))


def ranking(arity: int, height: int) -> list[tuple[tuple, Fraction]]:
    """Every goal of one group with its probability, likeliest first. The forms are even in both
    variables and Motzkin's is symmetric, so one map per orbit is composed."""
    weights = rows(arity, height)
    orbits: dict[tuple, Fraction] = defaultdict(Fraction)
    for a, b in itertools.product(weights, repeat=2):
        if independent(a, b, arity):
            maps = tuple(max(row, tuple(-c for c in row)) for row in (a, b))
            for form in sos.TRAIN_FORMS:
                orbit = tuple(sorted(maps)) if form == "motzkin" else maps
                orbits[form, orbit] += weights[a] * weights[b]
    total = sum(orbits.values())
    goals: dict[tuple, Fraction] = defaultdict(Fraction)
    for (form, maps), weight in orbits.items():
        flat = sos.dehomogenized(sos.FORMS[form])
        image = compose(flat, [linear(list(row), arity) for row in maps], arity)
        goals[key(image)] += weight / total
    return sorted(goals.items(), key=lambda entry: (-entry[1], entry[0]))


def key(poly) -> tuple:
    return tuple(sorted(poly.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(2000, 2008)))
    parser.add_argument("--per-family", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    drawn = defaultdict(list)
    for seed in args.seeds:
        for item in sos.split(sos.generate(seed, args.per_family, ["A.affine"]))["train"]:
            goal = key(statement(item.problem).target)
            drawn[item.knobs["vars"], item.knobs["height"]].append(goal)
    result = {}
    for arity, height in GROUPS:
        ranked = ranking(arity, height)
        place = {goal: index for index, (goal, _) in enumerate(ranked)}
        every = [place[goal] for goal in drawn[arity, height]]
        distinct = [place[goal] for goal in set(drawn[arity, height])]
        result[f"{arity} variables, height {height}"] = {
            "goals": len(ranked),
            "expected_rate": {str(b): float(sum(w for _, w in ranked[:b])) for b in BUDGETS},
            "rate_over_draws": {str(b): sum(p < b for p in every) / len(every) for b in BUDGETS},
            "draws": len(every),
            "validation_items": len(distinct),
            "validation_solved": {str(b): sum(p < b for p in distinct) for b in BUDGETS},
        }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for name, group in result.items():
        print(name, json.dumps(group))


if __name__ == "__main__":
    main()
