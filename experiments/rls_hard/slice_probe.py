"""What do checked slices leave for a policy to learn?

The registered baseline `slices_all` (src/ananta/baselines/slices.py) recovers an item's lemma maps
one variable at a time, because a goal and its lemma application still agree where the other
variables are zero. Three measurements rest on that:

    solve    the baseline on the committed items of the six families that apply a lemma directly.
    blind    how many S1 gate items a policy that never reads the goal could solve with such checks.
             An upper bound: it knows the item's size, plays the likeliest slices first and never
             follows a wrong one.
    reader   how many a policy solves that proposes, in random order, only maps that fit the axis.

Needs the baselines extra: pip install -e '.[baselines]'.

    python -m experiments.rls_hard.slice_probe --out experiments/rls_hard/slice_probe.json
"""

import argparse
import itertools
import json
import platform
import random
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ananta.baselines import BASELINES, Budget, attempt
from ananta.baselines.slices import AXIS, values
from ananta.domains import sos
from ananta.rls.statement import statement
from ananta.sleb import scored

FAMILIES = ("A.proj", "A.affine", "B.sum", "B.substitution", "C.robinson_proj",
            "C.robinson_affine")
SEEDS = (0, 1, 2)
PER_FAMILY = 8
CAP = 20.0
BUDGETS = (2, 3, 4, 8, 16, 32, 64)
BLIND_DRAWS = 30_000
READER_RUNS = 10


def richest_first(target, arity: int) -> list[int]:
    """The variables, the one whose axis keeps the most terms first."""
    def terms(i):
        return sum(all(not e or j == i for j, e in enumerate(power)) for power in target)
    return sorted(range(arity), key=lambda i: -terms(i))


def reordered(target, order) -> dict:
    return {tuple(power[i] for i in order): value for power, value in target.items()}


def solve(family: str) -> dict:
    tries = [attempt(BASELINES["slices_all"], item.problem, Budget(CAP)) for seed in SEEDS
             for item in sos.generate(seed, PER_FAMILY, [family])]
    times = [t.seconds for t in tries]
    return {"items": len(tries), "proved": sum(t.verdict == "PROVED" for t in tries),
            "median_seconds": round(statistics.median(times), 3),
            "max_seconds": round(max(times), 3)}


def gate() -> list:
    return [item for item in scored.validation_items()["A.affine"] if scored.gated(item)]


def nested(target, arity: int) -> list[tuple]:
    """What the goal shows on its richest variable, then with each next one, as hashable values."""
    moved = reordered(target, richest_first(target, arity))
    return [tuple(sorted((p, c) for p, c in moved.items() if not any(p[i + 1:])))
            for i in range(arity)]


def blind(arity: int) -> list[int]:
    """The checks each gate item of `arity` variables costs a policy that plays slices in the
    order of their frequency in `BLIND_DRAWS` draws of the generator at the item's size."""
    rng = random.Random(f"slice_probe.blind:{arity}")
    knobs = [k for k in sos.train_knobs("A.affine") if (k["vars"], k["height"]) == (arity, 2)]
    seen: dict = defaultdict(Counter)
    for _ in range(BLIND_DRAWS):
        try:
            problem, _, _ = sos.build("A.affine", rng, rng.choice(knobs))
        except sos.Reject:
            continue
        shown = nested(statement(problem).target, arity)
        for before, after in zip([None, *shown], shown, strict=False):
            seen[before][after] += 1
    place = {before: {after: i + 1 for i, (after, _) in enumerate(counts.most_common())}
             for before, counts in seen.items()}
    costs = []
    for item in gate():
        if item.knobs["vars"] == arity:
            shown = nested(statement(item.problem).target, arity)
            costs.append(sum(place.get(before, {}).get(after, 10**6)
                             for before, after in zip([None, *shown], shown, strict=False)))
    return costs


def reader() -> dict:
    """The expected solves on the gate of a policy whose every proposal fits the axis it is
    shown, tested on all variables filled so far, at one check a proposal."""
    grid = np.arange(-2, 3)
    firsts = np.array(list(itertools.product(grid, repeat=4)))
    lead = np.where(firsts[:, 1::2] != 0, firsts[:, 1::2], firsts[:, ::2])
    firsts = firsts[(lead >= 0).all(axis=1)]
    nexts = np.array(list(itertools.product(grid, repeat=2)))
    rng, points = random.Random(0), np.random.default_rng(1).integers(-3, 4, (60, 3))
    solved, fits = Counter(), []

    def image(form, one, two):
        return values(form, np.stack([one, two, np.ones_like(one)], axis=-1))

    for item in gate():
        claim = statement(item.problem)
        arity = len(claim.variables)
        target = reordered(claim.target, richest_first(claim.target, arity))
        axes = [values(target, np.outer(AXIS, np.eye(arity, dtype=int)[i])) for i in range(arity)]
        faces = [np.where(np.arange(arity) <= i, points[:, :arity], 0) for i in range(arity)]
        starts = [(form, row) for form in sos.FORMS.values() for row in firsts[
            (image(form, firsts[:, [0]] + firsts[:, [1]] * AXIS,
                   firsts[:, [2]] + firsts[:, [3]] * AXIS) == axes[0]).all(axis=1)]]
        fits.append(len(starts))
        for _ in range(READER_RUNS):
            checks = 0

            def fill(at, form, constants, columns, target=target, axes=axes, faces=faces,
                     arity=arity):
                nonlocal checks
                if at == arity:
                    return True
                fit = (image(form, constants[0] + nexts[:, [0]] * AXIS,
                             constants[1] + nexts[:, [1]] * AXIS) == axes[at]).all(axis=1)
                for column in rng.sample(list(nexts[fit]), int(fit.sum())):
                    checks += 1
                    chosen = np.array([*columns, column])
                    one, two = (faces[at][:, :at + 1] @ chosen + constants).T
                    if ((image(form, one, two) == values(target, faces[at])).all()
                            and fill(at + 1, form, constants, chosen)):
                        return True
                return False

            for form, row in rng.sample(starts, len(starts)):
                checks += 1
                if fill(1, form, row[[0, 2]], [row[[1, 3]]]):
                    break
            else:
                raise AssertionError(f"no maps fit gate item {item.id}")
            solved.update(b for b in BUDGETS if checks <= b)
    return {"solved": {str(b): round(solved[b] / READER_RUNS, 1) for b in BUDGETS},
            "first_slices_that_fit": {"median": statistics.median(fits), "max": max(fits)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    with ProcessPoolExecutor(4) as pool:
        read = pool.submit(reader)
        guesses = [pool.submit(blind, arity) for arity in (3, 2)]
        families = dict(zip(FAMILIES, pool.map(solve, FAMILIES), strict=True))
        costs = [cost for guess in guesses for cost in guess.result()]
        record = {"machine": platform.machine(), "cap_seconds": CAP, "solve": families,
                  "gate_items": len(costs),
                  "blind_upper_bound": {str(b): sum(c <= b for c in costs) for b in BUDGETS},
                  "reader": read.result()}
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
