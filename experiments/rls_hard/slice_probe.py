"""Can enumeration recover an item's lemma maps one variable at a time, and what would that
leave for a policy to learn?

An application of a lemma f to maps m proves p when p = f(m). Setting variables to zero keeps the
identity, so a map's constant and its coefficient of one variable can be tested on that variable's
axis alone, before the other coefficients are known. Three measurements rest on that:

    solve    enumerate small integer maps slice by slice on the committed items of the six families
             that apply a lemma directly. The kernel proves every answer.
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
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

from ananta.domains import sos
from ananta.rls import VERSION, check_request
from ananta.rls.statement import statement
from ananta.sleb import scored
from ananta.sleb.actions import Step, Use, UseCancel, evidence, replay
from ananta.sleb.library import standard

FAMILIES = ("A.proj", "A.affine", "B.sum", "B.substitution", "C.robinson_proj",
            "C.robinson_affine")
SEEDS = (0, 1, 2)
PER_FAMILY = 8
CAP = 20.0
HEIGHTS = (1, 2, 3)
# (homogeneous lemma, quadratic maps, number of images), tried in this order for every item.
SHAPES = ((False, False, 1), (False, True, 1), (True, False, 1), (False, False, 2),
          (False, False, 3))
AXIS = np.arange(-4, 5)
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


def values(poly, points) -> np.ndarray:
    return sum(int(c) * np.prod(points ** np.array(power), axis=1) for power, c in poly.items())


def form_values(form, maps) -> np.ndarray:
    return sum(int(c) * maps[0] ** i * maps[1] ** j * maps[2] ** k
               for (i, j, k), c in form.items())


def slices(arity: int, quadratic: bool):
    """(the map monomials a slice adds, the variables it leaves free), constants first."""
    def monomial(*places):
        return tuple(places.count(i) for i in range(arity))
    square = (lambda i: (i, i)) if quadratic else (lambda i: (i,))
    yield [monomial(), monomial(*square(0))], [0]
    for i in range(1, arity):
        yield [monomial(*square(i))], [i] if quadratic else list(range(i + 1))
        if quadratic:
            for j in range(i):
                yield [monomial(i, j)], list(range(i + 1)) if j == i - 1 else [j, i]


def search(target, arity, forms, homogeneous, quadratic, height, deadline):
    """Maps with coefficients up to `height` whose images under `forms` sum to `target` on every
    slice, or None. All arithmetic is modulo 2^64, so a true answer is never lost; a false one
    is left for the kernel to refuse."""
    rng = np.random.default_rng(0)
    size = 3 if homogeneous else 2
    plan = []
    for monomials, free in slices(arity, quadratic):
        points = np.zeros((24 if len(free) == 1 else 48, arity), dtype=np.int64)
        for i in free:
            points[:, i] = rng.integers(-3, 4, len(points))
        if len(free) == 1:
            points[:, free[0]] = np.resize(AXIS, len(points))
        weights = rng.integers(1, 2**62, len(points), dtype=np.int64)
        grid = itertools.product(range(-height, height + 1), repeat=len(monomials) * size)
        options = np.array(list(grid), dtype=np.int64).reshape(-1, size, len(monomials))
        if len(monomials) == 2:  # every form is even, so each map's sign is free once
            lead = np.where(options[:, :, 1] != 0, options[:, :, 1], options[:, :, 0])
            options = options[(lead >= 0).all(axis=1)]
        basis = np.stack([np.prod(points ** np.array(m), axis=1) for m in monomials])
        plan.append((monomials, points, weights, (values(target, points) * weights).sum(),
                     options, options @ basis))

    def fill(at, images):
        if time.monotonic() > deadline:
            raise TimeoutError
        if at == len(plan):
            yield images
            return
        monomials, points, weights, want, options, moves = plan[at]
        sums = []
        for form, image in zip(forms, images, strict=True):
            maps = moves + sum((c[:, None] * np.prod(points ** np.array(m), axis=1)
                                for m, c in image.items()), np.zeros((size, 1), dtype=np.int64))
            rows = [maps[:, i] for i in range(size)] + [np.ones_like(maps[:, 0])] * (3 - size)
            sums.append((form_values(form, rows) * weights).sum(axis=1))
        order = np.argsort(sums[-1])
        ranked = sums[-1][order]
        shape = tuple(len(s) for s in sums[:-1])
        need = want - sum(np.ix_(*sums[:-1]), np.int64(0)).ravel() if shape else np.array([want])
        low, high = np.searchsorted(ranked, need), np.searchsorted(ranked, need, "right")
        for head in np.flatnonzero(high > low):
            for tail in order[low[head]:high[head]]:
                picks = (*np.unravel_index(head, shape), tail) if shape else (tail,)
                yield from fill(at + 1, [image | {m: options[p, :, i]
                                                  for i, m in enumerate(monomials)}
                                         for image, p in zip(images, picks, strict=True)])

    return next(fill(0, [{} for _ in forms]), None)


def proved(claim, order, names, images, homogeneous) -> bool:
    """Whether the kernel proves `claim` by the found maps, through SLEB's own actions."""
    library = standard()
    actions = []
    for name, image in zip(names, images, strict=True):
        maps = tuple({tuple(m[order.index(i)] for i in range(len(order))): Fraction(int(c[k]))
                      for m, c in image.items() if c[k]} for k in range(3 if homogeneous else 2))
        pair = sos.BASES[name]
        slot = library.slot((pair.multiplied if homogeneous else pair.affine).id)
        actions.append((UseCancel if homogeneous else Use)(slot, maps))
    steps = replay(claim, actions, library)
    if len(steps) < len(actions) or not (isinstance(steps[-1], Step) and steps[-1].closed):
        return False
    result = check_request({"version": VERSION, "problem": claim.record(),
                            "evidence": evidence(steps, library)})
    return result["verdict"] == "PROVED"


def attempt(problem: dict) -> tuple[bool, float]:
    """Whether the enumeration proves the problem, told nothing about its family, and its time."""
    claim, start = statement(problem), time.monotonic()
    arity = len(claim.variables)
    order = richest_first(claim.target, arity)
    target = reordered(claim.target, order)
    try:
        for height in HEIGHTS:
            for homogeneous, quadratic, count in SHAPES:
                for names in itertools.combinations_with_replacement(sos.FORMS, count):
                    images = search(target, arity, [sos.FORMS[n] for n in names], homogeneous,
                                    quadratic, height, start + CAP)
                    if images and proved(claim, order, names, images, homogeneous):
                        return True, time.monotonic() - start
    except TimeoutError:
        pass
    return False, time.monotonic() - start


def solve(family: str) -> dict:
    tries = [attempt(item.problem) for seed in SEEDS
             for item in sos.generate(seed, PER_FAMILY, [family])]
    times = [seconds for _, seconds in tries]
    return {"items": len(tries), "proved": sum(ok for ok, _ in tries),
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
        return form_values(form, [one, two, np.ones_like(one)])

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
