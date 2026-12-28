"""The goal-blind control on held-in A.affine items: what a fixed list of guesses solves.

One check proves at most one goal. So for an item of a known variable count and height, the best
list of proposals written down without seeing the goal proves the goals the generator makes most
often. `ranking` gives every goal's exact chance, and `table` counts the items that list solves
within each budget. A solve rate near this control says nothing about reading maps off the goal.

The control does not bound a blind policy that remembers what the checker answered: whether a step
leaves a dead residual says something about the goal too. The S1 policy draws each sample from the
state alone, so it cannot carry an answer from one sample to the next.
"""

import itertools
import math
from collections import defaultdict
from fractions import Fraction
from functools import cache

from ananta.domains import sos
from ananta.domains.algebra import compose, linear
from ananta.rls.statement import statement

from . import scored

GROUPS = tuple(sorted({(knobs["vars"], knobs["height"]) for knobs in sos.train_knobs("A.affine")}))


def _rows(arity: int, height: int) -> dict[tuple[int, ...], Fraction]:
    """The generator's affine forms, as coefficients then offset, with their chances."""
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


def _independent(one, other, arity: int) -> bool:
    return any(one[i] * other[j] != one[j] * other[i]
               for i in range(arity) for j in range(i + 1, arity))


def key(poly) -> tuple:
    """A goal polynomial as a hashable value."""
    return tuple(sorted(poly.items()))


@cache
def ranking(arity: int, height: int) -> list[tuple[tuple, Fraction]]:
    """Every goal of one size with its chance, likeliest first. The forms are even in both
    variables and Motzkin's is symmetric, so one map per orbit is composed."""
    weights = _rows(arity, height)
    orbits: dict[tuple, Fraction] = defaultdict(Fraction)
    for a, b in itertools.product(weights, repeat=2):
        if _independent(a, b, arity):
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


def tail(chances: list[float], above: float) -> float:
    """The chance that more than `above` of independent trials succeed."""
    counts = [1.0]
    for chance in chances:
        counts = [(counts[k] if k < len(counts) else 0.0) * (1 - chance)
                  + (counts[k - 1] * chance if k else 0.0) for k in range(len(counts) + 1)]
    return math.fsum(share for solved, share in enumerate(counts) if solved > above)


def table(items) -> dict:
    """The control on held-in A.affine `items`. Under "groups", by each size the items have: the
    number of goals, the chance that a fresh item's goal is among the `budget` likeliest, and how
    many of the items are. Under "gate", the same for the items the stop rule reads, with the
    chance that guessing passes the rule on as many fresh items."""
    groups, gate = {}, []
    for arity, height in sorted({(item.knobs["vars"], item.knobs["height"]) for item in items}):
        ranked = ranking(arity, height)
        place = {goal: index for index, (goal, _) in enumerate(ranked)}
        chance = {budget: float(sum(share for _, share in ranked[:budget]))
                  for budget in scored.BUDGETS}
        mine = [item for item in items
                if (item.knobs["vars"], item.knobs["height"]) == (arity, height)]
        places = [place[key(statement(item.problem).target)] for item in mine]
        groups[scored.size({"vars": arity, "height": height})] = {
            "goals": len(ranked),
            "expected_rate": {str(budget): chance[budget] for budget in scored.BUDGETS},
            "items": len(mine),
            "solved": _within(places)}
        gate += [(at, chance) for item, at in zip(mine, places, strict=True)
                 if scored.gated(item)]
    most = scored.BUDGETS[-1]
    return {"groups": groups,
            "gate": {"items": len(gate),
                     "expected_rate": {str(budget): math.fsum(chance[budget] for _, chance in gate)
                                       / len(gate) for budget in scored.BUDGETS if gate},
                     "solved": _within([at for at, _ in gate]),
                     "threshold": scored.THRESHOLD,
                     "chance_of_passing": tail([chance[most] for _, chance in gate],
                                               scored.THRESHOLD * len(gate))}}


def _within(places: list[int]) -> dict[str, int]:
    return {str(budget): sum(at < budget for at in places) for budget in scored.BUDGETS}
