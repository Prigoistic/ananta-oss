"""Plane: a goal f(m) q^2 + s^2 is exactly s^2 wherever its affine factor q is zero.

So the goal's square root on the plane q = 0 shows s there up to sign, and the goal's slope across
the plane shows the slope of s. The search takes every q with coefficients -1, 0 and 1, and every s
of three monomials with coefficients up to 2 that agrees with both. What s^2 leaves of the goal is
then q^2 times a bare image, and the `lemma` baseline reads its maps off, whatever their fractions.
"""

import itertools
import math
from collections.abc import Iterator
from fractions import Fraction

import numpy as np

from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    compose,
    linear,
    monomials,
    mul,
    mul_node,
    problem,
    scale,
    sq,
    var,
)

from . import enumeration, lemma
from .core import Budget, Evidence, attempt_part
from .images import FORM_DEGREE
from .reach import reach

VARIABLES = 4
DEGREE = FORM_DEGREE + 2
COEFFICIENTS = (-2, -1, 1, 2)


def _square_root(poly: Poly) -> Poly | None:
    """The polynomial whose square this is, by its terms from the largest down."""
    lead = max(poly)
    top = poly[lead]
    if top < 0 or any(e % 2 for e in lead):
        return None
    ends = (math.isqrt(top.numerator), math.isqrt(top.denominator))
    if (ends[0]**2, ends[1]**2) != (top.numerator, top.denominator):
        return None
    lead = tuple(e // 2 for e in lead)
    root = {lead: Fraction(*ends)}
    while rest := add(poly, scale(mul(root, root), -1)):
        largest = max(rest)
        power = tuple(a - b for a, b in zip(largest, lead, strict=True))
        if min(power) < 0 or power >= min(root):
            return None
        root[power] = rest[largest] / (2 * root[lead])
    return root


def _with(poly: Poly, axis: int, line: Poly) -> Poly:
    """The polynomial with an affine form in place of one variable."""
    arity = len(next(iter(poly)))
    axes = [var(i, arity) for i in range(arity)]
    axes[axis] = line
    return compose(poly, axes, arity)


def _layers(poly: Poly, axis: int) -> tuple[Poly, Poly]:
    """The terms without a variable, and those linear in it."""
    return tuple({power: c for power, c in poly.items() if power[axis] == e} for e in (0, 1))


def _sparse(root: Poly, slope: Poly, axis: int, line: Poly) -> Iterator[Poly]:
    """Every s of three monomials that equals `root` where the variable `axis` is zero and has
    `slope` / (2 `root`) as its slope there, once `line` stands in place of that variable. Random
    weights make one number of what a term shows, and the third supplies what two others lack."""
    arity = len(next(iter(line)))
    powers = monomials(arity, DEGREE)
    weights = dict(zip(powers, np.random.default_rng(0).normal(size=len(powers)), strict=True))

    def number(*shown: Poly) -> float:
        return sum(float(c) * weights[power] for poly in shown for power, c in poly.items())

    terms = [{power: Fraction(c)} for power in monomials(arity, DEGREE // 2) for c in COEFFICIENTS]
    layers = [_layers(_with(term, axis, line), axis) for term in terms]
    numbers = np.array([number(bare, mul(scale(root, 2), across)) for bare, across in layers])
    place = np.arange(len(terms)) // len(COEFFICIENTS)
    first, second = np.nonzero(place[:, None] < place)
    need, ranked = number(root, slope) - numbers[first] - numbers[second], np.argsort(numbers)
    low, high = (np.searchsorted(numbers, need + slack, sorter=ranked) for slack in (-1e-9, 1e-9))
    for i in np.flatnonzero(high > low):
        for third in ranked[low[i]:high[i]]:
            if place[third] > place[second[i]]:
                yield terms[first[i]] | terms[second[i]] | terms[third]


def _splits(poly: Poly, budget: Budget) -> Iterator[tuple[Poly, Poly, Poly]]:
    """(image, q, s) with the goal equal to image * q^2 + s^2."""
    arity = len(next(iter(poly)))
    for row in itertools.product((-1, 0, 1), repeat=arity + 1):
        budget.tick()
        axis = next((i for i in range(arity) if row[i]), None)
        if axis is None or row[axis] < 0:
            continue
        factor = linear(row, arity)
        others = add(var(axis, arity), scale(factor, -1))
        shown = _with(poly, axis, others)
        root = _square_root(shown) if shown else None
        if root is None:
            continue
        line = add(var(axis, arity), others)
        moved = _with(poly, axis, line)  # the variable `axis` now stands for q
        for square in _sparse(root, _layers(moved, axis)[1], axis, line):
            budget.tick()
            other = _with(square, axis, line)
            rest = add(moved, scale(mul(other, other), -1))
            if rest and min(power[axis] for power in rest) >= 2:
                bare = {(*power[:axis], power[axis] - 2, *power[axis + 1:]): c
                        for power, c in rest.items()}
                yield _with(bare, axis, factor), factor, square


def solve(goal: dict, budget: Budget) -> Evidence | None:
    poly = reach(goal, budget, VARIABLES, (DEGREE,))
    if poly is None:
        return None
    grid = enumeration.grid(len(goal["variables"]))
    for image, factor, square in _splits(poly, budget):
        if not enumeration.nonnegative_on(image, grid):
            continue
        budget.trace.append("a square gives away a factor")
        found = attempt_part(lemma.solve, problem(goal["variables"], image), budget)
        if found.verdict == "PROVED":
            tree = add_node(mul_node(found.evidence["tree"], sq(factor)), sq(square))
            evidence = {**found.evidence, "tree": tree}
            if budget.check(goal, evidence)["verdict"] == "PROVED":
                return evidence
    return None
