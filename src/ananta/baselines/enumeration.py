"""Symbolic square peeling with a point filter, in the style of the pilot's filters.

The lexicographically largest monomial of a sum of squares is 2b with a positive coefficient,
where b leads one of the squares. The search peels a square led by b, choosing which cross
terms that square absorbs, and keeps only residuals that stay nonnegative on a fixed grid of
rational points. It uses the SDP baseline's multiplier menu (1 + |x|^2)^k, k = 0, 1, 2.
"""

from fractions import Fraction
from itertools import combinations, product

import numpy as np

from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    cancel_node,
    const_node,
    degree,
    evaluate,
    mul,
    mul_node,
    power,
    scale,
    scale_node,
    sq,
    var,
)

from .core import Budget
from .sdp import MULTIPLIER_POWERS, newton_basis, sphere, target

GRID = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
MAX_POINTS = 512
DROPPED_PARTNERS = 2


def grid(arity: int) -> np.ndarray:
    if len(GRID) ** arity <= MAX_POINTS:
        return np.array(list(product(GRID, repeat=arity)))
    return np.random.default_rng(0).choice(GRID, size=(MAX_POINTS, arity))


def nonnegative_on(poly: Poly, points: np.ndarray) -> bool:
    """Whether no point shows the polynomial below zero. Rounding errors grow with the degree, so
    each value that looks negative is computed again exactly."""
    if not poly:
        return True
    powers = np.array(list(poly), dtype=float)
    coefficients = np.array([float(c) for c in poly.values()])
    values = np.prod(points[:, None, :] ** powers[None, :, :], axis=2) @ coefficients
    low = points[values < -1e-9 * max(1.0, np.abs(coefficients).max())]
    return all(evaluate(poly, tuple(map(Fraction, point))) >= 0 for point in low.tolist())


def _choices(partners: list):
    for dropped in range(min(DROPPED_PARTNERS, len(partners)) + 1):
        for removed in combinations(partners, dropped):
            yield [m for m in partners if m not in removed]


def _peel(residual: Poly, basis, points, budget: Budget):
    if not residual:
        return []
    lead = max(residual)
    if any(e % 2 for e in lead) or residual[lead] < 0:
        return None
    root = tuple(e // 2 for e in lead)
    weight = residual[lead]
    partners = [m for m in basis
                if m < root and tuple(a + b for a, b in zip(root, m, strict=True)) in residual]
    for chosen in _choices(partners):
        budget.tick()
        square = {root: Fraction(1)}
        for m in chosen:
            square[m] = residual[tuple(a + b for a, b in zip(root, m, strict=True))] / (2 * weight)
        rest = add(residual, scale(mul(square, square), -weight))
        if not nonnegative_on(rest, points):
            continue
        found = _peel(rest, basis, points, budget)
        if found is not None:
            return [(weight, square), *found]
    return None


def _solve(problem: dict, budget: Budget, powers: tuple[int, ...]) -> dict | None:
    arity, poly = target(problem)
    if not poly or degree(poly) % 2:
        return None
    points = grid(arity)
    if not nonnegative_on(poly, points):
        return None
    for k in powers:
        lifted = mul(power(sphere(arity), k, arity), poly)
        squares = _peel(lifted, newton_basis(lifted), points, budget)
        if squares is None:
            continue
        tree = add_node(*(scale_node(w, sq(q)) for w, q in squares))
        if k:
            ball = add_node(const_node(1), *(sq(var(i, arity)) for i in range(arity)))
            tree = cancel_node(mul_node(*([ball] * k)), tree, poly)
        evidence = {"kind": "proof", "lemmas": [], "tree": tree}
        if budget.check(problem, evidence)["verdict"] == "PROVED":
            return evidence
    return None


def solve(problem: dict, budget: Budget) -> dict | None:
    return _solve(problem, budget, MULTIPLIER_POWERS)


def squares(problem: dict, budget: Budget) -> dict | None:
    """The same search for squares that add up to the goal itself, without a multiplier."""
    return _solve(problem, budget, (0,))
