"""Counterexample search: a small rational grid, then seeded local minimization and rounding."""

from collections.abc import Iterable, Iterator
from fractions import Fraction
from itertools import product

import numpy as np
import scipy.optimize

from ananta.domains.algebra import Poly, encode, evaluate

from .core import Budget
from .sdp import target

GRID = tuple(Fraction(n, d) for n, d in ((0, 1), (1, 1), (-1, 1), (2, 1), (-2, 1), (1, 2),
                                         (-1, 2)))
MAX_GRID = 4096
DENOMINATORS = (1, 2, 10, 100, 1000, 10**4, 10**6)
LOCAL_SEARCHES = 64


def _numeric(poly):
    powers = np.array(list(poly), dtype=float)
    coefficients = np.array([float(c) for c in poly.values()])

    def value(x):
        return float(np.prod(x[None, :] ** powers, axis=1) @ coefficients)

    def gradient(x):
        out = np.empty(len(x))
        for i in range(len(x)):
            lowered = powers.copy()
            lowered[:, i] = np.maximum(lowered[:, i] - 1, 0)
            out[i] = (np.prod(x[None, :] ** lowered, axis=1) * powers[:, i]) @ coefficients
        return out

    return value, gradient


def _evidence(names, point):
    return {"kind": "counterexample",
            "point": {n: encode(x) for n, x in zip(names, point, strict=True)}}


def local_minima(poly: Poly, starts: Iterable[np.ndarray], budget: Budget
                 ) -> Iterator[scipy.optimize.OptimizeResult]:
    """Where BFGS ends from each start, unless the value there is not finite."""
    value, gradient = _numeric(poly)
    for start in starts:
        budget.tick()
        result = scipy.optimize.minimize(value, start, jac=gradient, method="BFGS",
                                         options={"maxiter": 200})
        if np.isfinite(result.fun):
            yield result


def negative_point(poly: Poly, budget: Budget, searches: int) -> tuple[Fraction, ...] | None:
    """A rational point where a nonzero goal is negative, from seeded local minimization."""
    starts = np.random.default_rng(0).normal(0, 1.5, (searches, len(next(iter(poly)))))
    for result in local_minima(poly, starts, budget):
        if result.fun >= 0:
            continue
        for denominator in DENOMINATORS:
            point = tuple(Fraction(float(x)).limit_denominator(denominator) for x in result.x)
            if evaluate(poly, point) < 0:
                return point
    return None


def solve(problem: dict, budget: Budget) -> dict | None:
    arity, poly = target(problem)
    if not poly:
        return None
    names = problem["variables"]
    if len(GRID) ** arity <= MAX_GRID:
        for point in product(GRID, repeat=arity):
            if evaluate(poly, point) < 0:
                return _evidence(names, point)
        budget.tick()
    point = negative_point(poly, budget, LOCAL_SEARCHES)
    return _evidence(names, point) if point else None
