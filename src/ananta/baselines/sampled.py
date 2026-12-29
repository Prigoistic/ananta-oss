"""Polynomials as values at fixed points, so that thousands of lemma images compare in one step."""

import functools

import numpy as np

from ananta.domains import sos
from ananta.domains.algebra import Poly, monomials

# Every form is even in each variable: f(a, b, w) by its exponents of a^2, b^2 and w^2.
HALVED = {name: {tuple(e // 2 for e in power): float(c) for power, c in sos.FORMS[name].items()}
          for name in sos.TRAIN_FORMS}
SPARE_POINTS = 60


def form_values(name: str, a: np.ndarray, b: np.ndarray, w=1.0) -> np.ndarray:
    """The form at (a, b, w), and with w = 1 the affine form at (a, b), over whole arrays."""
    a, b, w = a * a, b * b, w * w
    return sum(c * a**i * b**j * w**k for (i, j, k), c in HALVED[name].items())


def form_sums(name: str, a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The affine form's weighted sum over points, for every row of `a` with every row of `b`."""
    a, b = a * a, b * b
    return sum(c * (a**i * weights) @ (b**j).T for (i, j, _), c in HALVED[name].items())


class Sampled:
    """The polynomials in `arity` variables up to degree `top`, told apart by their values.

    A row of `points` is a point with a leading 1, so `points @ row` evaluates an affine map given
    as its constant and coefficients. `values @ lift` turns values at the points back into
    coefficients, in the order of `powers`."""

    def __init__(self, arity: int, top: int):
        self.powers = monomials(arity, top)
        if arity == 1:
            free = 1.2 * np.cos(np.pi * (np.arange(top + 1) + 0.5) / (top + 1))[:, None]
        else:
            count = len(self.powers) + SPARE_POINTS
            free = np.random.default_rng(0).uniform(-1.3, 1.3, (count, arity))
        self.points = np.hstack([np.ones((len(free), 1)), free])
        self.lift = np.linalg.pinv(self.values(self.powers)).T

    def values(self, basis: list[tuple[int, ...]]) -> np.ndarray:
        """These monomials at the points, as point x monomial."""
        return np.prod(self.points[:, None, 1:] ** np.array(basis)[None], axis=2)

    def coefficients(self, poly: Poly) -> np.ndarray:
        return np.array([float(poly.get(power, 0)) for power in self.powers])


sampled = functools.cache(Sampled)
