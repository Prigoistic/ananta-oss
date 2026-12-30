"""Sums "lemma images times squares, plus squares", searched by semidefinite programming.

For a goal p of degree 2d and images f_c(m_c), `Cone.solve` looks for

    p = sum over c of f_c(m_c) * b^T S_c b  +  z^T Q z

with S_c and Q positive semidefinite, z the monomials up to degree d and b those that fit beside an
image. It maximises the least eigenvalue of Q, the margin. A negative margin says that there is no
such sum. Its dual is then a linear functional y with y(p) < 0 <= y(q^2) for every q, so another
image f(m) can help only if y(f(m) q^2) < 0 for some q, which is one small eigenvalue. `generate`
adds the images that a price function finds this way until there is such a sum.
"""

import itertools
import math
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction

import cvxpy as cp
import numpy as np

from ananta.domains.algebra import Poly, degree, ldl, monomials

from .core import Budget
from .images import FORM_DEGREE, MOST_SQUARES, Image, distinct
from .sampled import sampled

FEASIBLE = -1e-7
DENOMINATORS = (1, 60, 2**10)


@dataclass(frozen=True)
class Solution:
    """The margin, the dual y as a weight for each sample point, and the matrices S_c."""

    margin: float
    dual: np.ndarray
    multipliers: list[np.ndarray]

    @property
    def feasible(self) -> bool:
        return self.margin > FEASIBLE


class Cone:
    def __init__(self, poly: Poly):
        arity, top = len(next(iter(poly))), degree(poly)
        self.space = sampled(arity, top)
        self.place = {power: i for i, power in enumerate(self.space.powers)}
        self.half = monomials(arity, top // 2)
        self.beside = monomials(arity, (top - FORM_DEGREE) // 2)
        self.size = float(max(map(abs, poly.values())))
        self.goal = self.space.coefficients(poly) / self.size
        self.gram = self._products({(0,) * arity: Fraction(1)}, self.half)

    def _products(self, poly: Poly, basis: list[tuple[int, ...]]) -> np.ndarray:
        """The coefficients of poly * b_i * b_j, as coefficient x pair."""
        out = np.zeros((len(self.place), len(basis) ** 2))
        for column, (a, b) in enumerate(itertools.product(basis, repeat=2)):
            for power, c in poly.items():
                out[self.place[tuple(map(sum, zip(power, a, b, strict=True)))], column] = float(c)
        return out

    def solve(self, images: list[Image], budget: Budget) -> Solution | None:
        """The best sum over these images, or None if the solver has no answer."""
        gram = cp.Variable((len(self.half),) * 2, symmetric=True)
        margin = cp.Variable()
        limits = [gram - margin * np.eye(len(self.half)) >> 0, margin <= 1]
        total, weights, sizes = self.gram @ cp.vec(gram, order="C"), [], []
        for image in images:
            column = self._products(image.poly, self.beside)
            weights.append(cp.Variable((len(self.beside),) * 2, symmetric=True))
            sizes.append(np.abs(column).max())
            limits.append(weights[-1] >> 0)
            total = total + column / sizes[-1] @ cp.vec(weights[-1], order="C")
        match = total == self.goal
        search = cp.Problem(cp.Maximize(margin), [*limits, match])
        budget.tick()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                search.solve(solver=cp.CLARABEL, time_limit=max(budget.left(), 0.01))
            except cp.error.SolverError:
                return None
        budget.tick()
        if search.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return None
        dual = match.dual_value * np.sign(match.dual_value[0])  # so that y(1) > 0
        return Solution(float(margin.value), self.space.lift @ dual,
                        [w.value * self.size / s for w, s in zip(weights, sizes, strict=True)])


def rounded(images: list[Image], solution: Solution) -> Iterator[list[Image]]:
    """The images with their S rounded ever finer, for each rounding that stays semidefinite."""
    tried: list[list[Image]] = []
    for denominator in DENOMINATORS:
        choice = []
        for image, weight in zip(images, solution.multipliers, strict=True):
            matrix = tuple(tuple(Fraction(x).limit_denominator(denominator) for x in row)
                           for row in weight.tolist())
            if any(map(any, matrix)):
                choice.append(replace(image, multiplier=matrix))
        if (choice and choice not in tried
                and all(ldl(list(map(list, image.multiplier))) for image in choice)):
            tried.append(choice)
            yield choice


def generate(poly: Poly, budget: Budget,
             price: Callable[[Cone, np.ndarray, Budget], list[Image]]) -> Iterator[list[Image]]:
    """Images whose sum, times squares and plus squares, comes numerically close to the goal: all
    that were priced so far, then each on its own, the heaviest first."""
    arity = len(next(iter(poly)))
    size = math.comb(arity + degree(poly) // 2, arity)
    if size > MOST_SQUARES:
        budget.trace.append(f"out of reach: a Gram matrix over {size} monomials")
        return
    cone, images = Cone(poly), []
    alone: set[Image] = set()
    while found := cone.solve(images, budget):
        if found.feasible:
            yield from rounded(images, found)
            for i in sorted(range(len(images)), key=lambda i: -np.trace(found.multipliers[i])):
                if images[i] not in alone:
                    alone.add(images[i])
                    single = cone.solve([images[i]], budget)
                    if single and single.feasible:
                        yield from rounded([images[i]], single)
        joined = list(distinct([*images, *price(cone, found.dual, budget)]))
        if len(joined) == len(images):
            budget.trace.append(f"no other image helps the {len(images)} found")
            return
        images = joined
    budget.trace.append(f"no numeric answer with {len(images)} images")
