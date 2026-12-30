"""Outliers: `slices` where the goal and its image may disagree on a few coefficients.

In a goal f(m) q^2 + a few sparse squares, the squares change only a few of the image's
coefficients. Here q is affine with coefficients -1, 0 and 1. The search starts where all variables
but one are zero, with the constants and slopes that leave the fewest terms of the goal there. Then
it fills the other variables one at a time, and an image stays only while it leaves few terms.
"""

import heapq
import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ananta.domains.algebra import Poly

from .core import Budget, Evidence
from .images import (
    FORM_DEGREE,
    FORMS,
    MOST_LEFT,
    ONE,
    VALUES,
    Image,
    Row,
    distinct,
    first_proof,
    independent,
)
from .reach import reach
from .sampled import form_values, sampled

VARIABLES = 4
DEGREE = FORM_DEGREE + 2
SHOWN = 3
OPENINGS = 200
WIDTH = 3
CHOICES = 30
BLOCK = 30_000
FACTORS = ((0, 1), (1, 0), (1, 1), (1, -1))  # q's constant and slope on the first axis


@dataclass(frozen=True)
class Partial:
    """An image filled up to some variables: map x coefficient, and the same for its factor q."""

    form: str
    maps: np.ndarray
    factor: np.ndarray


class Face:
    """The goal where only the variables `live` are nonzero, in that order."""

    def __init__(self, poly: Poly, live: tuple[int, ...]):
        self.space = sampled(len(live), DEGREE)
        self.goal = self.space.coefficients({tuple(p[i] for i in live): c for p, c in poly.items()
                                             if sum(p) == sum(p[i] for i in live)})

    def differs(self, values: np.ndarray) -> np.ndarray:
        """Which coefficients of the goal the images with these values at the points miss."""
        noise = 1e-12 * np.abs(values).max(1, keepdims=True) + 1e-7
        return np.abs(self.goal - values @ self.space.lift) > noise


def _openings(poly: Poly, axis: int, name: str, pairs: np.ndarray, budget: Budget
              ) -> Iterator[tuple[int, Partial]]:
    """Images on one axis, each with the number of the goal's terms it leaves there. The squares
    may have changed the lowest or the highest coefficient, so each is trusted in turn."""
    face = Face(poly, (axis,))
    shown, t = face.goal != 0, face.space.points[:, 1]
    positive = pairs[(pairs >= 0).all(1)]  # each map's sign is free
    for g, e in FACTORS:
        low = form_values(name, *positive.T) - face.goal[0 if g else 2]
        top = form_values(name, *positive.T, 0.0) - face.goal[DEGREE if e else FORM_DEGREE]
        for constants, slopes in ((positive[np.abs(low) < 1e-7], pairs),
                                  (pairs, positive[np.abs(top) < 1e-7])):
            for start in range(0, len(constants) * len(slopes), BLOCK):
                budget.tick()
                at = np.arange(start, min(start + BLOCK, len(constants) * len(slopes)))
                one, two = constants[at % len(constants)], slopes[at // len(constants)]
                a, b = (one[:, [i]] + two[:, [i]] * t for i in (0, 1))
                differs = face.differs(form_values(name, a, b) * (g + e * t)**2)
                for i in np.flatnonzero((~differs & shown).sum(1) >= SHOWN):
                    yield (int(differs[i].sum()),
                           Partial(name, np.column_stack([one[i], two[i]]), np.array([g, e])))


def _filled(partial: Partial, face: Face, pairs: np.ndarray) -> Iterator[tuple[int, Partial]]:
    """Every way to fill the face's last variable that leaves few terms of the goal there."""
    before, last = face.space.points[:, :-1], face.space.points[:, -1]
    a, b = (row @ before.T + np.outer(slopes, last)
            for row, slopes in zip(partial.maps, pairs.T, strict=True))
    values, q = form_values(partial.form, a, b), partial.factor @ before.T
    for e in (0, 1, -1):
        left = face.differs(values * (q + e * last)**2).sum(1)
        for i in np.flatnonzero(left <= MOST_LEFT):
            yield int(left[i]), Partial(partial.form, np.column_stack([partial.maps, pairs[i]]),
                                        np.append(partial.factor, e))


def _best(found: Iterator[tuple[int, Partial]], count: int) -> list[Partial]:
    return [partial for _, partial in sorted(found, key=lambda entry: entry[0])[:count]]


def _images(poly: Poly, values: Row, budget: Budget) -> Iterator[Image]:
    arity = len(next(iter(poly)))
    exact = {float(v): v for v in values}
    pairs = np.array(list(itertools.product(exact, repeat=2)))
    openings = heapq.nsmallest(OPENINGS, ((left, axis, partial) for name in FORMS
                                          for axis in range(arity) for left, partial
                                          in _openings(poly, axis, name, pairs, budget)),
                               key=lambda entry: entry[0])
    budget.trace.append(f"{len(values)} coefficients: {len(openings)} openings")
    faces = {}
    for _, axis, opening in openings:
        order, partials = (axis,), [opening]
        for i in range(arity):
            if i == axis:
                continue
            order = (*order, i)
            if order not in faces:
                faces[order] = Face(poly, order)
            grown = []
            for partial in partials:
                budget.tick()
                grown += _filled(partial, faces[order], pairs)
            partials = _best(grown, WIDTH)
        place = [0, *(1 + order.index(i) for i in range(arity))]
        for partial in partials:
            rows = tuple(tuple(exact[x] for x in row) for row in partial.maps[:, place].tolist())
            q = [Fraction(int(x)) for x in partial.factor[place]]
            square = tuple(tuple(x * y for y in q) for x in q) if any(q[1:]) else ONE
            if independent(rows):
                yield Image(partial.form, rows, square)


def solve(problem: dict, budget: Budget) -> Evidence | None:
    poly = reach(problem, budget, VARIABLES, (FORM_DEGREE, DEGREE))
    if poly is None:
        return None
    choices = ([image] for values in VALUES
               for image in itertools.islice(distinct(_images(poly, values, budget)), CHOICES))
    return first_proof(problem, poly, choices, budget)
