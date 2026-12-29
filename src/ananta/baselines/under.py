"""Every pair of maps whose lemma image lies under a goal, for a list of coefficients.

If f(m) <= p everywhere, the same holds where some variables are zero, and there only the maps'
coefficients of the other variables matter. So the maps grow one variable at a time, and a partial
map that rises above the goal at one point is dropped with all that would grow from it. The
constant takes part as variable 0: a goal p of degree d is read as the form w^d p(x / w), and an
image as f(a, b, w) w^(d - 6).
"""

import itertools
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ananta.domains.algebra import Poly, degree

from . import refute
from .core import Budget
from .images import FORM_DEGREE
from .sampled import form_values

SAMPLES = 300
MINIMA = 24
TRIALS = 2_000
SHARPEST = 8
BLOCK = 20_000
# A list of coefficients with a larger join or more maps is given up. Both bound time and memory.
MOST_JOINED = 100_000_000
MOST_MAPS = 30_000


@dataclass(frozen=True)
class Face:
    """Points with some variables only, as point x variable, and the goal there, rounded up."""

    points: np.ndarray
    w: np.ndarray
    spare: int
    ceiling: np.ndarray

    def heights(self, name: str, a: np.ndarray, b: np.ndarray, at=slice(None)) -> np.ndarray:
        """Images on the goal's scale, from their maps' values at the points `at`."""
        return form_values(name, a, b, self.w[at]) * self.w[at] ** self.spare


class Goal:
    """A goal's faces, each with random points and the goal's local minima on it."""

    def __init__(self, poly: Poly, budget: Budget):
        self.arity, self.degree, self.budget = len(next(iter(poly))), degree(poly), budget
        self.form = {(self.degree - sum(power), *power): c for power, c in poly.items()}
        self.known: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    def face(self, live: tuple[int, ...]) -> Face:
        """The face where only these variables may be nonzero, its points in their order."""
        key = tuple(sorted(live))
        if key not in self.known:
            self.known[key] = self._low(key)
        points, ceiling = self.known[key]
        w = points[:, 0] if 0 in key else np.zeros(len(points))
        return Face(points[:, [key.index(i) for i in live]], w, self.degree - FORM_DEGREE, ceiling)

    def _low(self, key: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        shown = {tuple(power[i] for i in key): c for power, c in self.form.items()
                 if sum(power[i] for i in key) == self.degree}
        powers = np.array(list(shown), dtype=int).reshape(-1, len(key))
        coefficients = np.array([float(c) for c in shown.values()])

        def terms(points: np.ndarray) -> np.ndarray:
            return np.prod(points[:, None] ** powers[None], axis=2) * coefficients

        points = np.random.default_rng(0).normal(size=(SAMPLES, len(key)))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        lowest = points[np.argsort(terms(points).sum(1))[:MINIMA]]
        for j in range(len(key)) if shown and len(key) > 1 else ():
            chart = {power[:j] + power[j + 1:]: c for power, c in shown.items()}
            starts = lowest[np.abs(lowest).argmax(1) == j]
            starts = np.delete(starts, j, 1) / starts[:, [j]]
            for end in refute.local_minima(chart, starts, self.budget):
                point = np.insert(end.x, j, 1.0)
                points = np.vstack([points, point / np.linalg.norm(point)])
        parts = terms(points)
        return points, parts.sum(1) + 1e-12 * np.abs(parts).sum(1) + 1e-14


class Join:
    """Partial maps with every step of one more variable, tested on the face that shows both."""

    def __init__(self, name: str, maps: np.ndarray, steps: np.ndarray, face: Face):
        self.name, self.maps, self.steps, self.face = name, maps, steps, face
        self.size = len(maps) * len(steps)
        rng = np.random.default_rng(0)
        above = self._above(rng.integers(len(maps), size=TRIALS),
                            rng.integers(len(steps), size=TRIALS))
        self.expected = self.size * (~above.any(1)).mean()
        self.sharpest: list[int] = []
        alive = np.ones(TRIALS, dtype=bool)
        for _ in range(SHARPEST):
            self.sharpest.append(int(above[alive].sum(0).argmax()))
            alive &= ~above[:, self.sharpest[-1]]

    def _above(self, i: np.ndarray, j: np.ndarray, at=slice(None)) -> np.ndarray:
        """Whether map i with step j rises above the goal, as pair x point."""
        points = self.face.points[at]
        a, b = (self.maps[i, side] @ points[:, :-1].T
                + self.steps[j, side, None] * points[:, -1] for side in (0, 1))
        return self.face.heights(self.name, a, b, at) > self.face.ceiling[at]

    def survivors(self, budget: Budget) -> np.ndarray:
        """The grown maps that stay under the goal at every point."""
        grown, first = [np.zeros((0, 2, self.maps.shape[2] + 1))], self.sharpest[0]
        point, count = self.face.points[first], max(1, BLOCK // len(self.steps))
        for start in range(0, len(self.maps), count):
            budget.tick()
            a, b = (np.add.outer(self.maps[start:start + count, side] @ point[:-1],
                                 self.steps[:, side] * point[-1]) for side in (0, 1))
            i, j = np.nonzero(self.face.heights(self.name, a, b, first)
                              <= self.face.ceiling[first])
            i += start
            for at in (self.sharpest[1:], slice(None)):
                under = ~self._above(i, j, at).any(1)
                i, j = i[under], j[under]
            grown.append(np.concatenate([self.maps[i], self.steps[j, :, None]], 2))
        return np.concatenate(grown)


def maps_under(name: str, goal: Goal, values: Iterable[float], budget: Budget
               ) -> np.ndarray | None:
    """The pairs with these coefficients, as pair x map x (constant, coefficients), or None if a
    step has too many to go on."""
    pairs = np.array(list(itertools.product(values, repeat=2)))
    empty, variables = np.zeros((1, 2, 0)), range(goal.arity + 1)
    alone = [Join(name, empty, pairs, goal.face((i,))).survivors(budget)[:, :, 0]
             for i in variables]
    live = (min(variables, key=lambda i: len(alone[i])),)
    maps = alone[live[0]][:, :, None]
    maps = maps[(maps >= 0).all((1, 2))]  # each map's sign is free
    while len(live) <= goal.arity and len(maps):
        joins = {i: Join(name, maps, alone[i], goal.face((*live, i)))
                 for i in variables if i not in live}
        best = min(joins, key=lambda i: (joins[i].expected, joins[i].size))
        if joins[best].size > MOST_JOINED or joins[best].expected > MOST_MAPS:
            return None
        maps, live = joins[best].survivors(budget), (*live, best)
    return maps[:, :, np.argsort(live)] if len(maps) else np.zeros((0, 2, goal.arity + 1))
