"""Below: in a sum without factors every image lies under the goal, which rules out nearly all maps.

p = f(m) + other images + squares gives f(m) <= p everywhere. `under` lists the maps that pass. One,
two or three of their images must then take all but a few terms off the goal together.
"""

import itertools
from collections.abc import Iterator

import numpy as np

from ananta.domains.algebra import Poly
from ananta.rls.polynomial import MAX_DEGREE

from .core import Budget, Evidence
from .images import FORM_DEGREE, FORMS, MOST_LEFT, VALUES, Image, first_proof
from .reach import reach
from .sampled import form_values, sampled
from .under import Goal, maps_under

VARIABLES = 6
IMAGES = 3
CHOICES = 20
LOWEST = 100
MOST_COMPARED = 1_000_000_000  # coefficients for one number of images: a second or two


class Shelf:
    """Images under one goal: their coefficients, and their values where the goal is lowest."""

    def __init__(self, poly: Poly, goal: Goal, found: dict[str, np.ndarray]):
        space, face = sampled(goal.arity, FORM_DEGREE), goal.face(tuple(range(goal.arity + 1)))
        lowest = np.argsort(face.ceiling)[:LOWEST]
        names, maps, coefficients, heights = [], [], [], []
        for name, pairs in found.items():
            slopes = pairs[:, 0, 1:, None] * pairs[:, 1, None, 1:]
            pairs = pairs[np.abs(slopes - slopes.swapaxes(1, 2)).max((1, 2)) > 1e-9]
            values = form_values(name, *(pairs @ space.points.T).swapaxes(0, 1))
            _, one_each = np.unique(np.round(values.sum(1), 6), return_index=True)
            names += [name] * len(one_each)
            maps.append(pairs[one_each])
            coefficients.append(values[one_each] @ space.lift)
            heights.append(face.heights(name, *(maps[-1] @ face.points[lowest].T).swapaxes(0, 1),
                                        lowest))
        self.names, self.maps = names, np.concatenate(maps)
        self.coefficients, self.heights = np.concatenate(coefficients), np.concatenate(heights)
        self.goal, self.ceiling = space.coefficients(poly), face.ceiling[lowest]
        self.few = MOST_LEFT - sum(sum(power) > FORM_DEGREE for power in poly)
        self.noise = 1e-7 + 1e-12 * np.abs(self.coefficients).max(initial=0)

    def sums(self, count: int, budget: Budget) -> list[tuple[int, ...]]:
        """The sums of `count` images that stay under the goal and leave the fewest terms of it."""
        best, compared = [], 0
        for head in itertools.combinations_with_replacement(range(len(self.names)), count - 1):
            budget.tick()
            room = self.ceiling - self.heights[list(head)].sum(0)
            if (room < 0).any():
                continue
            start = head[-1] if head else 0
            rest = self.goal - self.coefficients[list(head)].sum(0)
            left = (np.abs(rest - self.coefficients[start:]) > self.noise).sum(1)
            for i in start + np.flatnonzero(left <= self.few):
                if (self.heights[i] <= room).all():
                    best.append((int(left[i - start]), (*head, int(i))))
            compared += self.coefficients[start:].size
            if compared > MOST_COMPARED:
                budget.trace.append(f"too many sums of {count} images")
                break
        return [chosen for _, chosen in sorted(best)[:CHOICES]]


def sums(poly: Poly, budget: Budget) -> Iterator[list[Image]]:
    """Images that may add up to the goal but for a few terms: from short lists of coefficients to
    long ones, and from one image to three."""
    goal, names = Goal(poly, budget), list(FORMS)
    for values in VALUES:
        exact = {float(v): v for v in values}
        found = {name: maps_under(name, goal, exact, budget) for name in names}
        budget.trace.append(f"{len(values)} coefficients: " + ", ".join(
            f"{'too many' if maps is None else len(maps)} {name}" for name, maps in found.items()))
        names = [name for name in names if found[name] is not None]
        if not names:
            return
        shelf = Shelf(poly, goal, {name: found[name] for name in names})
        for count in range(1, IMAGES + 1):
            for chosen in shelf.sums(count, budget):
                yield [Image(shelf.names[i], tuple(tuple(exact[x] for x in row)
                                                   for row in shelf.maps[i].tolist()))
                       for i in chosen]


def solve(problem: dict, budget: Budget) -> Evidence | None:
    poly = reach(problem, budget, VARIABLES, range(FORM_DEGREE, MAX_DEGREE + 1, 2))
    if poly is None:
        return None
    return first_proof(problem, poly, sums(poly, budget), budget)
