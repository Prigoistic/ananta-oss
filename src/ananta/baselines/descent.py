"""Descent: `columns` for maps with fractions, which are too many to list.

Gradient descent on the dual y of `cone`, over real maps and one real multiplier q, finds local
minima of y(f(m) q^2). Each one is rounded to all three lists of coefficients at once, so none of
the lists waits for another.
"""

import functools

import numpy as np

from ananta.domains.algebra import Poly
from ananta.rls.polynomial import MAX_DEGREE

from .cone import Cone, generate
from .core import Budget, Evidence
from .images import FORM_DEGREE, FORMS, VALUES, Image, Row, first_proof, independent
from .reach import reach
from .sampled import HALVED, form_values

VARIABLES = 4
STARTS = 400
STEPS = 200
RATE = 0.05
JOIN = 6


def _slopes(name: str, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The affine form's derivatives by a and by b."""
    terms = HALVED[name].items()
    return (sum(2 * i * c * a**(2 * i - 1) * b**(2 * j) for (i, j, _), c in terms if i),
            sum(2 * j * c * a**(2 * i) * b**(2 * j - 1) for (i, j, _), c in terms if j))


def _minima(name: str, cone: Cone, dual: np.ndarray, budget: Budget, rng: np.random.Generator
            ) -> list[tuple[float, str, np.ndarray]]:
    """Where many descents by Adam end: the score, the form and its two maps as rows."""
    points = cone.space.points
    beside = cone.space.values(cone.beside)
    state = [rng.normal(size=(STARTS, 2, points.shape[1])) * 2,
             rng.normal(size=(STARTS, beside.shape[1]))]
    first, second = [np.zeros_like(s) for s in state], [np.zeros_like(s) for s in state]
    for step in range(1, STEPS + 1):
        budget.tick()
        a, b = (state[0][:, i] @ points.T for i in (0, 1))
        q = state[1] @ beside.T
        image = form_values(name, a, b)
        value = image * q * q
        norm = np.linalg.norm(value, axis=1, keepdims=True) + 1e-12
        score = (value @ dual)[:, None] / norm
        pull = dual / norm - score * value / norm**2
        slopes = [np.stack([(pull * q * q * s) @ points for s in _slopes(name, a, b)], 1),
                  (pull * image * 2 * q) @ beside]
        for i, slope in enumerate(slopes):
            first[i] = 0.9 * first[i] + 0.1 * slope
            second[i] = 0.999 * second[i] + 0.001 * slope * slope
            state[i] = state[i] - RATE * (first[i] / (1 - 0.9**step)
                                          / (np.sqrt(second[i] / (1 - 0.999**step)) + 1e-12))
    return [(float(s), name, maps) for s, maps in zip(score[:, 0], state[0], strict=True)]


def _rounded(maps: np.ndarray, values: Row) -> tuple[Row, Row]:
    """The nearest maps with these coefficients. Each map's sign is free, and its largest slope is
    made positive."""
    lead = np.take_along_axis(maps, np.abs(maps[:, 1:]).argmax(1)[:, None] + 1, 1)
    grid = np.array([float(v) for v in values])
    near = np.abs((maps * np.sign(lead))[..., None] - grid).argmin(-1)
    return tuple(tuple(values[i] for i in row) for row in near)


def _price(cone: Cone, dual: np.ndarray, budget: Budget, rng: np.random.Generator) -> list[Image]:
    ends = [end for name in FORMS for end in _minima(name, cone, dual, budget, rng)]
    minima: list[Poly] = []
    picks: list[Image] = []
    for score, name, maps in sorted(ends, key=lambda end: end[0]):
        if score >= 0 or len(minima) == JOIN:
            break
        near = [Image(name, _rounded(maps, values)) for values in VALUES]
        if independent(near[-1].rows) and near[-1].poly not in minima:
            minima.append(near[-1].poly)
            picks += [image for image in near if independent(image.rows)]
    return picks


def solve(problem: dict, budget: Budget) -> Evidence | None:
    poly = reach(problem, budget, VARIABLES, range(FORM_DEGREE, MAX_DEGREE + 1, 2))
    if poly is None:
        return None
    price = functools.partial(_price, rng=np.random.default_rng(0))
    return first_proof(problem, poly, generate(poly, budget, price), budget)
