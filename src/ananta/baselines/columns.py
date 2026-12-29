"""Columns: one linear pass scores every lemma image with integer maps up to 2.

The images that the dual of `cone` scores lowest join its next sum. Maps with fractions cannot be
listed this way. `descent` looks for those.
"""

import functools
import itertools
from fractions import Fraction

import numpy as np

from ananta.rls.polynomial import MAX_DEGREE

from .cone import Cone, generate
from .core import Budget, Evidence
from .images import FORM_DEGREE, FORMS, VALUES, Image, first_proof
from .reach import reach
from .sampled import form_sums

JOIN = 6
VARIABLES = 4
BLOCK = 100


@functools.cache
def _listed(arity: int) -> np.ndarray:
    """Every map with coefficients in the first list, up to its sign, as constant and slopes."""
    values = [float(v) for v in VALUES[0]]
    rows = np.array(list(itertools.product(values, repeat=arity + 1)))
    lead = np.array([next((v for v in row[1:] if v), 0) for row in rows])
    return rows[lead > 0]


def _price(cone: Cone, dual: np.ndarray, budget: Budget) -> list[Image]:
    rows, beside = _listed(len(cone.half[0])), cone.space.values(cone.beside)
    at, k, best = rows @ cone.space.points.T, beside.shape[1], []
    for name, start in itertools.product(FORMS, range(0, len(rows), BLOCK)):
        budget.tick()
        part = at[start:start + BLOCK]
        local = np.zeros((len(part), len(rows), k, k))
        for i, j in itertools.combinations_with_replacement(range(k), 2):
            local[:, :, j, i] = form_sums(name, part, at, dual * beside[:, i] * beside[:, j])
        size = form_sums(name, part, at, np.full(len(dual), 1 / len(dual))) + 1e-3
        low = np.linalg.eigvalsh(local)[:, :, 0] / size
        best += [(float(low[i, j]), name, start + i, int(j))
                 for i, lowest in enumerate(np.argpartition(low, 2)[:, :2]) for j in lowest]
    return [Image(name, tuple(tuple(map(Fraction, rows[x].astype(int).tolist())) for x in (i, j)))
            for score, name, i, j in sorted(best)[:JOIN] if score < 0]


def solve(problem: dict, budget: Budget) -> Evidence | None:
    poly = reach(problem, budget, VARIABLES, range(FORM_DEGREE, MAX_DEGREE + 1, 2))
    if poly is None:
        return None
    return first_proof(problem, poly, generate(poly, budget, _price), budget)
