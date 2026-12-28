"""Map enumeration by slices: small integer lemma maps, found one variable at a time.

An application of a library form f to maps m proves p when p = f(m). Setting variables to zero
keeps that identity, so the maps' constants and their coefficients of one variable can be tested
where every other variable is zero, before the other coefficients are known. Each further variable
then adds its own. The search reads only the target's terms, and tries these shapes at map heights
1, 2 and 3:

    affine        f(a, b) for affine maps a, b, alone or in a sum of two or three
    quadratic     f(a, b) for maps made of a constant and products of two variables
    projective    f(u, v, w) for affine maps, proved by cancelling u^2 + v^2 + w^2

Such maps give integer coefficients far below 2^63. A target with any other coefficient has no
such maps.
"""

import functools
import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ananta.domains import sos
from ananta.domains.algebra import (
    Poly,
    add_node,
    cancel_node,
    lemma_node,
    monomials,
    squares_node,
)

from .core import Budget, Solve
from .sdp import target

HEIGHTS = (1, 2, 3)
# (kind of maps, number of images in the sum), in the order tried.
SHAPES = (("affine", 1), ("quadratic", 1), ("projective", 1), ("affine", 2), ("affine", 3))
AXIS = np.arange(-4, 5)
FACE_POINTS = 48
AFFINE_FORMS = {name: sos.dehomogenized(form) for name, form in sos.FORMS.items()}


@dataclass(frozen=True)
class Slice:
    """One step of the search, and its test at points where every variable to come is zero.

    The step adds `added` to every map, with the coefficients of one of `options` (option x map x
    monomial), which change the maps by `moves` (option x point x map). `filled` holds the earlier
    steps' monomials (monomial x point). A sum with random `weights` stands for the values at all
    points, and `goal` is the target's."""

    added: list[tuple[int, ...]]
    options: np.ndarray
    moves: np.ndarray
    filled: np.ndarray
    weights: np.ndarray
    goal: np.int64


def values(poly: Poly, points: np.ndarray) -> np.ndarray:
    """An integer polynomial at the points on the last axis, modulo 2^64."""
    total = np.zeros(points.shape[:-1], dtype=np.int64)
    for power, coefficient in poly.items():
        term = np.int64(int(coefficient))
        for i, e in enumerate(power):
            if e:
                term = term * points[..., i] ** e
        total += term
    return total


def _order(poly: Poly, arity: int) -> list[int]:
    """The variables in the order to fill them: next is the one whose face keeps the most terms,
    or on a tie the one in the most terms. A face that keeps no term rules out little."""
    supports = [{i for i, e in enumerate(power) if e} for power in poly]
    order: list[int] = []
    while len(order) < arity:
        order.append(max((i for i in range(arity) if i not in order),
                         key=lambda i: (sum(s <= {*order, i} for s in supports),
                                        sum(i in s for s in supports))))
    return order


def _steps(order: list[int], quadratic: bool) -> Iterator[tuple[list[tuple[int, ...]], list[int]]]:
    """(the monomials a step adds to every map, the variables its test leaves free)."""
    def monomial(*places):
        return tuple(places.count(i) for i in range(len(order)))

    first = order[0]
    yield [monomial(), monomial(first, first) if quadratic else monomial(first)], [first]
    for k, i in enumerate(order[1:], 1):
        if quadratic:
            yield [monomial(i, i)], [i]
            for j in order[:k - 1]:
                yield [monomial(i, j)], [i, j]
            yield [monomial(i, order[k - 1])], order[:k + 1]
        else:
            yield [monomial(i)], order[:k + 1]


def _options(maps: int, count: int, height: int) -> np.ndarray:
    """Every choice of `count` coefficients for each map, as option x map x coefficient."""
    cells = maps * count
    grid = np.indices((2 * height + 1,) * cells).reshape(cells, -1).T - height
    return grid.reshape(-1, maps, count)


def _at(points: np.ndarray, powers: list[tuple[int, ...]]) -> np.ndarray:
    """The monomials with these exponents, as monomial x point."""
    exponents = np.array(powers, dtype=np.int64).reshape(-1, 1, points.shape[1])
    return np.prod(points ** exponents, axis=2)


def _plan(poly: Poly, order: list[int], kind: str, height: int) -> list[Slice]:
    maps = 3 if kind == "projective" else 2
    rng = np.random.default_rng(0)
    plan: list[Slice] = []
    filled: list[tuple[int, ...]] = []
    for added, free in _steps(order, kind == "quadratic"):
        live = AXIS[:, None] if len(free) == 1 else rng.integers(-3, 4, (FACE_POINTS, len(free)))
        points = np.zeros((len(live), len(order)), dtype=np.int64)
        points[:, free] = live
        weights = rng.integers(1, 2**62, len(points))
        options = _options(maps, len(added), height)
        if not plan:  # every form is even, so each map's sign is free
            lead = np.where(options[:, :, 1] != 0, options[:, :, 1], options[:, :, 0])
            options = options[(lead >= 0).all(axis=1)]
        plan.append(Slice(added, options, (options @ _at(points, added)).swapaxes(1, 2),
                          _at(points, filled), weights, values(poly, points) @ weights))
        filled = filled + added
    return plan


def _complete(plan: list[Slice], forms: list[Poly], images: list[np.ndarray], budget: Budget
              ) -> Iterator[list[np.ndarray]]:
    """Every completion of `images`, each a map x monomial matrix, whose values under `forms` sum
    to the target on all of `plan`. Arithmetic is modulo 2^64, so no true answer is lost."""
    budget.tick()
    if not plan:
        yield images
        return
    step = plan[0]
    *heads, last = [values(form, (image @ step.filled).T + step.moves) @ step.weights
                    for form, image in zip(forms, images, strict=True)]
    need = step.goal - np.ravel(functools.reduce(np.add.outer, heads, np.int64(0)))
    ranked = np.argsort(last)
    low, high = (np.searchsorted(last, need, side, ranked) for side in ("left", "right"))
    for head in np.flatnonzero(high > low):
        for tail in ranked[low[head]:high[head]]:
            picks = (*np.unravel_index(head, [len(h) for h in heads]), tail)
            yield from _complete(plan[1:], forms,
                                 [np.hstack([image, step.options[pick]])
                                  for image, pick in zip(images, picks, strict=True)], budget)


def _matches(plan: list[Slice], forms: list[Poly], budget: Budget) -> Iterator[list[list[Poly]]]:
    """The maps of each image, for every way the images fit all of `plan`."""
    filled = [m for step in plan for m in step.added]
    empty = np.zeros((plan[0].options.shape[1], 0), dtype=np.int64)
    for images in _complete(plan, forms, [empty] * len(forms), budget):
        yield [[{m: Fraction(int(c)) for m, c in zip(filled, row, strict=True) if c}
                for row in image] for image in images]


def _multiplier(maps: list[Poly], arity: int) -> dict:
    """Weighted squares for the sum of the affine maps' squares. The constant comes last, so the
    conclusion is strict unless the maps vanish together somewhere."""
    basis = monomials(arity, 1)[::-1]
    return squares_node(basis, [[sum(m.get(a, Fraction(0)) * m.get(b, Fraction(0)) for m in maps)
                                 for b in basis] for a in basis])


def _evidence(poly: Poly, arity: int, kind: str, names: tuple[str, ...], images: list[list[Poly]]
              ) -> dict:
    parts = []
    for name, maps in zip(names, images, strict=True):
        base = sos.BASES[name]
        if kind == "projective":
            lifted = lemma_node(base.multiplied.id, dict(zip(sos.HOMOGENEOUS, maps, strict=True)))
            parts.append(cancel_node(_multiplier(maps, arity), lifted, poly))
        else:
            parts.append(lemma_node(base.affine.id, dict(zip(sos.AFFINE, maps, strict=True))))
    lemmas = [lemma.record() for name in dict.fromkeys(names)
              for lemma in (sos.BASES[name].multiplied, sos.BASES[name].affine)]
    return {"kind": "proof", "lemmas": lemmas, "tree": add_node(*parts)}


def _solve(problem: dict, budget: Budget, library: tuple[str, ...]) -> dict | None:
    arity, poly = target(problem)
    if any(c.denominator > 1 or abs(c) >= 2**63 for c in poly.values()):
        budget.trace.append("a coefficient that small integer maps cannot give")
        return None
    order = _order(poly, arity)
    for height in HEIGHTS:
        for kind, count in SHAPES:
            plan = _plan(poly, order, kind, height)
            known = sos.FORMS if kind == "projective" else AFFINE_FORMS
            for names in itertools.combinations_with_replacement(library, count):
                for images in _matches(plan, [known[name] for name in names], budget):
                    budget.trace.append(f"height {height}: {kind} maps into {' + '.join(names)}")
                    evidence = _evidence(poly, arity, kind, names, images)
                    if budget.check(problem, evidence)["verdict"] == "PROVED":
                        return evidence
    return None


def solver(forms: tuple[str, ...] = sos.TRAIN_FORMS) -> Solve:
    """An enumerating baseline that may cite the lemmas of `forms` and no others."""
    def solve(problem: dict, budget: Budget) -> dict | None:
        return _solve(problem, budget, forms)

    return solve


solve = solver()
solve_all = solver(tuple(sos.FORMS))
