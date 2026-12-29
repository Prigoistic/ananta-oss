"""Proofs made of lemma images: goal = sum of f(m) * b^T S b over images + a sum of squares.

f >= 0 is a training lemma, m a pair of affine maps, b the monomials of low degree and S a positive
semidefinite matrix. `columns`, `below`, `descent` and `outliers` differ only in how they find the
images. This module does the rest: it looks for the squares and has the kernel check the whole.
"""

import functools
import itertools
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction

from ananta.domains import sos
from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    compose,
    degree,
    lemma_node,
    linear,
    monomials,
    mul,
    mul_node,
    problem,
    scale,
    squares_node,
)

from . import enumeration, sdp
from .core import Budget, Evidence, attempt_part

FORMS = {name: sos.dehomogenized(sos.FORMS[name]) for name in sos.TRAIN_FORMS}
FORM_DEGREE = 6
MOST_LEFT = 18  # terms of a goal that its images may miss: three squares of three monomials each
MOST_SQUARES = 70  # monomials in a Gram matrix; the SDP for 84 takes 13 s and 1.3 GB
MOST_CANDIDATES = 1_000  # monomials to test for a place in it, each by a linear program
SQUARES_SECONDS = 1.0  # for each of two searches; one that succeeds takes hundredths
ONE = ((Fraction(1),),)

Row = tuple[Fraction, ...]
Matrix = tuple[Row, ...]


def _fractions(top: int, denominators: int) -> Row:
    return tuple(sorted({Fraction(a, b) for a in range(-top, top + 1)
                         for b in range(1, denominators + 1)}))


# The coefficients a map may have: 5 integers, then 27 fractions, then 93. Every goal gets the
# lists in this order, and each list contains the one before it.
VALUES = (_fractions(2, 1), _fractions(6, 3), _fractions(12, 6))


@dataclass(frozen=True)
class Image:
    """A lemma image times squares. Each row is one map: its constant, then its coefficients."""

    form: str
    rows: tuple[Row, Row]
    multiplier: Matrix = ONE

    def _maps(self) -> list[Poly]:
        return [linear([*row[1:], row[0]], len(row) - 1) for row in self.rows]

    def _basis(self) -> list[tuple[int, ...]]:
        """The monomials up to the one degree that has as many as the multiplier has rows."""
        arity = len(self.rows[0]) - 1
        return monomials(arity, next(k for k in itertools.count()
                                     if math.comb(arity + k, k) == len(self.multiplier)))

    @functools.cached_property
    def poly(self) -> Poly:
        image = compose(FORMS[self.form], self._maps(), len(self.rows[0]) - 1)
        if self.multiplier == ONE:
            return image
        products = itertools.product(self._basis(), repeat=2)
        entries = itertools.chain.from_iterable(self.multiplier)
        return mul(image, add(*({tuple(map(sum, zip(a, b, strict=True))): entry}
                                for (a, b), entry in zip(products, entries, strict=True))))

    def node(self) -> dict:
        applied = lemma_node(sos.BASES[self.form].affine.id,
                             dict(zip(sos.AFFINE, self._maps(), strict=True)))
        if self.multiplier == ONE:
            return applied
        return mul_node(applied, squares_node(self._basis(), list(map(list, self.multiplier))))


def independent(rows: tuple[Row, Row]) -> bool:
    """Whether the maps' linear parts have rank 2. An image of any other pair is a polynomial in
    one direction, hence a sum of squares."""
    one, two = rows
    return any(one[i] * two[j] != one[j] * two[i]
               for i, j in itertools.combinations(range(1, len(one)), 2))


def distinct(images: Iterable[Image]) -> Iterator[Image]:
    """The first image of each polynomial: the forms are even, and Motzkin's is symmetric too."""
    seen: set[frozenset] = set()
    for image in images:
        terms = frozenset(image.poly.items())
        if terms not in seen:
            seen.add(terms)
            yield image


def remainder(poly: Poly, images: list[Image]) -> Poly:
    return add(poly, *(scale(image.poly, -1) for image in images))


def squares(rest: Poly, budget: Budget) -> dict | None:
    """A kernel-checked tree without lemmas for what the images leave, if a numeric SDP says that
    it is a sum of squares and an exact one is found soon."""
    arity = len(next(iter(rest)))
    if not enumeration.nonnegative_on(rest, enumeration.grid(arity)):
        return None
    if math.comb(arity + degree(rest) // 2, arity) > MOST_CANDIDATES:
        return None
    basis, small = sdp.newton_basis(rest), scale(rest, 1 / max(map(abs, rest.values())))
    found = sdp.solve_gram(small, basis, budget) if 0 < len(basis) <= MOST_SQUARES else None
    if found is None or found[1] < sdp.NOT_SOS_MARGIN:
        return None
    goal = problem([f"x{i}" for i in range(arity)], rest)
    for solve in (enumeration.squares, sdp.squares):
        budget.tick()
        proof = attempt_part(solve, goal, budget, SQUARES_SECONDS)
        if proof.solved:
            return proof.evidence["tree"]
    return None


def _proof(goal: dict, poly: Poly, images: list[Image], budget: Budget) -> Evidence | None:
    budget.tick()
    parts = [image.node() for image in images]
    if rest := remainder(poly, images):
        tree = squares(rest, budget)
        if tree is None:
            return None
        parts.append(tree)
    names = [image.form for image in images]
    budget.trace.append(f"images of {' + '.join(names)} and squares")
    lemmas = [lemma.record() for name in dict.fromkeys(names)
              for lemma in (sos.BASES[name].multiplied, sos.BASES[name].affine)]
    evidence = {"kind": "proof", "lemmas": lemmas, "tree": add_node(*parts)}
    return evidence if budget.check(goal, evidence)["verdict"] == "PROVED" else None


def first_proof(goal: dict, poly: Poly, choices: Iterable[list[Image]], budget: Budget
                ) -> Evidence | None:
    """Evidence from the first choice of images that the kernel accepts with some squares."""
    return next(filter(None, (_proof(goal, poly, images, budget) for images in choices)), None)
