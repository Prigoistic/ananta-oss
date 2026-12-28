"""Gram-matrix evidence: p = zᵀQz for a monomial basis z and a rational PSD matrix Q.

Q is decided positive semidefinite by symmetric elimination with diagonal pivoting, which
writes Q = Σ d_k u_k u_kᵀ with every d_k > 0, or finds a rational v with vᵀQv < 0. A zero
pivot is skipped only when its whole row of the Schur complement is zero.
"""

import math
from dataclasses import dataclass
from fractions import Fraction

from .polynomial import (
    MAX_RESULT_BITS,
    Budget,
    LimitExceeded,
    Polynomial,
    accumulate,
    bounded,
    encode,
    monomial,
    rational,
)

MAX_BASIS = 128

Squares = list[tuple[Fraction, Polynomial]]


@dataclass(frozen=True)
class Indefinite:
    vector: tuple[Fraction, ...]
    value: Fraction

    def details(self) -> dict:
        return {"witness": [encode(x) for x in self.vector], "value": encode(self.value)}


@dataclass(frozen=True)
class Gram:
    basis: tuple[tuple[int, ...], ...]
    matrix: tuple[tuple[Fraction, ...], ...]

    def form(self, budget: Budget) -> Polynomial:
        budget.spend(len(self.basis) ** 2)
        total: Polynomial = {}
        for left, row in zip(self.basis, self.matrix, strict=True):
            for right, entry in zip(self.basis, row, strict=True):
                if entry:
                    accumulate(total, tuple(a + b for a, b in zip(left, right, strict=True)),
                               entry)
        return total

    def value(self, vector: tuple[Fraction, ...]) -> Fraction:
        total = Fraction(0)
        for x, row in zip(vector, self.matrix, strict=True):
            if x:
                inner = sum((q * y for q, y in zip(row, vector, strict=True) if q and y),
                            Fraction(0))
                total = bounded(total + bounded(x * bounded(inner)))
        return total

    def decompose(self, budget: Budget) -> Squares | Indefinite:
        """Fraction-free (Bareiss) elimination on the integer matrix lcm·Q.

        After pivots p_1..p_k each remaining entry is the bordered minor of lcm·Q on
        {p_1..p_k, i} x {p_1..p_k, j}, an integer by Sylvester's identity. It equals the
        Schur complement of Q times lcm·p_k > 0, so it has the same sign.
        """
        scale = _fits(math.lcm(*(q.denominator for row in self.matrix for q in row)))
        schur = {i: {j: _fits(q.numerator * (scale // q.denominator)) for j, q in enumerate(row)}
                 for i, row in enumerate(self.matrix)}
        previous = 1
        pivots: list[tuple[int, Fraction, dict[int, Fraction]]] = []
        while schur:
            budget.spend(len(schur) ** 2)
            direction = _negative_direction(schur)
            if direction is not None:
                return self._lift(direction, pivots)
            for i in [i for i in schur if not schur[i][i]]:
                del schur[i]
                for row in schur.values():
                    del row[i]
            if not schur:
                break
            pivot = next(iter(schur))
            column = schur.pop(pivot)
            weight = column[pivot]
            for i, row in schur.items():
                del row[pivot]
                for j in row:
                    row[j] = _fits((weight * row[j] - column[i] * column[j]) // previous)
            pivots.append((pivot, Fraction(weight, previous * scale),
                           {j: Fraction(column[j], weight) for j in schur if column[j]}))
            previous = weight
        return [(weight, {self.basis[pivot]: Fraction(1),
                          **{self.basis[j]: r for j, r in ratios.items()}})
                for pivot, weight, ratios in pivots]

    def _lift(self, direction: dict[int, Fraction],
              pivots: list[tuple[int, Fraction, dict[int, Fraction]]]) -> Indefinite:
        """Extend a negative direction of the Schur complement so each u_kᵀv vanishes."""
        vector = dict(direction)
        for pivot, _, ratios in reversed(pivots):
            vector[pivot] = bounded(-sum((r * vector[j] for j, r in ratios.items()
                                          if j in vector), Fraction(0)))
        full = tuple(vector.get(i, Fraction(0)) for i in range(len(self.basis)))
        return Indefinite(full, self.value(full))


def _fits(value: int) -> int:
    if value.bit_length() > MAX_RESULT_BITS:
        raise LimitExceeded(f"Gram elimination exceeds {MAX_RESULT_BITS} bits")
    return value


def _negative_direction(schur: dict[int, dict[int, int]]) -> dict[int, Fraction] | None:
    for i, row in schur.items():
        if row[i] < 0:
            return {i: Fraction(1)}
    for a, row in schur.items():
        if not row[a]:
            b = next((j for j, entry in row.items() if entry), None)
            if b is not None:
                return {a: Fraction(-(schur[b][b] + 1), 2 * row[b]), b: Fraction(1)}
    return None


def parse(basis_record, matrix_record, arity: int) -> Gram:
    if type(basis_record) is not list or not basis_record:
        raise ValueError("basis must be a nonempty list of exponent vectors")
    if len(basis_record) > MAX_BASIS:
        raise LimitExceeded(f"more than {MAX_BASIS} basis monomials")
    basis = tuple(monomial(powers, arity) for powers in basis_record)
    if len(set(basis)) != len(basis):
        raise ValueError("duplicate basis monomial")
    size = len(basis)
    if type(matrix_record) is not list or len(matrix_record) != size or any(
            type(row) is not list or len(row) != size for row in matrix_record):
        raise ValueError(f"matrix must be a {size}x{size} list of rows of rationals")
    matrix = tuple(tuple(rational(entry) for entry in row) for row in matrix_record)
    if any(matrix[i][j] != matrix[j][i] for i in range(size) for j in range(i)):
        raise ValueError("matrix must be symmetric")
    return Gram(basis, matrix)
