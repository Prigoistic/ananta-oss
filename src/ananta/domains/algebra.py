"""Exact sparse polynomials over Q, exact linear algebra and RLS record builders."""

from fractions import Fraction
from itertools import combinations_with_replacement

Poly = dict[tuple[int, ...], Fraction]


def const(value, arity: int) -> Poly:
    value = Fraction(value)
    return {(0,) * arity: value} if value else {}


def var(index: int, arity: int) -> Poly:
    return {tuple(int(i == index) for i in range(arity)): Fraction(1)}


def add(*polys: Poly) -> Poly:
    total: Poly = {}
    for poly in polys:
        for power, coefficient in poly.items():
            value = total.get(power, 0) + coefficient
            if value:
                total[power] = value
            else:
                total.pop(power, None)
    return total


def scale(poly: Poly, factor) -> Poly:
    factor = Fraction(factor)
    return {power: c * factor for power, c in poly.items()} if factor else {}


def mul(*polys: Poly) -> Poly:
    product = polys[0]
    for poly in polys[1:]:
        result: Poly = {}
        for pa, ca in product.items():
            for pb, cb in poly.items():
                power = tuple(x + y for x, y in zip(pa, pb, strict=True))
                result[power] = result.get(power, 0) + ca * cb
        product = {k: v for k, v in result.items() if v}
    return product


def power(poly: Poly, exponent: int, arity: int) -> Poly:
    result = const(1, arity)
    for _ in range(exponent):
        result = mul(result, poly)
    return result


def compose(poly: Poly, substitution: list[Poly], arity: int) -> Poly:
    """Substitute the j-th polynomial for the j-th variable."""
    cache = [[const(1, arity)] for _ in substitution]
    terms = []
    for exponents, coefficient in poly.items():
        term = const(coefficient, arity)
        for powers, base, e in zip(cache, substitution, exponents, strict=True):
            while len(powers) <= e:
                powers.append(mul(powers[-1], base))
            if e:
                term = mul(term, powers[e])
        terms.append(term)
    return add(*terms)


def linear(coefficients, arity: int) -> Poly:
    """Affine form sum(c_i x_i) + c_arity from `arity + 1` coefficients."""
    parts = [scale(var(i, arity), c) for i, c in enumerate(coefficients[:arity])]
    return add(*parts, const(coefficients[arity], arity))


def evaluate(poly: Poly, point) -> Fraction:
    total = Fraction(0)
    for exponents, coefficient in poly.items():
        value = coefficient
        for x, e in zip(point, exponents, strict=True):
            value *= Fraction(x) ** e
        total += value
    return total


def degree(poly: Poly) -> int:
    return max((sum(p) for p in poly), default=0)


def monomials(arity: int, max_degree: int) -> list[tuple[int, ...]]:
    found = set()
    for total in range(max_degree + 1):
        for combo in combinations_with_replacement(range(arity), total):
            found.add(tuple(combo.count(i) for i in range(arity)))
    return sorted(found, key=lambda m: (sum(m), tuple(-e for e in m)))


def ldl(matrix: list[list[Fraction]]):
    """Exact LDL^T of a symmetric matrix; None unless it is positive semidefinite."""
    n = len(matrix)
    work = [row[:] for row in matrix]
    lower = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    diagonal = [Fraction(0)] * n
    for k in range(n):
        pivot = work[k][k]
        if pivot < 0:
            return None
        if pivot == 0:
            if any(work[i][k] for i in range(k + 1, n)):
                return None
            continue
        diagonal[k] = pivot
        for i in range(k + 1, n):
            factor = work[i][k] / pivot
            lower[i][k] = factor
            if factor:
                for j in range(k + 1, i + 1):
                    work[i][j] -= factor * work[j][k]
                    work[j][i] = work[i][j]
    return lower, diagonal


def nullspace(rows: list[list[Fraction]], width: int) -> list[list[Fraction]]:
    """Exact basis of {v : rows @ v = 0}."""
    reduced = [list(map(Fraction, row)) for row in rows]
    pivots = []
    r = 0
    for c in range(width):
        pivot = next((i for i in range(r, len(reduced)) if reduced[i][c]), None)
        if pivot is None:
            continue
        reduced[r], reduced[pivot] = reduced[pivot], reduced[r]
        head = reduced[r][c]
        reduced[r] = [x / head for x in reduced[r]]
        for i in range(len(reduced)):
            if i != r and reduced[i][c]:
                f = reduced[i][c]
                reduced[i] = [a - f * b for a, b in zip(reduced[i], reduced[r], strict=True)]
        pivots.append(c)
        r += 1
    basis = []
    for free in (c for c in range(width) if c not in pivots):
        vector = [Fraction(0)] * width
        vector[free] = Fraction(1)
        for row, c in zip(reduced[:len(pivots)], pivots, strict=True):
            vector[c] = -row[free]
        basis.append(vector)
    return basis


def encode(value) -> list[int]:
    value = Fraction(value)
    return [value.numerator, value.denominator]


def terms(poly: Poly) -> list:
    return [[list(p), encode(c)] for p, c in sorted(poly.items())]


def from_terms(records) -> Poly:
    return {tuple(p): Fraction(c[0], c[1]) for p, c in records if c[0]}


def problem(names, poly: Poly) -> dict:
    return {"kind": "forall_real_nonnegative", "variables": list(names), "terms": terms(poly)}


def sq(poly: Poly) -> dict:
    return {"rule": "sq", "factor": terms(poly)}


def const_node(value) -> dict:
    return {"rule": "const", "value": encode(value)}


def scale_node(weight, of: dict) -> dict:
    return of if Fraction(weight) == 1 else {"rule": "scale", "weight": encode(weight), "of": of}


def add_node(*of: dict) -> dict:
    return of[0] if len(of) == 1 else {"rule": "add", "of": list(of)}


def mul_node(*of: dict) -> dict:
    return of[0] if len(of) == 1 else {"rule": "mul", "of": list(of)}


def lemma_node(identifier: str, mapping: dict[str, Poly]) -> dict:
    return {"rule": "lemma", "id": identifier, "map": {k: terms(v) for k, v in mapping.items()}}


def cancel_node(multiplier: dict, of: dict, quotient: Poly) -> dict:
    return {"rule": "cancel", "multiplier": multiplier, "of": of, "quotient": terms(quotient)}


def squares_node(basis: list[tuple[int, ...]], matrix: list[list[Fraction]]) -> dict | None:
    """Weighted squares from an exact LDL^T of a PSD Gram matrix; None if not PSD.

    A square of a constant factor becomes a `const` node, so a positive pivot on a constant
    monomial placed last makes the conclusion strict."""
    factored = ldl(matrix)
    if factored is None:
        return None
    lower, diagonal = factored
    arity = len(basis[0])
    parts = []
    for k, weight in enumerate(diagonal):
        if not weight:
            continue
        factor = {basis[i]: lower[i][k] for i in range(k, len(basis)) if lower[i][k]}
        if set(factor) == {(0,) * arity}:
            parts.append(const_node(weight * factor[(0,) * arity] ** 2))
        else:
            parts.append(scale_node(weight, sq(factor)))
    return add_node(*parts) if parts else const_node(0)


def gram_node(basis: list[tuple[int, ...]], matrix: list[list[Fraction]]) -> dict:
    """The kernel's Gram rule: basis^T Q basis, with Q checked PSD inside RLS."""
    return {"rule": "gram", "basis": [list(b) for b in basis],
            "matrix": [[encode(x) for x in row] for row in matrix]}

