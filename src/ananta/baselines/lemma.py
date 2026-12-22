"""Lemma matching: read a library form's affine substitution off the target by exact factoring.

A target D(l1, l2) * C, where D(a, b) is a library base form, l1 and l2 are affine forms with
independent linear parts and C is a cofactor of degree 0 or 2, gets a proof that applies D's
affine lemma once and multiplies it by an exact Gram certificate for C.

Factoring the target over Q isolates D(l1, l2) up to a constant. Its top form is D's top form
composed with the linear parts of l1 and l2, so two independent linear factors of D's top form
become linear factors of the image's top form and fix those linear parts up to scale. A library
form has no part of degree deg D - 1, so the image's part of that degree fixes the offsets by
one linear solve, and its other coefficients fix the scales as rational roots. Only library
forms have lemma records: a target built from any other form gets no answer.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, permutations

import sympy as sp

from ananta.domains import sos
from ananta.domains.algebra import (
    Poly,
    add,
    compose,
    const,
    degree,
    lemma_node,
    linear,
    monomials,
    mul_node,
    nullspace,
    scale,
    squares_node,
    var,
)

from .core import Budget, Solve
from .sdp import target

LIBRARY = sos.TRAIN_FORMS
Pair = tuple[Fraction, Fraction]
Symbols = tuple[sp.Symbol, ...]


@dataclass(frozen=True)
class Form:
    """A library base form D(a, b) with the lemma records that prove D >= 0, as JSON text.

    `anchor` holds the multiplicities of two independent linear factors A, B of D's top form,
    `inverse` writes (a, b) in terms of (A, B), and `anchored` is D in the coordinates (A, B).
    """

    name: str
    poly: Poly
    lemma: str
    records: str
    anchor: tuple[int, int]
    inverse: tuple[Pair, Pair]
    anchored: Poly


def _sympy(poly: Poly, gens: Symbols) -> sp.Poly:
    return sp.Poly.from_dict({p: sp.Rational(c.numerator, c.denominator)
                              for p, c in poly.items()}, *gens, domain=sp.QQ)


def _exact(poly: sp.Poly) -> Poly:
    return {p: Fraction(int(c.p), int(c.q)) for p, c in poly.terms() if c}


def _part(poly: Poly, total: int) -> Poly:
    return {p: c for p, c in poly.items() if sum(p) == total}


def _row(form: Poly, arity: int) -> list[Fraction]:
    return [form.get(tuple(int(i == j) for j in range(arity)), Fraction(0))
            for i in range(arity)]


def _linear_factors(form: Poly, gens: Symbols) -> list[tuple[list[Fraction], int]]:
    """Linear factors over Q of a homogeneous polynomial, as coefficient rows with multiplicity."""
    return [(_row(_exact(factor), len(gens)), multiplicity)
            for factor, multiplicity in sp.factor_list(_sympy(form, gens))[1]
            if factor.total_degree() == 1]


def _form(name: str) -> Form:
    poly = sos.dehomogenized(name)
    top = degree(poly)
    lines = _linear_factors(_part(poly, top), sp.symbols("a b"))
    if len(lines) < 2 or _part(poly, top - 1):
        raise ValueError(f"{name}: lemma matching needs two linear factors in the top form and "
                         "no part of degree one below it")
    (first, m1), (second, m2) = lines[:2]
    det = first[0] * second[1] - first[1] * second[0]
    inverse = ((second[1] / det, -first[1] / det), (-second[0] / det, first[0] / det))
    lemma = sos.affine_lemma(name)
    records = json.dumps([sos.multiplied_lemma(name).record(), lemma.record()])
    anchored = compose(poly, [linear([*row, 0], 2) for row in inverse], 2)
    return Form(name, poly, lemma.id, records, (m1, m2), inverse, anchored)


def _section(p: list[Fraction], q: list[Fraction]) -> list[Poly]:
    """x(P, Q) with p(x) = P and q(x) = Q, nonzero in two coordinates only."""
    i, j = next((i, j) for i, j in combinations(range(len(p)), 2) if p[i] * q[j] != p[j] * q[i])
    det = p[i] * q[j] - p[j] * q[i]
    point: list[Poly] = [{} for _ in p]
    point[i] = linear([q[j] / det, -p[j] / det, 0], 2)
    point[j] = linear([-q[i] / det, p[i] / det, 0], 2)
    return point


def _derivative(poly: Poly, index: int) -> Poly:
    return {tuple(e - (k == index) for k, e in enumerate(power)): c * power[index]
            for power, c in poly.items() if power[index]}


def _centre(poly: Poly) -> Pair | None:
    """(P0, Q0) such that poly(P + P0, Q + Q0) has no part of degree deg(poly) - 1."""
    top = degree(poly)
    head, below = _part(poly, top), _part(poly, top - 1)
    slopes = [_derivative(head, 0), _derivative(head, 1)]
    rows = [[slopes[0].get(m, Fraction(0)), slopes[1].get(m, Fraction(0)),
             below.get(m, Fraction(0))] for m in sorted({*slopes[0], *slopes[1], *below})]
    for vector in nullspace(rows, 3):
        if vector[2]:
            return vector[0] / vector[2], vector[1] / vector[2]
    return None


def _roots(value: Fraction, exponent: int) -> list[Fraction]:
    """Every rational r with r ** exponent == value, for a nonzero value and exponent."""
    if exponent < 0:
        value, exponent = 1 / value, -exponent
    top, exact_top = sp.integer_nthroot(abs(value.numerator), exponent)
    bottom, exact_bottom = sp.integer_nthroot(value.denominator, exponent)
    if not (exact_top and exact_bottom):
        return []
    root = Fraction(int(top), int(bottom))
    if exponent % 2:
        return [root if value > 0 else -root]
    return [root, -root] if value > 0 else []


def _det(a: tuple[int, int], b: tuple[int, int]) -> int:
    return a[0] * b[1] - a[1] * b[0]


def _scales(poly: Poly, anchored: Poly) -> Iterator[Pair]:
    """Rational (s, t) with poly(P, Q) = k * anchored(sP, tQ) for some rational k."""
    if set(poly) != set(anchored):
        return
    ratios = [(power, poly[power] / anchored[power]) for power in sorted(anchored)]
    (i0, j0), r0 = ratios[0]
    moves = [((i - i0, j - j0), r / r0) for (i, j), r in ratios[1:]]
    pairs = [(a, b) for a, b in combinations(moves, 2) if _det(a[0], b[0])]
    if not pairs:
        return
    ((a1, b1), r1), ((a2, b2), r2) = min(pairs, key=lambda ab: abs(_det(ab[0][0], ab[1][0])))
    det = a1 * b2 - a2 * b1
    for s in _roots(r1 ** b2 / r2 ** b1, det):
        for t in _roots(r2 ** a1 / r1 ** a2, det):
            k = r0 / (s ** i0 * t ** j0)
            if all(r == k * s ** i * t ** j for (i, j), r in ratios):
                yield s, t


def _substitutions(image: Poly, form: Form, p: list[Fraction], q: list[Fraction]
                   ) -> Iterator[list[Poly]]:
    """Affine (l1, l2) with image = k * D(l1, l2) on the plane x(p(x), q(x)), for a rational k."""
    plane = compose(image, _section(p, q), 2)
    centre = _centre(plane)
    if centre is None:
        return
    shifted = compose(plane, [add(var(i, 2), const(c, 2)) for i, c in enumerate(centre)], 2)
    for s, t in _scales(shifted, form.anchored):
        u = scale(linear([*p, -centre[0]], len(p)), s)
        v = scale(linear([*q, -centre[1]], len(q)), t)
        yield [add(scale(u, row[0]), scale(v, row[1])) for row in form.inverse]


def _certificate(cofactor: Poly, arity: int) -> dict | None:
    """Weighted squares for a nonnegative cofactor of degree 0 or 2, whose Gram matrix is unique."""
    if degree(cofactor) not in (0, 2):
        return None
    basis = monomials(arity, degree(cofactor) // 2)
    gram = [[cofactor.get(tuple(x + y for x, y in zip(a, b, strict=True)), Fraction(0))
             / (1 if a == b else 2) for b in basis] for a in basis]
    return squares_node(basis, gram)


def _evidence(poly: Poly, form: Form, substitution: list[Poly], gens: Symbols, budget: Budget
              ) -> dict | None:
    arity = len(gens)
    image = compose(form.poly, substitution, arity)
    quotient, remainder = sp.div(_sympy(poly, gens), _sympy(image, gens))
    if not remainder.is_zero:
        budget.trace.append(f"{form.name} substitution does not divide the target")
        return None
    cofactor = _exact(quotient)
    tree = lemma_node(form.lemma, dict(zip(sos.AFFINE, substitution, strict=True)))
    if cofactor != const(1, arity):
        certificate = _certificate(cofactor, arity)
        if certificate is None:
            budget.trace.append(f"{form.name} cofactor of degree {degree(cofactor)} uncertified")
            return None
        tree = mul_node(tree, certificate)
    return {"kind": "proof", "lemmas": json.loads(form.records), "tree": tree}


def _solve(problem: dict, budget: Budget, library: tuple[Form, ...]) -> dict | None:
    arity, poly = target(problem)
    if not poly or arity < 2:
        return None
    gens = sp.symbols(f"x:{arity}")
    for factor, multiplicity in sp.factor_list(_sympy(poly, gens))[1]:
        image = _exact(factor)
        forms = [f for f in library if degree(f.poly) == degree(image)]
        if multiplicity > 1 or not forms:
            continue
        budget.tick()
        lines = _linear_factors(_part(image, degree(image)), gens)
        budget.trace.append(f"factor of degree {degree(image)}: {len(lines)} linear factors in "
                            "its top form")
        for form in forms:
            for (p, mp), (q, mq) in permutations(lines, 2):
                if (mp, mq) != form.anchor:
                    continue
                for substitution in _substitutions(image, form, p, q):
                    budget.tick()
                    budget.trace.append(f"{form.name} substitution found")
                    evidence = _evidence(poly, form, substitution, gens, budget)
                    if evidence and budget.check(problem, evidence)["verdict"] == "PROVED":
                        return evidence
    return None


def solver(forms: tuple[str, ...] = LIBRARY) -> Solve:
    """A lemma baseline that may cite the affine lemmas of `forms` and no others."""
    library = tuple(map(_form, forms))

    def solve(problem: dict, budget: Budget) -> dict | None:
        return _solve(problem, budget, library)

    return solve


solve = solver()
solve_all = solver(tuple(sos.FORMS))
