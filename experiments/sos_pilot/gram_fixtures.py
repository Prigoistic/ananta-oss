"""Write RLS gram fixtures from interior SDP solutions (cvxpy + Clarabel) rounded exactly.

Rounding follows Peyrl and Parrilo: round the floating Gram matrix to a dyadic grid, then
project orthogonally onto the affine space of matrices whose quadratic form is the target.
Needs numpy, scipy and cvxpy, which the RLS kernel itself does not use.
"""

import itertools
import json
import random
from fractions import Fraction
from pathlib import Path

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog

from ananta.rls import VERSION, check_request

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "rls" / "fixtures" / "gram"


def monomials(arity, degree):
    return [e for e in itertools.product(range(degree + 1), repeat=arity) if sum(e) == degree]


def shift(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def times(p, q):
    product = {}
    for a, c in p.items():
        for b, d in q.items():
            product[shift(a, b)] = product.get(shift(a, b), 0) + c * d
    return {k: v for k, v in product.items() if v}


def random_sos(arity, half_degree, squares, rng):
    total = {}
    for _ in range(squares):
        factor = {b: rng.randint(-3, 3) for b in monomials(arity, half_degree)}
        for power, c in times(factor, factor).items():
            total[power] = total.get(power, 0) + c
    return {k: v for k, v in total.items() if v}


def newton(target, basis):
    support = np.array(list(target), float)
    equalities = np.vstack([support.T, np.ones(len(support))])
    return [b for b in basis
            if linprog(np.zeros(len(support)), A_eq=equalities,
                       b_eq=np.append(2 * np.array(b, float), 1), bounds=(0, None),
                       method="highs").status == 0]


def interior_gram(target, basis):
    size = len(basis)
    gram, margin = cp.Variable((size, size), symmetric=True), cp.Variable()
    groups = {}
    for i, j in itertools.product(range(size), repeat=2):
        groups.setdefault(shift(basis[i], basis[j]), []).append((i, j))
    constraints = [gram - margin * np.eye(size) >> 0, margin <= 1]
    constraints += [sum(gram[i, j] for i, j in pairs) == float(target.get(power, 0))
                    for power, pairs in groups.items()]
    cp.Problem(cp.Maximize(margin), constraints).solve(solver="CLARABEL")
    return gram.value, groups


def rounded(values, groups, target, denominator):
    size = len(values)
    matrix = [[Fraction(round(values[min(i, j)][max(i, j)] * denominator), denominator)
               for j in range(size)] for i in range(size)]
    for power, pairs in groups.items():
        correction = (Fraction(target.get(power, 0)) - sum(matrix[i][j] for i, j in pairs)) \
            / len(pairs)
        for i, j in pairs:
            matrix[i][j] += correction
    return matrix


def request(names, target, basis, matrix):
    return {"version": VERSION,
            "problem": {"kind": "forall_real_nonnegative", "variables": names,
                        "terms": [[list(k), [int(v), 1]] for k, v in sorted(target.items())]},
            "evidence": {"kind": "gram", "basis": [list(b) for b in basis],
                         "matrix": [[[q.numerator, q.denominator] for q in row]
                                    for row in matrix]}}


def certify(names, target, half_degree):
    basis = newton(target, monomials(len(names), half_degree))
    values, groups = interior_gram(target, basis)
    for exponent in (10, 20, 30):
        candidate = request(names, target, basis, rounded(values, groups, target, 2**exponent))
        if check_request(candidate)["verdict"] == "PROVED":
            return candidate
    raise AssertionError(f"rounding failed up to 2^30 for {target}")


def fixtures():
    motzkin = {(4, 2, 0): 1, (2, 4, 0): 1, (0, 0, 6): 1, (2, 2, 2): -3}
    radius = {(2, 0, 0): 1, (0, 2, 0): 1, (0, 0, 2): 1}
    rng = random.Random(7)
    survey = [random_sos(arity, 2, arity, rng) for arity in (4, 6)]
    return {"motzkin_s2": certify(["x", "y", "z"], times(motzkin, radius), 4),
            "dense_n6": certify([f"x{i}" for i in range(6)], survey[1], 2)}


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, item in fixtures().items():
        (FIXTURES / f"{name}.json").write_text(json.dumps(item) + "\n", encoding="utf-8")
        print(f"{name}: basis {len(item['evidence']['basis'])}")


if __name__ == "__main__":
    main()
