"""Gram-matrix SDP (cvxpy + Clarabel) with Peyrl-Parrilo exact rounding and multiplier search.

For k = 0, 1, 2 the target (1 + |x|^2)^k p is written as m^T Q m over a monomial basis, the
SDP maximizes the smallest eigenvalue margin of Q, and Q is rounded to a dyadic lattice and
projected exactly onto the coefficient constraints. A PSD projection becomes a proof tree:
weighted squares from an exact LDL^T, wrapped in `cancel` when k > 0.
"""

from fractions import Fraction

import cvxpy as cp
import numpy as np
import scipy.optimize
import scipy.sparse

from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    cancel_node,
    const,
    const_node,
    degree,
    from_terms,
    gram_node,
    monomials,
    mul,
    mul_node,
    power,
    sq,
    squares_node,
    var,
)

from .core import Budget

MULTIPLIER_POWERS = (0, 1, 2)
DENOMINATORS = (2, 2**4, 2**10, 2**20, 2**30)
NOT_SOS_MARGIN = -1e-6


def target(problem: dict) -> tuple[int, Poly]:
    arity = len(problem["variables"])
    return arity, from_terms(problem["terms"])


def sphere(arity: int) -> Poly:
    return add(const(1, arity), *(power(var(i, arity), 2, arity) for i in range(arity)))


def full_basis(poly: Poly) -> list[tuple[int, ...]]:
    arity = len(next(iter(poly)))
    return monomials(arity, degree(poly) // 2)


def newton_basis(poly: Poly) -> list[tuple[int, ...]]:
    """Monomials b with 2b in the Newton polytope of `poly` (one LP feasibility test each)."""
    support = np.array(sorted(poly), dtype=float)
    lower, upper = support.min(axis=0), support.max(axis=0)
    equalities = np.vstack([support.T, np.ones(len(support))])
    kept = []
    for b in full_basis(poly):
        doubled = 2 * np.array(b, dtype=float)
        if (doubled < lower).any() or (doubled > upper).any():
            continue
        result = scipy.optimize.linprog(np.zeros(len(support)), A_eq=equalities,
                                        b_eq=np.append(doubled, 1), bounds=(0, None),
                                        method="highs")
        if result.status == 0:
            kept.append(b)
    return kept


def _pairs(basis):
    pairs: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for i, a in enumerate(basis):
        for j, b in enumerate(basis):
            pairs.setdefault(tuple(x + y for x, y in zip(a, b, strict=True)), []).append((i, j))
    return pairs


def solve_gram(poly: Poly, basis, budget: Budget):
    """Numeric Gram matrix with the largest eigenvalue margin t, or None."""
    pairs = _pairs(basis)
    if not set(poly) <= set(pairs):
        return None
    size = len(basis)
    order = sorted(pairs)
    rows, cols = [], []
    for r, power_ in enumerate(order):
        for i, j in pairs[power_]:
            rows.append(r)
            cols.append(i * size + j)
    matching = scipy.sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                       shape=(len(order), size * size))
    coefficients = np.array([float(poly.get(p, 0)) for p in order])
    gram = cp.Variable((size, size), symmetric=True)
    margin = cp.Variable()
    constraints = [gram - margin * np.eye(size) >> 0, margin <= 1,
                   matching @ cp.vec(gram, order="C") == coefficients]
    budget.tick()
    sdp = cp.Problem(cp.Maximize(margin), constraints)
    try:
        sdp.solve(solver=cp.CLARABEL, time_limit=max(budget.left(), 0.01))
    except cp.error.SolverError:
        return None
    budget.tick()
    if sdp.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or gram.value is None:
        return None
    return gram.value, float(margin.value), pairs


def round_project(numeric, pairs, poly: Poly, denominator: int):
    """Round to 1/denominator, then project exactly onto the coefficient-matching subspace."""
    size = len(numeric)
    exact = [[Fraction(round(numeric[i][j] * denominator), denominator) for j in range(size)]
             for i in range(size)]
    for i in range(size):
        for j in range(i):
            exact[i][j] = exact[j][i]
    for power_, entries in pairs.items():
        correction = (poly.get(power_, 0) - sum(exact[i][j] for i, j in entries)) / len(entries)
        if correction:
            for i, j in entries:
                exact[i][j] += correction
    return exact


def _numerically_psd(exact) -> bool:
    values = np.array([[float(x) for x in row] for row in exact])
    return np.linalg.eigvalsh(values).min() > -1e-12


def _certificates(arity: int, poly: Poly, k: int, basis, gram):
    """The Gram matrix as one kernel `gram` node, then as exact LDL^T squares."""
    for squares in (gram_node(basis, gram), squares_node(basis, gram)):
        if squares is None:
            continue
        if k == 0:
            tree = squares
        else:
            ball = add_node(const_node(1), *(sq(var(i, arity)) for i in range(arity)))
            tree = cancel_node(mul_node(*([ball] * k)), squares, poly)
        yield {"kind": "proof", "lemmas": [], "tree": tree}


def _solve(problem: dict, budget: Budget, choose_basis, powers=MULTIPLIER_POWERS) -> dict | None:
    arity, poly = target(problem)
    if not poly or degree(poly) % 2:
        return None
    for k in powers:
        lifted = mul(power(sphere(arity), k, arity), poly)
        basis = choose_basis(lifted)
        budget.tick()
        solution = solve_gram(lifted, basis, budget) if basis else None
        if solution is None:
            budget.trace.append(f"k={k} basis={len(basis)} no SDP solution")
            continue
        numeric, margin, pairs = solution
        budget.trace.append(f"k={k} basis={len(basis)} margin={margin:.2e}")
        if margin < NOT_SOS_MARGIN:
            continue
        for denominator in DENOMINATORS:
            budget.tick()
            gram = round_project(numeric, pairs, lifted, denominator)
            if not _numerically_psd(gram):
                budget.trace.append(f"k={k} 1/{denominator} rounding not PSD")
                continue
            for evidence in _certificates(arity, poly, k, basis, gram):
                if budget.check(problem, evidence)["verdict"] == "PROVED":
                    return evidence
    return None


def solve_full(problem: dict, budget: Budget) -> dict | None:
    return _solve(problem, budget, full_basis)


def solve_newton(problem: dict, budget: Budget) -> dict | None:
    return _solve(problem, budget, newton_basis)


def squares(problem: dict, budget: Budget) -> dict | None:
    """The same search for squares that add up to the goal itself, without a multiplier."""
    return _solve(problem, budget, newton_basis, (0,))
