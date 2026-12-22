"""Numerical margins of stronger SDP pipelines on multiplier-tier items (no exact rounding).

For each item, the largest t with Q - tI >= 0 (and H - tI >= 0 for a general multiplier) under:
uniform multipliers (1 + |x|^2)^k, a general degree-2 SOS multiplier h = z^T H z with
z = (x, 1) and trace(H) = n + 1, and the same general multiplier after facial reduction at the
rational real zeros found by local minimization. t > 0 means exact rounding can succeed;
t <= 0 means the Gram face must be found first.

    python -m experiments.rls_hard.multiplier_probe --seed 0 --per-family 6 \\
        --out experiments/rls_hard/multiplier_probe.json
"""

import argparse
import json
import time
import warnings
from fractions import Fraction
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.optimize

from ananta.baselines import sdp
from ananta.baselines.refute import _numeric
from ananta.domains import sos
from ananta.domains.algebra import add, const, evaluate, from_terms, mul, nullspace, power, var

FAMILIES = ("A.proj", "A.affine", "C.robinson_proj", "C.robinson_affine")
ZERO_DENOMINATORS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 100)


def rational_zeros(poly, arity, starts=40):
    value, gradient = _numeric(poly)
    rng = np.random.default_rng(0)
    found = set()
    for _ in range(starts):
        result = scipy.optimize.minimize(value, rng.normal(0, 1.5, arity), jac=gradient,
                                         method="BFGS")
        for denominator in ZERO_DENOMINATORS:
            point = tuple(Fraction(float(x)).limit_denominator(denominator) for x in result.x)
            if evaluate(poly, point) == 0:
                found.add(point)
                break
    return sorted(found)


def margin(poly, arity, general: bool, zeros):
    affine = [tuple(int(i == j) for i in range(arity)) for j in range(arity)] + [(0,) * arity]
    generic = power(add(const(1, arity), *(var(i, arity) for i in range(arity))), 2, arity)
    basis = sdp.newton_basis(mul(generic if general else const(1, arity), poly))
    rows = [[evaluate({b: Fraction(1)}, z) for b in basis] for z in zeros]
    face = nullspace(rows, len(basis)) if zeros else [
        [Fraction(int(i == j)) for i in range(len(basis))] for j in range(len(basis))]
    if not face:
        return {"basis": len(basis), "face": 0, "margin": None, "status": "empty face"}
    reduce = np.array([[float(x) for x in v] for v in face]).T
    reduced = cp.Variable((reduce.shape[1],) * 2, symmetric=True)
    t = cp.Variable()
    gram = reduce @ reduced @ reduce.T
    constraints = [reduced - t * np.eye(reduce.shape[1]) >> 0, t <= 1]
    products: dict = {}
    if general:
        h = cp.Variable((len(affine),) * 2, symmetric=True)
        constraints += [h - t * np.eye(len(affine)) >> 0, cp.trace(h) == arity + 1]
        for a in range(len(affine)):
            for b in range(len(affine)):
                for e, c in poly.items():
                    key = tuple(x + y + z for x, y, z in zip(affine[a], affine[b], e,
                                                             strict=True))
                    products.setdefault(key, []).append(float(c) * h[a, b])
    else:
        products = {e: [float(c)] for e, c in poly.items()}
    pairs = sdp._pairs(basis)
    if not set(products) <= set(pairs):
        return {"basis": len(basis), "face": len(face), "margin": None, "status": "support"}
    for key, entries in pairs.items():
        constraints.append(sum(gram[i, j] for i, j in entries) == sum(products.get(key, [0])))
    problem = cp.Problem(cp.Maximize(t), constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return {"basis": len(basis), "face": len(face), "margin": None, "status": "solver error"}
    value = None if t.value is None else float(t.value)
    return {"basis": len(basis), "face": len(face), "margin": value, "status": problem.status}


def probe(item):
    arity = len(item.problem["variables"])
    poly = from_terms(item.problem["terms"])
    out = {"family": item.family, "knobs": item.knobs, "id": item.id}
    for k in sdp.MULTIPLIER_POWERS:
        out[f"uniform_k{k}"] = margin(mul(power(sdp.sphere(arity), k, arity), poly), arity,
                                      False, [])
    out["general"] = margin(poly, arity, True, [])
    started = time.perf_counter()
    zeros = rational_zeros(poly, arity)
    out["rational_zeros"] = len(zeros)
    out["general_facial"] = margin(poly, arity, True, zeros)
    out["facial_seconds"] = time.perf_counter() - started
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-family", type=int, default=4)
    parser.add_argument("--max-vars", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="cvxpy")
    rows = []
    for item in sos.generate(args.seed, args.per_family, families=FAMILIES):
        if len(item.problem["variables"]) <= args.max_vars:
            rows.append(probe(item))
            print(json.dumps(rows[-1]), flush=True)
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
