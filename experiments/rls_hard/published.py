"""Are there hard goals that nobody here planted? Published polynomials in changed variables.

Try 3 of the choice plan (docs/design/2026-12-28-choice-plan.md, section 4), whose rules need 144
goals. `PUBLISHED` has well-known polynomials that are nonnegative but no sums of squares, and that
still fit the kernel's 256 terms after a dense change of variables. Each one's formula was read in
the source named here, which for the older ones is a later paper that quotes it. A `family` counts
once: its members differ by a parameter, or in the number of variables.

A goal is such a form F at A (1, x) for an invertible matrix A of small fractions, and for index 0
the published form itself with its first variable set to 1. The attacks are

    degree 2, degree 4   the multiplier SDP of try 2 with all squares,
    zeros                with squares that vanish at independent rational zeros, as in try 2,
    faces                with squares that satisfy all that the zeros ask for (faces.py), up to a
                         multiplier of degree 6,

and, on what these leave, the 13 baselines. "proved" always means a proof that the kernel accepted.
`separated` says that an exact functional proves the goal to be no sum of squares.

Goals of the split "confirmation" are reserved: nothing in this repository draws them. Finished
units are kept in a directory, so a run can stop, resume or be split.

    OMP_NUM_THREADS=1 python -m experiments.rls_hard.published --units DIR --out record.json
"""

import argparse
import dataclasses
import functools
import hashlib
import itertools
import json
import math
import platform
import random
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy

from ananta.baselines import BASELINES
from ananta.domains.algebra import Poly, compose, degree, linear, nullspace, problem, terms
from ananta.evaluation.sos_bench import Worker
from ananta.rls import check_proof
from experiments.rls_hard import choice_probe as probe
from experiments.rls_hard import faces
from experiments.rls_hard.dense_squares import SPLITS
from experiments.rls_hard.multiplier_sdp import (
    View,
    arity,
    plain,
    proof,
    search,
    separated,
    vanishing,
)
from experiments.rls_hard.two_steps import kept

GOALS = 144
CHANGES = 2
FAMILY = probe.FRACTIONS[6]
EQUATIONS = {"all squares": 3100, "faces": 2000}
ATTACK_CAP = 120
EARLIER_CAP, CAP = probe.EARLIER_CAP, probe.CAP
ATTACKS = ("degree 2", "degree 4", "zeros", "faces")
SOURCES = {
    "reznick 2007": "B. Reznick, On Hilbert's construction of positive polynomials, 2007, "
                    "arxiv.org/abs/0707.2156",
    "reznick 2005": "B. Reznick, On the absence of uniform denominators in Hilbert's 17th problem, "
                    "2003, arxiv.org/abs/math/0306163",
    "kunert": "A. Kunert, C. Scheiderer, Extreme positive ternary sextics, 2015, "
              "arxiv.org/abs/1508.03816",
    "guo": "F. Guo, E. Kaltofen, L. Zhi, Certificates of impossibility of Hilbert-Artin "
           "representations of a given degree for definite polynomials and functions, 2012, "
           "arxiv.org/abs/1203.0253",
    "goel": "C. Goel, S. Kuhlmann, B. Reznick, On the Choi-Lam analogue of Hilbert's 1888 theorem "
            "for symmetric forms, 2015, arxiv.org/abs/1505.08145",
    "goel even": "C. Goel, S. Kuhlmann, B. Reznick, The analogue of Hilbert's 1888 theorem for "
                 "even symmetric forms, 2015, arxiv.org/abs/1509.07482",
    "blekherman": "G. Blekherman, J. Hauenstein, J. C. Ottem, K. Ranestad, B. Sturmfels, Algebraic "
                  "boundaries of Hilbert's SOS cones, 2011, arxiv.org/abs/1107.1846",
    "hypercube": "G. Blekherman, J. Gouveia, J. Pfeiffer, Sums of squares on the hypercube, 2014, "
                 "arxiv.org/abs/1402.4199",
    "faces of cones": "G. Blekherman, S. Iliman, M. Kubitzke, Dimensional differences between "
                      "faces of the cones of nonnegative polynomials and sums of squares, 2013, "
                      "arxiv.org/abs/1305.0642",
    "laurent": "M. Laurent, L. F. Vargas, Exactness of Parrilo's conic approximations for "
               "copositive matrices and associated low order bounds for the stability number of a "
               "graph, 2021, arxiv.org/abs/2109.12876",
    "buckley": "A. Buckley, K. Sivic, New examples of extremal positive linear maps, 2016, "
               "arxiv.org/abs/1611.09513",
}
TEST_SET = "nonnegative on a finite test set"


@dataclass(frozen=True)
class Published:
    """A form, or for the hypercube a polynomial, and why its source says it is nonnegative."""

    formula: sympy.Expr
    variables: tuple[sympy.Symbol, ...]
    family: str
    source: str
    reason: str

    @functools.cached_property
    def form(self) -> Poly:
        shown = sympy.Poly(self.formula, *self.variables)
        poly = {m: Fraction(int(c.p), int(c.q)) for m, c in shown.terms()}
        return poly if shown.is_homogeneous else faces.homogeneous(poly)


def power(k: int, variables: tuple[sympy.Symbol, ...]) -> sympy.Expr:
    return sum(v**k for v in variables)


def orbit(exponents: tuple[int, ...], variables: tuple[sympy.Symbol, ...]) -> sympy.Expr:
    """The sum of the different monomials with these exponents in any order."""
    return sum(math.prod(v**e for v, e in zip(variables, order, strict=True))
               for order in set(itertools.permutations(exponents)))


def lax(variables: tuple) -> sympy.Expr:
    """m (n - m) sum (a - b)^4 - (sum (a - b)^2)^2 over all pairs of n = 2 m + 1 variables."""
    pairs, m = list(itertools.combinations(variables, 2)), len(variables) // 2
    return m * (m + 1) * sum((a - b)**4 for a, b in pairs) - sum((a - b)**2 for a, b in pairs)**2


def even_sextic(k: int, variables: tuple[sympy.Symbol, ...]) -> sympy.Expr:
    two, four, six = (power(e, variables) for e in (2, 4, 6))
    return (k * k + k) * six - (2 * k + 1) * two * four + two**3


def symmetric_extreme(u: int, variables: tuple[sympy.Symbol, ...]) -> sympy.Expr:
    """The source prints -2 (u^2 + u + 2) for the fourth coefficient. Then the form is 12 u at
    (1, 1, 1), where the source says that it is zero. This one is zero there."""
    x, y, z = variables
    return (u**2 * orbit((4, 2, 0), variables) - 2 * (u**2 - 2) * orbit((4, 1, 1), variables)
            + 2 * u**2 * orbit((3, 3, 0), variables)
            - 2 * (u**2 + 2 * u + 2) * orbit((3, 2, 1), variables)
            + 6 * (u**2 + 4 * u + 2) * (x * y * z)**2)


def hypercube(variables: tuple[sympy.Symbol, ...]) -> sympy.Expr:
    """The source says that small and large constants exist. These two are ours."""
    level, middle = power(1, variables), len(variables) // 2
    return ((level - middle) * (level - middle - 1) + sympy.Rational(1, 10)
            + 20 * sum((v * v - v)**2 for v in variables))


def double_zeros(x: sympy.Symbol, y: sympy.Symbol, z: sympy.Symbol) -> sympy.Expr:
    """Squares of three cubics that vanish at seven points, and a sextic that is only zero twice."""
    return (((3 * x * y - x * z - 2 * y * z) * (x + y - z))**2
            + ((y - z) * (x - z) * (2 * x + y))**2
            + (z * (8 * x**2 + y**2 - 8 * x * z - y * z))**2
            - z * (2 * x + y)**2 * (x + y - z) * (y - z) * (x - z))


def collected() -> dict[str, Published]:
    x, y, z, w = four = sympy.symbols("x y z w")
    three, some = four[:3], sympy.symbols("x0:6")
    means, third = "arithmetic and geometric means", sympy.Rational(1, 3)
    horn = sum((1 if (i - j) % 5 in (0, 2, 3) else -1) * (some[i] * some[j])**2
               for i in range(5) for j in range(5))
    found = {
        "motzkin": (x**4 * y**2 + x**2 * y**4 + z**6 - 3 * (x * y * z)**2, three, "motzkin",
                    "reznick 2007", means),
        "choi-lam S": (x**4 * y**2 + y**4 * z**2 + z**4 * x**2 - 3 * (x * y * z)**2, three,
                       "choi-lam S", "reznick 2007", means),
        "robinson": (power(6, three) - orbit((4, 2, 0), three) + 3 * (x * y * z)**2, three,
                     "even sextics", "reznick 2007", "an identity with the multiplier x^2 + y^2"),
        "reznick T": (5 * orbit((4, 2, 0), three) + 6 * orbit((4, 1, 1), three)
                      + 6 * orbit((3, 3, 0), three) - 6 * orbit((3, 2, 1), three)
                      - 30 * (x * y * z)**2, three, "reznick T", "reznick 2007",
                      "an identity with a quadratic multiplier"),
        "reznick U": ((x * y * (x - y))**2 + (y * z * (y - z))**2 + (z * x * (z - x))**2
                      + x * y * z * (x - y) * (y - z) * (z - x), three, "reznick U",
                      "reznick 2007", "calculus"),
        "reznick M": ((1 - 2 * third) * (x**4 * y**2 + x**2 * y**4)
                      + third**2 * (x**4 * z**2 + y**4 * z**2)
                      - (3 - 8 * third + 2 * third**2) * (x * y * z)**2
                      - 2 * third * (x**2 + y**2) * z**4 + z**6, three, "reznick M",
                      "reznick 2007", "an identity with the multiplier x^2 + y^2"),
        "reznick octic": (x**4 * y**4 + (x**2 + y**2) * z**6 - 3 * x**2 * y**2 * z**4, three,
                          "reznick octic", "reznick 2007", means),
        "stengle": (x**3 * z**3 + (y**2 * z - x**3 - x * z**2)**2, three, "stengle",
                    "reznick 2005", "x z < 0 bounds the square from below"),
        "kunert-scheiderer": (symmetric_extreme(3, three), three, "kunert-scheiderer", "kunert",
                              "its ten zeros"),
        "choi-lam Q": (x**2 * y**2 + x**2 * z**2 + y**2 * z**2 + w**4 - 4 * x * y * z * w, four,
                       "choi-lam Q", "reznick 2007", means),
        "choi-lam-reznick F": (orbit((2, 2, 0, 0), four)
                               + sympy.Rational(3, 2) * orbit((2, 1, 1, 0), four)
                               + x * y * z * w, four, "choi-lam-reznick F", "blekherman",
                               "its ten nodes"),
        "gap quartic": (sum((v * (2 * v - power(1, four)))**2 for v in four) + x * y * z * w, four,
                        "cone gap", "faces of cones", "its double zeros"),
        "gap sextic": (double_zeros(*three), three, "cone gap", "faces of cones",
                       "its double zeros"),
        "lax 5": (lax((*some[:4], 0)), some[:4], "lax", "goel", TEST_SET),
        "lax 7": (lax((*some, 0)), some, "lax", "goel", TEST_SET),
        "lax 5 at squares": (lax((*(v**2 for v in some[:4]), 0)), some[:4], "lax at squares",
                             "goel even", TEST_SET),
        "horn": (horn, some[:5], "horn", "laurent", "two identities, one on each side of a case"),
        "choi-lam biform": (x**2 * some[0]**2 + y**2 * some[1]**2 + z**2 * some[2]**2
                            + y**2 * some[0]**2 + z**2 * some[1]**2 + x**2 * some[2]**2
                            - 2 * (x * y * some[0] * some[1] + y * z * some[1] * some[2]
                                   + z * x * some[2] * some[0]), (*three, *some[:3]),
                            "choi-lam biform", "buckley", "minors"),
        "hypercube 6": (hypercube(some), some, "hypercube", "hypercube", "compactness"),
    }
    found |= {f"even sextic {n}, {k}": (even_sextic(k, some[:n]), some[:n], "even sextics", "guo",
                                        TEST_SET)
              for n, k in ((4, 2), (4, 3), (5, 2), (5, 3), (5, 4))}
    return {name: Published(*parts) for name, parts in found.items()}


PUBLISHED = collected()


def seed(name: str, index: int, split: str) -> str:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}")
    return f"published:{split}:{name}:{index}"


def goal(name: str, index: int, split: str = "tuning") -> Poly:
    form = PUBLISHED[name].form
    n, rng = arity(form), random.Random(seed(name, index, split))
    turn = faces.units(n)
    while index and (nullspace(turn, n) or turn == faces.units(n)):
        turn = [[rng.choice(FAMILY) for _ in range(n)] for _ in range(n)]
    return compose(form, [linear([*row[1:], row[0]], n - 1) for row in turn], n - 1)


def degrees(poly: Poly, squares: str, extras: tuple[int, ...]) -> list[int]:
    """The multiplier degrees for which the SDP's equations stay few enough for this machine."""
    n = arity(poly)
    return [e for e in extras if math.comb(n + degree(poly) + e, n) <= EQUATIONS[squares]]


def by_multiplier(view: View, extra: int) -> tuple[dict, dict | None]:
    found, node = proof(view, extra)
    seen = {"equations": len(found.fit.nodes), "margin": found.margin, "bound": found.bound
            } if found else {}
    return seen, node


def by_zeros(poly: Poly, rational: list) -> tuple[dict, dict | None]:
    zeros = [tuple(zero) for zero in faces.independent(rational)]
    seen, node = {"zeros": len(zeros)}, None
    for extra in degrees(poly, "faces", (2, 4)):
        if zeros and node is None:
            more, node = by_multiplier(vanishing(poly, zeros), extra)
            seen |= {"degree": extra, **more}
    return seen, node


class OutOfTime(Exception):
    pass


def stop(*_):
    raise OutOfTime


def tried(poly: Poly, attack: Callable[[], tuple[dict, dict | None]]) -> dict:
    """What an attack saw before its time was up, and whether the kernel accepts its proof."""
    started = time.perf_counter()
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(ATTACK_CAP)
    try:
        seen, node = attack()
        verdict = node and check_proof(problem(probe.names(arity(poly)), poly), node)["verdict"]
    except OutOfTime:
        seen, verdict = {}, "out of time"
    except np.linalg.LinAlgError:
        seen, verdict = {}, "solver error"
    finally:
        signal.alarm(0)
    return {"verdict": verdict or "no proof found", "proved": verdict == "PROVED",
            "seconds": round(time.perf_counter() - started, 1), **seen}


def digest(poly: Poly) -> str:
    return hashlib.sha256(json.dumps(terms(poly)).encode()).hexdigest()[:16]


def look(name: str, index: int) -> dict:
    poly = goal(name, index)
    found = search(plain(poly), 0)
    row = {"digest": digest(poly), "variables": arity(poly), "degree": degree(poly),
           "terms": len(poly),
           "squares": {"margin": found.margin, "bound": found.bound,
                       "separated": separated(found, poly)}}
    view = dataclasses.replace(plain(poly), points=functools.partial(faces.scattered, poly))
    for extra in degrees(poly, "all squares", (2, 4)):
        row[f"degree {extra}"] = tried(poly, lambda e=extra: by_multiplier(view, e))
    started = time.perf_counter()
    found = faces.zeros(poly)
    row["zero_search_seconds"] = round(time.perf_counter() - started, 1)
    row["zeros"] = tried(poly, lambda: by_zeros(poly, found.rational))
    row["faces"] = tried(poly, lambda: faces.prove(poly, found,
                                                   degrees(poly, "faces", (2, 4, 6))))
    if not any(row[way]["proved"] for way in ATTACKS if way in row):
        row["baselines"] = baselines(poly)
    return row


def baselines(poly: Poly) -> dict:
    worker, out = Worker(), {}
    for name in BASELINES:
        run = worker.run(name, problem(probe.names(arity(poly)), poly),
                         EARLIER_CAP if name in probe.EARLIER else CAP)
        out[name] = {"proved": run["verdict"] == "PROVED", "note": run["note"],
                     "seconds": round(run["seconds"], 1)}
    worker.close()
    return out


def summary(goals: dict[str, list[dict]]) -> dict:
    rows = [row for found in goals.values() for row in found]

    def proved(row: dict, way: str) -> bool:
        return way in row and row[way]["proved"]

    def by_baseline(row: dict) -> bool:
        return any(run["proved"] for run in row.get("baselines", {}).values())

    def solved(row: dict) -> bool:
        return by_baseline(row) or any(proved(row, way) for way in ATTACKS)

    return {"needed": GOALS, "polynomials": len(goals),
            "families": len({PUBLISHED[name].family for name in goals}), "goals": len(rows),
            "separated": sum(row["squares"]["separated"] for row in rows),
            "proved": sum(map(solved, rows)),
            **{way: {"tried": sum(way in row for row in rows),
                     "proved": sum(proved(row, way) for row in rows)} for way in ATTACKS},
            "baselines": {"tried": sum("baselines" in row for row in rows),
                          "proved": sum(map(by_baseline, rows))},
            "always_proved": sorted(n for n, found in goals.items() if all(map(solved, found))),
            "never_proved": sorted(n for n, found in goals.items() if not any(map(solved, found)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=Path, required=True, help="where finished units are kept")
    parser.add_argument("--names", nargs="*", default=list(PUBLISHED), choices=PUBLISHED)
    parser.add_argument("--out", type=Path, help="only write the record of all finished units")
    args = parser.parse_args()
    args.units.mkdir(parents=True, exist_ok=True)
    units = {name: [args.units / f"{name.replace(' ', '_')}-{index}.json"
                    for index in range(CHANGES + 1)] for name in args.names}
    if not args.out:
        for index, name in itertools.product(range(CHANGES + 1), args.names):
            kept(units[name][index], functools.partial(look, name, index))
        return
    goals = {name: [{"index": index, **json.loads(path.read_text())}
                    for index, path in enumerate(paths) if path.exists()]
             for name, paths in units.items()}
    record = {"machine": platform.machine(), "summary": summary(goals), "sources": SOURCES,
              "goals": {name: {"family": PUBLISHED[name].family, "source": PUBLISHED[name].source,
                               "reason": PUBLISHED[name].reason, "rows": rows}
                        for name, rows in goals.items()}}
    args.out.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
