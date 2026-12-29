"""Is choosing a lemma and its maps ever the hard part? Goals built to resist B5, and six attacks.

Every goal is a sum of terms f(m) * q^2 and one or three more squares, for a training lemma f >= 0,
affine maps m and an affine q (or q = 1). The extra squares mean that no part of the goal equals a
lemma image, so enumeration by slices (B5) has nothing to match. A goal counts only if a numeric
SDP says that it is not itself a sum of squares. The attacks are registered baselines. They see the
goal alone, and each follows one schedule whatever the family:

    table    `columns`: an SDP whose columns are lemma images with unknown square multipliers. Its
             dual scores every image with integer maps up to height 2, and the best join.
    below    without a factor each image stays below the goal everywhere. Fill the maps one
             variable at a time, drop those that rise above it, then subtract up to three.
    descent  `columns` for maps that cannot be listed: gradient descent on the dual over real maps,
             rounded to fractions.
    plane    with one extra square s^2, the goal is exactly s^2 on the plane q = 0. Find the plane
             by an exact square root, lift s, divide by q^2, and let the `lemma` baseline read the
             maps off the bare image. Found by the independent review of this probe.
    outliers B5's slices, but a slice may disagree with the goal on the few coefficients that the
             extra squares touch.
    earlier  the eight baselines registered before these attacks, B5 included, at 5 seconds each.

`told` is no attack. It is handed the right maps, so it shows what a perfect choice would be worth.

A solve is an exact proof. On goals past the kernel's 256 terms, where every baseline gives up, the
search of `below` runs on its own: the kernel proves the remainder, and the rest is an exact
identity. Needs the baselines extra: pip install -e '.[baselines]'.

    OMP_NUM_THREADS=2 python -m experiments.rls_hard.choice_probe --out record.json
"""

import argparse
import itertools
import json
import platform
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ananta.baselines import BASELINES, Budget, OutOfBudget, Solve, attempt, below, images
from ananta.baselines.cone import Cone, rounded
from ananta.baselines.core import Evidence
from ananta.baselines.sdp import solve_gram
from ananta.domains import sos
from ananta.domains.algebra import (
    Poly,
    add,
    compose,
    degree,
    linear,
    monomials,
    mul,
    problem,
    scale,
)
from ananta.rls.polynomial import MAX_TERMS

INTEGERS = {h: tuple(Fraction(v) for v in range(-h, h + 1)) for h in (1, 2)}
FRACTIONS = {top: tuple(sorted({Fraction(a, b) for a in range(-top, top + 1)
                                for b in range(1, top // 2 + 1)})) for top in (6, 12)}
CAP = 20.0
EARLIER_CAP = 5.0
NOT_SOS = -1e-6
EARLIER = ("sdp_full", "sdp_newton", "enumerate", "refute", "lemma", "lemma_all", "slices",
           "slices_all")
ATTACKS = {"table": "columns", "below": "below", "descent": "descent", "plane": "plane",
           "outliers": "outliers"}


@dataclass(frozen=True)
class Family:
    arity: int
    terms: int
    cofactor: bool
    values: tuple[Fraction, ...]
    items: int
    attacks: tuple[str, ...]
    squares: int = 1


FAMILIES = {
    "one image": Family(3, 1, False, INTEGERS[2], 24, ("table", "below", "earlier", "told")),
    "dense sum, 4 variables": Family(4, 2, False, INTEGERS[2], 24, ("below",)),
    "dense sum, 6 variables": Family(6, 3, False, INTEGERS[2], 24, ("below",)),
    "cofactor": Family(3, 1, True, INTEGERS[2], 24, ("table", "earlier", "told")),
    "27 fractions": Family(3, 1, False, FRACTIONS[6], 12, ("below", "descent", "told")),
    "27 fractions, cofactor": Family(3, 1, True, FRACTIONS[6], 12,
                                     ("table", "below", "descent", "plane", "told")),
    "93 fractions, cofactor": Family(3, 1, True, FRACTIONS[12], 12,
                                     ("table", "below", "descent", "plane", "earlier", "told")),
    "93 fractions, cofactor, 3 squares": Family(3, 1, True, FRACTIONS[12], 12,
                                                ("descent", "plane", "outliers", "earlier",
                                                 "told"), 3),
}
Term = tuple[str, tuple[Poly, Poly], Poly | None]


def is_sos(poly: Poly, arity: int) -> bool | None:
    top = max(map(abs, poly.values()))
    solved = solve_gram(scale(poly, 1 / top), monomials(arity, degree(poly) // 2), Budget(60))
    return None if solved is None else solved[1] > NOT_SOS


def drawn(rng: random.Random, family: Family) -> tuple[Poly, list[Term]]:
    n = family.arity

    def affine(values):
        while True:
            form = linear([rng.choice(values) for _ in range(n + 1)], n)
            if degree(form):
                return form

    terms: list[Term] = []
    while len(terms) < family.terms:
        maps = (affine(family.values), affine(family.values))
        if images.independent((row(maps[0], n), row(maps[1], n))):
            terms.append((rng.choice(sos.TRAIN_FORMS), maps,
                          affine(INTEGERS[1]) if family.cofactor else None))
    squares = [{m: Fraction(rng.choice((-2, -1, 1, 2)))
                for m in rng.sample(monomials(n, 4 if family.cofactor else 3), 3)}
               for _ in range(family.squares)]
    return add(*(expanded(t, n) for t in terms), *(mul(s, s) for s in squares)), terms


def goal(name: str, index: int) -> tuple[Poly, list[Term]]:
    """The first draw that is not itself a sum of squares."""
    family = FAMILIES[name]
    for draw in itertools.count():
        poly, terms = drawn(random.Random(f"choice_probe:{name}:{index}:{draw}"), family)
        if is_sos(poly, family.arity) is False:
            return poly, terms


def row(form: Poly, arity: int) -> list[Fraction]:
    """An affine form's constant, then its coefficients."""
    units = [tuple(int(i == j) for j in range(arity)) for i in range(arity)]
    return [form.get(m, Fraction(0)) for m in [(0,) * arity, *units]]


def expanded(term: Term, arity: int) -> Poly:
    name, maps, cofactor = term
    image = compose(images.FORMS[name], list(maps), arity)
    return mul(image, cofactor, cofactor) if cofactor else image


def names(arity: int) -> list[str]:
    return [f"x{i}" for i in range(arity)]


def told(poly: Poly, arity: int, term: Term, budget: Budget) -> Evidence | None:
    """The goal's proof from its planted lemma and maps. The SDP still has to find the factor."""
    name, maps, _ = term
    image = images.Image(name, tuple(tuple(row(m, arity)) for m in maps))
    found = Cone(poly).solve([image], budget)
    choices = rounded([image], found) if found else ()
    return images.first_proof(problem(names(arity), poly), poly, choices, budget)


def past_the_kernel(poly: Poly, budget: Budget) -> bool:
    """Whether `below` finds images that leave nothing of the goal or what the kernel proves."""
    try:
        return any(not (rest := images.remainder(poly, found)) or images.squares(rest, budget)
                   for found in below.sums(poly, budget))
    except OutOfBudget:
        return False


def run(name: str, index: int) -> dict:
    arity, (poly, terms) = FAMILIES[name].arity, goal(name, index)

    def tried(solve: Solve, seconds: float = CAP) -> list:
        found = attempt(solve, problem(names(arity), poly), Budget(seconds))
        return [found.verdict == "PROVED", found.seconds]

    out = {}
    for attack in FAMILIES[name].attacks:
        if attack == "earlier":
            tries = [tried(BASELINES[old], EARLIER_CAP) for old in EARLIER]
            out[attack] = [any(solved for solved, _ in tries), sum(took for _, took in tries)]
        elif attack == "told":
            out[attack] = tried(lambda _, budget: told(poly, arity, terms[0], budget))
        elif attack == "below" and len(poly) > MAX_TERMS:
            budget = Budget(CAP)
            out[attack] = [past_the_kernel(poly, budget), time.perf_counter() - budget.started]
        else:
            out[attack] = tried(BASELINES[ATTACKS[attack]])
    return {"terms": len(poly), **out}


def summary(name: str, rows: list[dict]) -> dict:
    out = {"goals": len(rows), "most_terms": max(r["terms"] for r in rows)}
    for attack in FAMILIES[name].attacks:
        times = [r[attack][1] for r in rows if r[attack][0]]
        out[attack] = {"solved": len(times),
                       "median_seconds": round(statistics.median(times), 2) if times else None,
                       "max_seconds": round(max(times), 2) if times else None}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--families", nargs="*", default=list(FAMILIES), choices=FAMILIES)
    parser.add_argument("--items", type=int, help="goals per family, for a quick look")
    parser.add_argument("--workers", type=int, default=2, help="each needs up to 2.5 GB of memory")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {name: [pool.submit(run, name, i)
                       for i in range(args.items or FAMILIES[name].items)]
                for name in args.families}
        record = {"machine": platform.machine(), "workers": args.workers, "cap_seconds": CAP,
                  "earlier_cap_seconds": EARLIER_CAP,
                  "families": {name: summary(name, [job.result() for job in rows])
                               for name, rows in jobs.items()}}
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
