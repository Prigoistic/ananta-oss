"""Is choosing a lemma and its maps ever the hard part? Goals built to resist B5, and six attacks.

Every goal is a sum of terms f(m) * q^2 and one or three more squares, for a training lemma f >= 0,
affine maps m and an affine q (or q = 1). The extra squares mean that no part of the goal equals a
lemma image, so enumeration by slices (B5) has nothing to match. A goal counts only if a numeric
SDP says that it is not itself a sum of squares. The attacks see the goal, and know how its family
is drawn:

    table    an SDP whose columns are lemma images with unknown square multipliers. Its dual scores
             every image with integer maps up to height 2 in one linear pass, and the best join.
    below    without a cofactor each image stays below the goal everywhere. Fill the maps one
             variable at a time, drop those that rise above it, then subtract with backtracking.
    descent  `table` for maps that cannot be listed: gradient descent on the dual over real maps,
             rounded to the family's fractions.
    plane    with one extra square s^2, the goal is exactly s^2 on the plane q = 0. Find the plane
             by an exact square root, lift s, divide by q^2, and let the `lemma` baseline read the
             maps off the bare image. Found by the independent review of this probe.
    outliers B5's slices, but a slice may disagree with the goal on the few coefficients that the
             extra squares touch.
    earlier  the registered baselines of RLS-Hard, B5 included, at 5 seconds each.

`told` is no attack. It is handed the right maps, so it shows what a perfect choice would be worth.

A solve is an exact proof. On goals past the kernel's 256 terms the kernel proves the remainder,
and the rest is an exact identity. Needs the baselines extra: pip install -e '.[baselines]'.

    OMP_NUM_THREADS=2 python -m experiments.rls_hard.choice_probe --out record.json
"""

import argparse
import functools
import itertools
import json
import math
import platform
import random
import statistics
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cvxpy as cp
import numpy as np

from ananta.baselines import BASELINES, Budget, attempt
from ananta.baselines.core import OutOfBudget
from ananta.baselines.sdp import solve_gram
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
    sq,
)
from ananta.rls.polynomial import MAX_TERMS

FORMS = {name: sos.dehomogenized(sos.FORMS[name]) for name in sos.TRAIN_FORMS}
INTEGERS = {h: tuple(Fraction(v) for v in range(-h, h + 1)) for h in (1, 2)}
FRACTIONS = {top: tuple(sorted({Fraction(a, b) for a in range(-top, top + 1)
                                for b in range(1, top // 2 + 1)})) for top in (6, 12)}
CAP = 20.0
EARLIER_CAP = 5.0
NOT_SOS = -1e-6
REMAINDER_TERMS = 18
MAX_NODES = 300_000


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


def evaluated(poly: Poly, points: np.ndarray) -> np.ndarray:
    total = np.zeros(len(points))
    for power, c in poly.items():
        total += float(c) * np.prod(points ** np.array(power), axis=1)
    return total


def lemma_values(name: str, a, b):
    return sum(float(c) * a**i * b**j for (i, j), c in FORMS[name].items())


def lemma_slopes(name: str, a, b):
    return (sum(float(c) * i * a**(i - 1) * b**j for (i, j), c in FORMS[name].items() if i),
            sum(float(c) * j * a**i * b**(j - 1) for (i, j), c in FORMS[name].items() if j))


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
        if rank_two(row(maps[0], n), row(maps[1], n)):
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


def rank_two(one, two) -> bool:
    return any(one[i] * two[j] != one[j] * two[i]
               for i, j in itertools.combinations(range(1, len(one)), 2))


def expanded(term: Term, arity: int) -> Poly:
    name, maps, cofactor = term
    image = compose(FORMS[name], list(maps), arity)
    return mul(image, cofactor, cofactor) if cofactor else image


def remainder_evidence(rest: Poly, arity: int, budget: Budget) -> dict | None:
    for name in ("enumerate", "sdp_newton"):
        found = attempt(BASELINES[name], problem(names(arity), rest), Budget(min(2, budget.left())))
        if found.solved:
            return found.evidence["tree"]
    return None


def names(arity: int) -> list[str]:
    return [f"x{i}" for i in range(arity)]


def proves(poly: Poly, arity: int, terms: list[Term], budget: Budget) -> bool:
    """Whether these terms and squares for what they leave prove the goal exactly."""
    budget.tick()
    rest = add(poly, *(scale(expanded(t, arity), -1) for t in terms))
    if len(rest) > REMAINDER_TERMS:
        return False
    tree = remainder_evidence(rest, arity, budget) if rest else None
    if rest and tree is None:
        return False
    if len(poly) > MAX_TERMS:
        return True
    parts = [] if tree is None else [tree]
    for name, maps, cofactor in terms:
        node = lemma_node(sos.BASES[name].affine.id, dict(zip(sos.AFFINE, maps, strict=True)))
        parts.append(mul_node(node, sq(cofactor)) if cofactor else node)
    lemmas = [lemma.record() for name in sorted({t[0] for t in terms})
              for lemma in (sos.BASES[name].multiplied, sos.BASES[name].affine)]
    return budget.check(problem(names(arity), poly), {
        "kind": "proof", "lemmas": lemmas, "tree": add_node(*parts)})["verdict"] == "PROVED"


class Master:
    """The SDP p = sum of <S_c, f_c b b^T> + basis^T Q basis with S_c, Q >= 0, by columns f_c."""

    def __init__(self, poly: Poly, arity: int):
        self.arity, self.degree = arity, degree(poly)
        self.powers = monomials(arity, self.degree)
        self.at = {m: i for i, m in enumerate(self.powers)}
        self.half = monomials(arity, self.degree // 2)
        self.free = monomials(arity, (self.degree - 6) // 2)
        self.goal = self.vector(poly)
        points = np.random.default_rng(0).uniform(-1.3, 1.3, (len(self.powers) + 60, arity))
        table = np.prod(points[:, None, :] ** np.array(self.powers)[None], axis=2)
        self.lift = np.linalg.pinv(table)
        self.points = np.hstack([np.ones((len(points), 1)), points])
        self.squares = np.prod(points[:, None, :] ** np.array(self.free)[None], axis=2)
        self.gram = self.products({(0,) * arity: Fraction(1)}, self.half)

    def vector(self, poly: Poly) -> np.ndarray:
        out = np.zeros(len(self.powers))
        for m, c in poly.items():
            out[self.at[m]] = float(c)
        return out / np.abs(out).max()

    def products(self, poly: Poly, basis) -> np.ndarray:
        return np.stack([self.vector(mul(poly, {tuple(map(sum, zip(a, b, strict=True))):
                                                Fraction(1)})) for a in basis for b in basis], 1)

    def solve(self, images: list[Poly]):
        """(the margin, the dual functional scaled to weigh the points, each column's S)."""
        size = len(self.half)
        gram, margin = cp.Variable((size, size), symmetric=True), cp.Variable()
        total = self.gram @ cp.vec(gram, order="C")
        limits, weights = [gram - margin * np.eye(size) >> 0, margin <= 1], []
        for image in images:
            weights.append(cp.Variable((len(self.free),) * 2, symmetric=True))
            limits.append(weights[-1] >> 0)
            total = total + self.products(image, self.free) @ cp.vec(weights[-1], order="C")
        match = total == self.goal
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                cp.Problem(cp.Maximize(margin), [*limits, match]).solve(solver=cp.CLARABEL)
            except cp.error.SolverError:
                return None
        if margin.value is None:
            return None
        dual = match.dual_value
        return float(margin.value), dual * np.sign(dual[0]) @ self.lift, [w.value for w in weights]


def cofactors(weight: np.ndarray, basis) -> list[Poly | None]:
    """The affine q with integer coefficients up to 1 that a rank-one S = q q^T spells."""
    if len(weight) == 1:
        return [None]
    vector = np.linalg.eigh(weight)[1][:, -1]
    rounded = np.rint(vector / np.abs(vector).max())
    return [{m: Fraction(int(v)) for m, v in zip(basis, rounded, strict=True) if v}]


def finish(poly: Poly, master: Master, name: str, maps, budget: Budget) -> bool:
    """Prove the goal by one lemma image with these maps and whatever cofactor the SDP finds."""
    solved = master.solve([compose(FORMS[name], list(maps), master.arity)])
    return solved is not None and any(
        proves(poly, master.arity, [(name, tuple(maps), q)], budget)
        for q in cofactors(solved[2][0], master.free))


def by_columns(poly: Poly, arity: int, budget: Budget, price) -> bool:
    master, images, seen = Master(poly, arity), [], set()
    while True:
        budget.tick()
        solved = master.solve(images)
        if solved is None:
            return False
        fresh = [pick for pick in price(master, solved[1], budget) if pick not in seen]
        if not fresh:
            return False
        for name, rows in fresh:
            seen.add((name, rows))
            maps = [linear([*r[1:], r[0]], arity) for r in rows]
            images.append(compose(FORMS[name], maps, arity))
            if rank_two(*rows) and finish(poly, master, name, maps, budget):
                return True


@functools.cache
def listed(arity: int) -> np.ndarray:
    """Every affine map with integers up to 2, up to its sign, as constant and coefficients."""
    rows = np.array(list(itertools.product(range(-2, 3), repeat=arity + 1)))
    lead = np.array([next((v for v in r[1:] if v), 0) for r in rows])
    return rows[lead > 0]


def table_price(master: Master, dual: np.ndarray, budget: Budget, keep: int = 6):
    rows, k = listed(master.arity), len(master.free)
    at = (rows @ master.points.T).astype(np.float32)
    weights = np.stack([dual * master.squares[:, i] * master.squares[:, j]
                        for i in range(k) for j in range(k)], 1).astype(np.float32)
    best = []
    for name in FORMS:
        for i in range(len(rows)):
            values = lemma_values(name, at[i][None], at)
            local = (values @ weights).reshape(-1, k, k)
            low = np.linalg.eigvalsh(local)[:, 0] / (np.abs(values).mean(1) + 1e-3)
            best += [(float(low[j]), name, i, int(j)) for j in np.argpartition(low, 2)[:2]]
        budget.tick()
    return [(name, tuple(tuple(Fraction(int(v)) for v in rows[x]) for x in (i, j)))
            for score, name, i, j in sorted(best)[:keep] if score < 0]


def descent_price(master: Master, dual: np.ndarray, budget: Budget, values, keep: int = 6,
                  starts: int = 400, steps: int = 200):
    """Local minima of the dual over real maps and one square multiplier, rounded to `values`."""
    rng, grid, found = np.random.default_rng(len(dual)), np.array([float(v) for v in values]), []
    for name in FORMS:
        state = [rng.normal(size=(starts, 2, master.arity + 1)) * 2,
                 rng.normal(size=(starts, len(master.free)))]
        first, second = [np.zeros_like(s) for s in state], [np.zeros_like(s) for s in state]
        for step in range(1, steps + 1):
            a, b = (state[0][:, i] @ master.points.T for i in (0, 1))
            q = state[1] @ master.squares.T
            image = lemma_values(name, a, b)
            value = image * q * q
            norm = np.linalg.norm(value, axis=1, keepdims=True) + 1e-12
            score = (value @ dual)[:, None] / norm
            pull = dual / norm - score * value / norm**2
            slopes = lemma_slopes(name, a, b)
            slope = [np.stack([(pull * q * q * s) @ master.points for s in slopes], 1),
                     (pull * image * 2 * q) @ master.squares]
            for i, g in enumerate(slope):
                first[i] = 0.9 * first[i] + 0.1 * g
                second[i] = 0.999 * second[i] + 0.001 * g * g
                state[i] = state[i] - 0.05 * (first[i] / (1 - 0.9**step)
                                              / (np.sqrt(second[i] / (1 - 0.999**step)) + 1e-12))
            budget.tick()
        found += [(float(score[i, 0]), name, state[0][i]) for i in np.argsort(score[:, 0])[:60]]
    picks = []
    for score, name, maps in sorted(found, key=lambda f: f[0]):
        lead = maps[:, 1:][np.arange(2), np.abs(maps[:, 1:]).argmax(1)]
        near = np.abs((maps * np.sign(lead)[:, None])[..., None] - grid).argmin(-1)
        pick = (name, tuple(tuple(values[v] for v in r) for r in near))
        if score < 0 and pick not in picks and all(any(r[1:]) for r in pick[1]):
            picks.append(pick)
        if len(picks) == keep:
            break
    return picks


def below(poly: Poly, arity: int, budget: Budget, values, terms: int) -> bool:
    rng, grid = np.random.default_rng(0), np.array([float(v) for v in values])
    pairs = np.array(list(itertools.product(grid, repeat=2)))
    order = sorted(range(arity), key=lambda i: -sum(not any(e for j, e in enumerate(m) if j != i)
                                                    for m in poly))
    nodes = {name: pairs[:, :, None] for name in FORMS}
    for depth in range(1, arity + 1):
        live, points = order[:depth], np.zeros((900, arity))
        points[:, live] = (rng.normal(size=(900, depth))
                           * np.exp(rng.uniform(-1.5, 1.8, (900, 1))))
        if depth == 1:
            points[:, live[0]] = np.linspace(-6, 6, 900)
        goal_at = evaluated(poly, points)
        ranked = np.argsort(goal_at)
        points, goal_at = points[ranked], goal_at[ranked]
        ceiling = goal_at + 1e-9 * (1 + np.abs(goal_at))
        basis = np.hstack([np.ones((900, 1)), points[:, live]])
        for name, old in nodes.items():
            if len(old) * len(pairs) > MAX_NODES * 10:
                raise OutOfBudget("nodes")
            grown = np.concatenate([np.broadcast_to(old[:, None], (len(old), len(pairs), 2, depth)),
                                    np.broadcast_to(pairs[None, :, :, None],
                                                    (len(old), len(pairs), 2, 1))], 3)
            grown = grown.reshape(-1, 2, depth + 1)
            slopes = grown[:, :, 1:]
            lead = np.take_along_axis(slopes, (slopes != 0).argmax(2)[..., None], 2)[..., 0]
            grown = grown[(lead >= 0).all(1)]  # each map's sign is free
            for start, stop in ((0, 30), (30, 200), (200, 900)):
                kept = []
                for i in range(0, len(grown), 50_000):
                    budget.tick()
                    block = grown[i:i + 50_000]
                    a, b = (block[:, j] @ basis[start:stop].T for j in (0, 1))
                    kept.append(block[(lemma_values(name, a, b) <= ceiling[start:stop]).all(1)])
                grown = np.concatenate(kept) if kept else grown
            nodes[name] = grown
    place = [0, *(live.index(i) + 1 for i in range(arity))]
    exact = {float(v): v for v in values}
    picks = [(name, tuple(tuple(exact[r[p]] for p in place) for r in maps.tolist()))
             for name, found in nodes.items() for maps in found]
    picks = [pick for pick in picks if rank_two(*pick[1])]
    if not picks:
        return False
    at = np.hstack([np.ones((900, 1)), points])
    images = np.stack([lemma_values(name, *(at @ np.array(r, dtype=float) for r in rows))
                       for name, rows in picks])

    def subtract(rest_at, rest, options, chosen) -> bool:
        budget.tick()
        if chosen and len(rest) <= REMAINDER_TERMS and proves(poly, arity, chosen, budget):
            return True
        if len(chosen) == terms:
            return False
        options = options[(images[options] <= rest_at + 1e-7 * (1 + np.abs(goal_at))).all(1)]
        left = np.log1p(np.maximum(rest_at - images[options], 0)).mean(1)
        for i in options[np.argsort(left)]:
            name, rows = picks[i]
            term = (name, tuple(linear([*r[1:], r[0]], arity) for r in rows), None)
            if subtract(rest_at - images[i], add(rest, scale(expanded(term, arity), -1)),
                        options, [*chosen, term]):
                return True
        return False

    return subtract(goal_at, poly, np.arange(len(picks)), [])


def square_root(poly: Poly) -> Poly | None:
    """The polynomial whose square this is, by its terms from the largest down."""
    lead = max(poly)
    top = poly[lead]
    if top < 0 or any(e % 2 for e in lead):
        return None
    ends = (math.isqrt(top.numerator), math.isqrt(top.denominator))
    if (ends[0]**2, ends[1]**2) != (top.numerator, top.denominator):
        return None
    lead = tuple(e // 2 for e in lead)
    root = {lead: Fraction(*ends)}
    while rest := add(poly, scale(mul(root, root), -1)):
        largest = max(rest)
        power = tuple(a - b for a, b in zip(largest, lead, strict=True))
        if min(power) < 0 or power >= min(root):
            return None
        root[power] = rest[largest] / (2 * root[lead])
    return root


def quotient(poly: Poly, divisor: Poly) -> Poly | None:
    lead, out = max(divisor), {}
    while poly:
        largest = max(poly)
        power = tuple(a - b for a, b in zip(largest, lead, strict=True))
        if min(power) < 0:
            return None
        out[power] = poly[largest] / divisor[lead]
        poly = add(poly, scale(mul({power: out[power]}, divisor), -1))
    return out


@functools.cache
def sparse_squares(arity: int) -> tuple[list, np.ndarray, np.ndarray]:
    """The monomials, the triples of them and the coefficients that a goal's extra square uses."""
    powers = monomials(arity, 4)
    return (powers, np.array(list(itertools.combinations(range(len(powers)), 3))),
            np.array(list(itertools.product((-2, -1, 1, 2), repeat=3))))


def plane(poly: Poly, arity: int, budget: Budget) -> bool:
    powers, triples, signs = sparse_squares(arity)
    for rows in itertools.product((-1, 0, 1), repeat=arity + 1):
        gone = next((i for i in range(arity) if rows[i]), None)
        if gone is None or rows[gone] < 0:
            continue
        budget.tick()
        factor = linear(rows, arity)
        on_plane = [linear([int(i == j) for j in range(arity)] + [0], arity) for i in range(arity)]
        on_plane[gone] = add(on_plane[gone], scale(factor, -1))
        shown = compose(poly, on_plane, arity)
        root = square_root(shown) if shown else None
        if root is None:
            continue
        images = [compose({m: Fraction(1)}, on_plane, arity) for m in powers]
        at = {m: i for i, m in enumerate(sorted(set(root).union(*images)))}
        table = np.zeros((len(powers), len(at)))
        for i, image in enumerate(images):
            for m, c in image.items():
                table[i, at[m]] = float(c)
        wanted = np.zeros(len(at))
        for m, c in root.items():
            wanted[at[m]] = float(c)
        for sign in signs:
            sums = np.einsum("tim,i->tm", table[triples], sign)
            for triple in triples[(np.abs(sums - wanted) < 1e-9).all(1)]:
                square = {powers[i]: Fraction(int(c)) for i, c in zip(triple, sign, strict=True)}
                image = quotient(add(poly, scale(mul(square, square), -1)), mul(factor, factor))
                if not image:
                    continue
                found = attempt(BASELINES["lemma"], problem(names(arity), image),
                                Budget(budget.left()))
                if found.verdict != "PROVED":
                    continue
                tree = add_node(mul_node(found.evidence["tree"], sq(factor)), sq(square))
                if budget.check(problem(names(arity), poly),
                                {**found.evidence, "tree": tree})["verdict"] == "PROVED":
                    return True
    return False


def times(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    """Products of polynomials in one variable, each row the coefficients of one."""
    out = np.zeros((len(one), one.shape[1] + two.shape[1] - 1))
    for i in range(one.shape[1]):
        out[:, i:i + two.shape[1]] += one[:, i:i + 1] * two
    return out


def on_axis(name: str, constants, slopes, factor) -> np.ndarray:
    """The coefficients of f(a, b) q^2 on an axis, for rows of (a, b) and one q as (g, e)."""
    a, b = (np.column_stack([constants[:, i], slopes[:, i]]) for i in (0, 1))
    q = np.broadcast_to(np.array(factor, dtype=float), (len(a), 2))
    out = np.zeros((len(a), 9))
    for (i, j), c in FORMS[name].items():
        term = times(q, q)
        for part in [a] * i + [b] * j:
            term = times(term, part)
        out[:, :term.shape[1]] += float(c) * term
    return out


def agree(found: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    return np.abs(found - wanted) <= 1e-9 * (1 + np.abs(wanted))


def outliers(poly: Poly, arity: int, budget: Budget, values) -> bool:
    grid = np.array([float(v) for v in values])
    index = np.array(list(itertools.product(range(len(grid)), repeat=2)))
    pairs, none, everything = grid[index], np.zeros((len(index), 2)), np.arange(len(index))
    axes = [np.array([float(poly.get(tuple(d if j == i else 0 for j in range(arity)), 0))
                      for d in range(9)]) for i in range(arity)]
    master, seen = Master(poly, arity), set()

    def first_slices(name, axis, need):
        """(agreements, constants, slopes, the factor's constant) on one axis, best first. The
        squares may have missed the constant or the top coefficient, so one of them is trusted."""
        found = set()
        for g, e in ((0, 1), (1, 0), (1, 1), (1, -1)):
            low = np.flatnonzero(agree(on_axis(name, pairs, none, (g, 0))[:, 0], axes[axis][0]))
            top = np.flatnonzero(agree(on_axis(name, none, pairs, (0, e))[:, 8], axes[axis][8]))
            for constants, slopes in ((everything, top), (low, everything)):
                size = len(constants) * len(slopes)
                for start in range(0, size if size <= 6_000_000 else 0, 400_000):
                    budget.tick()
                    at = np.arange(start, min(start + 400_000, size))
                    one, two = constants[at % len(constants)], slopes[at // len(constants)]
                    shown = on_axis(name, pairs[one], pairs[two], (g, e))
                    count = agree(shown, axes[axis]).sum(1)
                    found |= {(int(count[i]), int(one[i]), int(two[i]), g)
                              for i in np.flatnonzero((count >= need) & shown.any(1))}
        return sorted(found, reverse=True)[:60]

    def next_slices(name, axis, constant, g):
        budget.tick()
        best = []
        for e in (-1, 0, 1):
            shown = on_axis(name, np.broadcast_to(pairs[constant], pairs.shape), pairs, (g, e))
            count = agree(shown, axes[axis])[:, 1:].sum(1)
            best += [(int(count[i]), int(i)) for i in np.argsort(-count)[:6] if count[i] >= 4]
        best.sort(reverse=True)
        return [i for count, i in best if count >= best[0][0] - 1][:6]

    for need, name, axis in itertools.product((7, 6, 5), FORMS, range(arity)):
        for _, constant, slope, g in first_slices(name, axis, need):
            choices = [[slope] if i == axis else next_slices(name, i, constant, g)
                       for i in range(arity)]
            for picked in itertools.product(*choices):
                if (name, constant, picked) in seen:
                    continue
                seen.add((name, constant, picked))
                rows = [[values[index[i][side]] for i in (constant, *picked)] for side in (0, 1)]
                if rank_two(*rows) and finish(poly, master, name,
                                              [linear([*r[1:], r[0]], arity) for r in rows],
                                              budget):
                    return True
    return False


def run(name: str, index: int) -> dict:
    family = FAMILIES[name]
    poly, terms = goal(name, index)
    n = family.arity

    def told(budget):
        lemma, maps, _ = terms[0]
        return finish(poly, Master(poly, n), lemma, maps, budget)

    attacks = {"table": lambda budget: by_columns(poly, n, budget, table_price),
               "below": lambda budget: below(poly, n, budget, family.values, family.terms),
               "descent": lambda budget: by_columns(poly, n, budget, functools.partial(
                   descent_price, values=family.values)),
               "plane": lambda budget: plane(poly, n, budget),
               "outliers": lambda budget: outliers(poly, n, budget, family.values), "told": told}
    out = {}
    for attack in family.attacks:
        if attack == "earlier":
            tries = [attempt(solve, problem(names(n), poly), Budget(EARLIER_CAP))
                     for solve in BASELINES.values()]
            out[attack] = [any(t.solved for t in tries), sum(t.seconds for t in tries)]
            continue
        budget = Budget(CAP)
        try:
            solved = attacks[attack](budget)
        except OutOfBudget:
            solved = False
        out[attack] = [solved, time.perf_counter() - budget.started]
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
