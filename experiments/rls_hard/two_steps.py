"""Goals that are two steps deep, and the attacks that prove them without taking either step.

Try 2 of the choice plan (docs/design/2026-12-28-choice-plan.md, section 4). Such a goal needs a
lemma that the library lacks and that must first be proved from one it has. Here that lemma is a
core made from images A and B of the training lemmas,

    sum, factors, product    A + B, A q^2 + B r^2 for affine q and r, and A B
    composition              one image under quadratic maps
    am-gm                    A^2 B + A B^2 + 1 - 3 A B

and dense squares hide it. They are large where the functional that separates the core from the
sums of squares is small, and `share` says how far they stop short of making the goal a sum of
squares. In the settings with zeros, all squares vanish where the core does. No design holds up:

    degree 2, degree 4   one SDP finds a multiplier s > 0 of this degree and squares for s * goal.
                         It uses no lemma. That is enough for the goals without zeros.
    zeros                the repair for goals that have some: only squares that vanish at the
                         goal's rational zeros, found by Newton's method, and a quadratic s.
    ideal                the same for am-gm, whose zeros are irrational or multiple. They give both
                         images away, because few maps make an image that is 1 at all of them. So
                         only squares from the ideal of A - 1 and B - 1 are allowed.

`told` is the control. It gets the core with its proof, and must find the squares. "proved" always
means a proof that the kernel accepted. `separated` says that an exact functional proves the goal
to be no sum of squares. For am-gm with zeros the SDP only finds no room: squares with irrational
coefficients may add up to such a goal. The registered baselines run as they do for try 1.

`cell` measures the SDP on a dense goal of every shape that fits the kernel's 256 terms, for
multipliers of degree 0, 2 and 4 and the largest with a proof that the kernel can check.

Goals of the split "confirmation" are reserved: nothing in this repository draws them. Finished
units are kept in a directory, so a run can stop, resume or be split. The baselines' rows can also
come from another machine, with `--baselines FILE`, and each names the machine that made it.

    OMP_NUM_THREADS=1 python -m experiments.rls_hard.two_steps --units DIR --out record.json
"""

import argparse
import functools
import itertools
import json
import math
import multiprocessing
import platform
import random
import resource
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ananta.baselines import BASELINES, Budget
from ananta.baselines.images import FORMS, independent
from ananta.domains import sos
from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    cancel_node,
    compose,
    const,
    const_node,
    degree,
    evaluate,
    lemma_node,
    linear,
    monomials,
    mul,
    mul_node,
    problem,
    scale,
    scale_node,
    sq,
)
from ananta.rls.polynomial import MAX_PRODUCTS, MAX_TERMS
from experiments.rls_hard import choice_probe as probe
from experiments.rls_hard.dense_look import (
    digest,
    joined,
    kept,
    registered,
    take_baselines,
    timed,
    unit,
)
from experiments.rls_hard.dense_squares import SPLITS, dyadic, values
from experiments.rls_hard.multiplier_sdp import (
    Found,
    Point,
    View,
    arity,
    in_ideal,
    moved,
    plain,
    proof,
    sampled,
    search,
    separated,
    vanishing,
)

CAP = 60.0
TOLD_CAP = 30.0
GOALS = 8
SHARES = (0.5, 0.01)
FAMILY = probe.FRACTIONS[6]
SPOTS = tuple(sorted({Fraction(a, b) for a in range(-3, 4) for b in (1, 2)}))
LEAST = -1e-4
FLOOR = 1e-3
SQUARE_BITS = 14
SMALLEST, LARGEST, HALVINGS = -40.0, 8.0, 10
STARTS, ROUNDS, SPREAD_BITS = 3000, 150, 12
BLUR, FEW = 1e-3, 8
ATTACKS = ("degree 2", "degree 4", "zeros", "ideal", *BASELINES)
LEMMAS = [lemma.record() for name in sos.TRAIN_FORMS
          for lemma in (sos.BASES[name].multiplied, sos.BASES[name].affine)]
Part = tuple[Poly, dict]


@dataclass(frozen=True)
class Core:
    """A nonnegative polynomial, the node that proves it, and the squares a goal may add to it."""

    poly: Poly
    node: dict
    face: Callable[[Poly], View | None] = plain


@dataclass(frozen=True)
class Goal:
    """`margin` is a bound from above on the SDP's for the squares that the core allows."""

    poly: Poly
    core: Core
    margin: float
    separated: bool
    draws: int


def affine(rows: Sequence[Sequence[Fraction]]) -> list[Poly]:
    return [linear([*row[1:], row[0]], len(row) - 1) for row in rows]


def drawn_maps(rng: random.Random, n: int) -> list[Poly]:
    while True:
        rows = tuple(tuple(rng.choice(FAMILY) for _ in range(n + 1)) for _ in range(2))
        if independent(rows):
            return affine(rows)


def image(name: str, maps: Sequence[Poly]) -> Part:
    return (compose(FORMS[name], list(maps), arity(maps[0])),
            lemma_node(sos.BASES[name].affine.id, dict(zip(sos.AFFINE, maps, strict=True))))


def images(rng: random.Random, n: int) -> list[Part]:
    return [image(rng.choice(sos.TRAIN_FORMS), drawn_maps(rng, n)) for _ in range(2)]


def total(*parts: Part) -> Part:
    return add(*(poly for poly, _ in parts)), add_node(*(node for _, node in parts))


def times(*parts: Part) -> Part:
    return mul(*(poly for poly, _ in parts)), mul_node(*(node for _, node in parts))


def am_gm(one: Part, two: Part) -> Part:
    """A^2 B + A B^2 + 1 - 3 A B >= 0 for A, B >= 0. Times 1 + A + B it is
    (1 - A B)^2 + A (1 - B)^2 + B (1 - A)^2 + A B ((A + B/2 - 3/2)^2 + 3/4 (B - 1)^2)."""
    (a, above_a), (b, above_b) = one, two
    core = add(mul(a, a, b), mul(a, b, b), const(1, arity(a)), scale(mul(a, b), -3))
    middle = add(a, scale(b, Fraction(1, 2)), const(Fraction(-3, 2), arity(a)))
    return core, cancel_node(
        add_node(const_node(1), above_a, above_b),
        add_node(sq(less_one(mul(a, b))), mul_node(above_a, sq(less_one(b))),
                 mul_node(above_b, sq(less_one(a))),
                 mul_node(above_a, above_b, add_node(
                     sq(middle), scale_node(Fraction(3, 4), sq(less_one(b)))))), core)


def less_one(poly: Poly) -> Poly:
    return add(poly, const(-1, arity(poly)))


def two_images(rng: random.Random, n: int) -> Core:
    return Core(*total(*images(rng, n)))


def with_factors(rng: random.Random) -> Core:
    return Core(*total(*(times(part, (mul(q, q), sq(q))) for part, q in
                         zip(images(rng, 3), drawn_maps(rng, 3), strict=True))))


def product(rng: random.Random) -> Core:
    return Core(*times(*images(rng, 2)))


def composition(rng: random.Random) -> Core | None:
    maps = [{m: Fraction(c) for m in monomials(2, 2) if (c := rng.randint(-2, 2))}
            for _ in range(2)]
    return Core(*image(rng.choice(sos.TRAIN_FORMS), maps)) if all(maps) else None


def means(rng: random.Random) -> Core:
    return Core(*am_gm(*images(rng, 2)))


def means_with_zeros(rng: random.Random) -> Core:
    """am-gm is 0 only where A = B = 1, so its squares are (f (A - 1) + g (B - 1))^2."""
    one, two = images(rng, 2)
    return Core(*am_gm(one, two),
                functools.partial(in_ideal, u=less_one(one[0]), v=less_one(two[0])))


def two_images_with_zeros(rng: random.Random) -> Core | None:
    """Two images that both vanish at one to three planted points."""
    zeros = [(Fraction(1), *(rng.choice(SPOTS) for _ in range(3)))
             for _ in range(rng.randint(1, 3))]
    places = np.array(zeros, dtype=float)
    table = np.array(list(itertools.product(range(len(FAMILY)), repeat=4)))
    shown = np.array(list(map(float, FAMILY)))[table] @ places.T
    through = table[(np.abs(np.abs(shown) - 1) < 1e-9).all(1)].tolist()
    if np.linalg.matrix_rank(places) < len(zeros) or len(through) < 2:
        return None
    chosen = [[[FAMILY[i] for i in row] for row in rng.sample(through, 2)] for _ in range(2)]
    if not all(map(independent, chosen)):
        return None
    return Core(*total(*(image(rng.choice(sos.TRAIN_FORMS), affine(rows)) for rows in chosen)),
                functools.partial(vanishing, zeros=zeros))


CORES = {
    "sum": functools.partial(two_images, n=3),
    "sum, 4 variables": functools.partial(two_images, n=4),
    "factors": with_factors,
    "product": product,
    "composition": composition,
    "am-gm": means,
    "sum with zeros": two_images_with_zeros,
    "am-gm with zeros": means_with_zeros,
}
SETTINGS = {f"{name}, {share:g}": (core, share)
            for name, core in CORES.items() for share in SHARES}


def seed(setting: str, index: int, split: str) -> str:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}")
    return f"two_steps:{split}:{setting}:{index}"


def goal(name: str, index: int, split: str = "tuning") -> Goal:
    """The first draw of this seed for which the SDP finds no room at degree 0."""
    make, share = SETTINGS[name]
    for draw in itertools.count(1):
        rng = random.Random(f"{seed(name, index, split)}:{draw}")
        core = make(rng)
        if core is None or degree(core.poly) < 6:
            continue
        poly = dense(core, share, np.random.default_rng(rng.getrandbits(64)))
        margin = 0.0 if poly is None else room(core.face(poly))
        if margin < LEAST:
            found = search(plain(poly), 0)
            if found and found.lowest <= 0:
                return Goal(poly, core, margin, separated(found, poly), draw)


def room(view: View | None) -> float:
    """The most that the SDP's margin can be without a multiplier, or 0 where there is none."""
    found = search(view, 0) if view else None
    return found.bound if found else 0.0


def dense(core: Core, share: float, rng: np.random.Generator) -> Poly | None:
    """The core under dense squares of this share of the size that makes a sum of squares."""
    view = core.face(core.poly)
    found = search(view, 0) if view else None
    if not found or found.bound > LEAST:
        return None
    half, columns = found.fit.half, directions(found, rng)

    def grown(size: float) -> Poly:
        heights = np.log2(np.abs(columns).max(1) * math.sqrt(size))
        units = [Fraction(2) ** (math.floor(height) - SQUARE_BITS) for height in heights]
        squares = [view.back({m: unit * c for m, v, unit in zip(half, column, units, strict=True)
                              if (c := round(v * math.sqrt(size) / unit))},
                             found.fit.degree // 2) for column in columns.T.tolist()]
        return add(core.poly, *(mul(square, square) for square in squares))

    def short(size: float) -> bool:
        return room(core.face(grown(size))) < 0

    low, high = SMALLEST, LARGEST
    if not short(2**low) or short(2**high):
        return None
    for _ in range(HALVINGS):
        middle = (low + high) / 2
        low, high = (middle, high) if short(2**middle) else (low, middle)
    return grown(share * 2**low)


def directions(found: Found, rng: np.random.Generator) -> np.ndarray:
    """As many squares as the basis has members, as columns, and large where the functional that
    separates the core from the sums of squares is small."""
    shown = found.fit.squares
    moments = (shown * found.weights[:, None]).T @ shown
    weight, axes = np.linalg.eigh(moments / np.trace(moments))
    drawn = rng.normal(size=moments.shape) / len(moments)
    return found.fit.basis @ (axes / np.sqrt(np.maximum(weight, 0) + FLOOR) @ axes.T @ drawn)


def accepted(goal: Poly, node: dict | None, budget: Budget, lemmas: Sequence[dict] = ()) -> bool:
    budget.tick()
    if node is None:
        return False
    evidence = {"kind": "proof", "lemmas": list(lemmas), "tree": node}
    return budget.check(problem(probe.names(arity(goal)), goal), evidence)["verdict"] == "PROVED"


def told(goal: Goal, budget: Budget) -> bool:
    """The core by its own proof, and squares for what is left."""
    view = goal.core.face(add(goal.poly, scale(goal.core.poly, -1)))
    node = proof(view, 0)[1] if view else None
    return accepted(goal.poly, node and add_node(goal.core.node, node), budget, LEMMAS)


def by_multiplier(view: View, extra: int, budget: Budget) -> bool:
    found, node = proof(view, extra)
    if found:
        budget.trace.append(f"squares={len(found.fit.half)} margin={found.margin:.1e} "
                            f"bound={found.bound:.1e}")
    return accepted(view.goal, node, budget)


def by_zeros(goal: Poly, budget: Budget) -> bool:
    zeros = rational(goal, singular(goal))
    budget.trace.append(f"zeros={len(zeros)}")
    return bool(zeros) and by_multiplier(vanishing(goal, zeros), 2, budget)


def by_ideal(goal: Poly, budget: Budget) -> bool:
    points = singular(goal)
    ones = images_at(points) if len(points) else []
    budget.trace.append(f"zeros={len(points)} images={len(ones)}")
    for u, v in itertools.combinations(ones, 2):
        budget.tick()
        view = in_ideal(goal, u, v)
        if view:
            return by_multiplier(view, 2, budget)
    return False


def singular(goal: Poly) -> np.ndarray:
    """Zeros of the goal where its slopes vanish too, the best determined first. They may be
    complex, and come in homogeneous coordinates. Newton's method solves for the slopes from many
    starts, in coordinates in which the sampled points spread evenly."""
    n, points, rng = arity(goal), sampled(goal, STARTS), np.random.default_rng(0)
    spread = dyadic(np.linalg.cholesky(points.T @ points / len(points)), SPREAD_BITS)
    jet = jets(moved(goal, spread.tolist(), degree(goal)))
    start = rng.normal(size=(STARTS, n + 1)) + 0j
    start += 1j * rng.normal(size=start.shape) * rng.choice([0, 0.3, 1], size=STARTS)[:, None]
    x = start[:, 1:] / start[:, :1]
    with np.errstate(all="ignore"):
        for _ in range(ROUNDS):
            _, slopes, curved = jet(x)
            step = np.linalg.solve(curved + 1e-30 * np.eye(n), slopes[:, :, None])[:, :, 0]
            size = np.abs(step).max(1) / (1 + np.abs(x).max(1))
            step *= np.minimum(1, 0.5 / size)[:, None]
            x = np.where(np.isfinite(step), x - step, x)
        height, _, curved = jet(x)
    at = (np.abs(height) < 1e-13) & (np.abs(x).max(1) < 1e3)
    sharp = np.linalg.svd(curved[at], compute_uv=False)[:, -1]
    zeros = np.zeros((0, n), complex)
    for z in x[at][np.argsort(-sharp)]:
        if (np.abs(zeros - z).max(1) > 1e-4 * (1 + np.abs(z).max())).all():
            zeros = np.vstack([zeros, z])
    back = np.column_stack([np.ones(len(zeros)), zeros]) @ spread.astype(float).T
    return back / back[:, :1]


def jets(poly: Poly) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The values of a polynomial at complex points, its slopes and their slopes there, all as
    shares of the sum of its terms' sizes."""
    def slope(f: Poly, i: int) -> Poly:
        return {tuple(e - (i == j) for j, e in enumerate(m)): c * m[i]
                for m, c in f.items() if m[i]}

    n, d = arity(poly), degree(poly)
    first = [slope(poly, i) for i in range(n)]
    parts = [poly, *first, *(slope(f, i) for f in first for i in range(n))]
    powers, top = monomials(n, d), max(map(abs, poly.values()))
    table = np.array([[float(part.get(m, 0) / top) for part in parts] for m in powers])

    def jet(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shown = np.ones((len(x), len(powers)), complex)
        for column, exponents in zip(x.T, np.array(powers).T, strict=True):
            shown *= (column[:, None] ** np.arange(d + 1))[:, exponents]
        shown = shown @ table / (np.abs(shown) @ np.abs(table[:, :1]))
        return shown[:, 0], shown[:, 1:n + 1], shown[:, n + 1:].reshape(-1, n, n)

    return jet


def rational(goal: Poly, points: np.ndarray) -> list[Point]:
    """Those of the points that round to rational zeros of the goal, as far as independent."""
    zeros: list[Point] = []
    for point in points:
        zero = tuple(Fraction(x).limit_denominator(60) for x in point.real.tolist())
        table = np.array([*zeros, zero], dtype=float)
        if (np.abs(point - table[-1]).max() < 1e-5 and not evaluate(goal, zero[1:])
                and np.linalg.matrix_rank(table) == len(table)):
            zeros.append(zero)
    return zeros


def images_at(points: np.ndarray) -> list[Poly]:
    """A - 1 for up to FEW images A over the family, in two variables: those that are 1 at the first
    of these points and at the most others, as far as an error of BLUR in the points allows."""
    rows = [row for row in itertools.product(FAMILY, repeat=3) if next(filter(None, row), 0) > 0]
    table = np.array(rows, dtype=float).T
    shown, blur = points @ table, BLUR * np.abs(points) @ np.abs(table)
    ranked: list[tuple[float, str, int, int]] = []
    for name in sos.TRAIN_FORMS:
        parts = [(i, j, float(c)) for (i, j), c in FORMS[name].items()]

        def fits(a, b, blur_a, blur_b, parts=parts) -> np.ndarray:
            off = sum(c * a**i * b**j for i, j, c in parts) - 1
            a, b = np.abs(a), np.abs(b)
            return np.abs(off) <= sum(
                abs(c) * ((a + blur_a) ** i * (b + blur_b) ** j - a**i * b**j)
                for i, j, c in parts)

        for some in np.array_split(np.arange(len(rows)), 20):
            one, two = np.nonzero(fits(shown[0, some, None], shown[0], blur[0, some, None],
                                       blur[0]))
            one = some[one]
            share = np.mean(fits(shown[:, one], shown[:, two], blur[:, one], blur[:, two]), axis=0)
            ranked += [(share[k], name, one[k], two[k]) for k in np.argsort(-share)[:4 * FEW]
                       if independent((rows[one[k]], rows[two[k]]))]
    out: list[Poly] = []
    for _, name, i, j in sorted(ranked, reverse=True):
        found = less_one(image(name, affine([rows[i], rows[j]]))[0])
        out += [found] * (len(out) < FEW and found not in out)
    return out


def squares_over_core(goal: Goal) -> float:
    """The squares' size beside the core, as a median over the sample."""
    points, d = sampled(goal.poly, 4000), degree(goal.poly)
    whole, core = (values(points, list(poly), d) @ np.array([float(c) for c in poly.values()])
                   for poly in (goal.poly, goal.core.poly))
    return float(np.median((whole - core) / np.maximum(core, 1e-300)))


def look(name: str, index: int) -> dict:
    """One goal's numbers, the control and the attacks. Degree 4 is for what degree 2 left."""
    started = time.perf_counter()
    made = goal(name, index)
    poly = made.poly
    row = {"digest": digest(poly), "terms": len(poly), "degree": degree(poly), "draws": made.draws,
           "made_seconds": round(time.perf_counter() - started, 2), "margin": made.margin,
           "separated": made.separated, "squares_over_core": squares_over_core(made),
           "told": timed(functools.partial(told, made), TOLD_CAP)}
    for extra in (2, 4):
        way = f"degree {extra}"
        row[way] = timed(functools.partial(by_multiplier, plain(poly), extra), CAP)
        if row[way]["outcome"] == "proved":
            return row
    if made.core.face is not plain:
        row["zeros"] = timed(functools.partial(by_zeros, poly), CAP)
        if arity(poly) == 2:
            row["ideal"] = timed(functools.partial(by_ideal, poly), CAP)
    return row


def baselines(name: str, index: int) -> dict:
    return registered(goal(name, index).poly)


PARTS = {"own": look, "baselines": baselines}


def shapes() -> list[tuple[int, int]]:
    """The variables and degrees of dense goals that fit the kernel, but for those whose shape
    alone makes every nonnegative one a sum of squares."""
    return [(n, d) for n in range(2, 17) for d in range(4, 65, 2)
            if math.comb(n + d, n) <= MAX_TERMS]


def checkable(n: int, d: int, extra: int) -> bool:
    """Whether the kernel's budget covers a dense proof with a multiplier s of this degree. The
    squares for s * goal and those for s come from triangular factors, and a square of k terms
    costs k (k + 1) / 2 products. Multiplying s by the goal comes on top."""
    sizes = [math.comb(n + half, n) for half in ((d + extra) // 2, extra // 2)]
    return (sum(math.comb(size + 2, 3) for size in sizes)
            + math.comb(n + extra, n) * math.comb(n + d, n)) <= MAX_PRODUCTS


def multipliers(n: int, d: int) -> list[int]:
    """Degrees 0, 2 and 4, and the largest with a proof that the kernel can check."""
    return sorted({0, 2, 4, max(e for e in range(0, 64 - d, 2) if checkable(n, d, e))})


def cell(n: int, d: int, extra: int) -> dict:
    """The cost of one SDP, and of an exact proof from it, for a goal made of random squares."""
    rng, half = random.Random(f"two_steps:cell:{n}:{d}"), monomials(n, d // 2)
    squares = [{m: Fraction(rng.randint(-99, 99)) for m in half} for _ in half]
    view = plain(add(*(mul(square, square) for square in squares)))
    started = time.perf_counter()
    found = search(view, extra)
    row = {"variables": n, "degree": d, "terms": len(view.goal), "multiplier": extra,
           "squares": len(found.fit.half), "margin": found.margin, "bound": found.bound,
           "sdp_seconds": round(time.perf_counter() - started, 2), "sdp_megabytes": peak()}
    if checkable(n, d, extra):
        row["proof"] = timed(functools.partial(by_multiplier, view, extra), math.inf)
        row["proof_megabytes"] = peak()
    return row


def peak() -> int:
    """The most memory that this process has held, in megabytes."""
    unit = 2**20 if sys.platform == "darwin" else 2**10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // unit


def alone(n: int, d: int, extra: int) -> dict:
    """`cell` in a process of its own, whose memory is then the cell's."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(cell, (n, d, extra))


def summary(rows: list[dict]) -> dict:
    margins = [row["margin"] for row in rows]
    out = {"goals": len(rows), "separated": sum(row["separated"] for row in rows),
           "terms": max(row["terms"] for row in rows), "draws": max(row["draws"] for row in rows),
           "margin": [min(margins), max(margins)],
           "squares_over_core": statistics.median(row["squares_over_core"] for row in rows),
           "proved_by_an_attack": sum(any(row[way]["outcome"] == "proved" for way in ATTACKS
                                          if way in row) for row in rows)}
    for way in ("told", *ATTACKS):
        tried = [row[way] for row in rows if way in row]
        times = [t["seconds"] for t in tried if t["outcome"] == "proved"]
        if tried:
            out[way] = {"tried": len(tried), "proved": len(times),
                        "max_seconds": max(times, default=None)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=Path, required=True, help="where finished units are kept")
    parser.add_argument("--settings", nargs="*", default=list(SETTINGS), choices=SETTINGS)
    parser.add_argument("--goals", type=int, default=GOALS, help="goals per setting")
    parser.add_argument("--baselines", type=Path, help="the baselines' rows of another machine")
    parser.add_argument("--out", type=Path, help="the record of all these units and the table")
    args = parser.parse_args()
    args.units.mkdir(parents=True, exist_ok=True)
    if args.baselines:
        take_baselines(args.baselines, "try 2", args.units)
    rows = {name: [joined(kept(unit(args.units, name, index, part),
                               functools.partial(make, name, index))
                          for part, make in PARTS.items()) for index in range(args.goals)]
            for name in args.settings}
    if args.out:
        table = [kept(args.units / f"cell-{n}-{d}-{extra}.json",
                      functools.partial(alone, n, d, extra))
                 for n, d in shapes() for extra in multipliers(n, d)]
        record = {"machine": platform.machine(), "told_cap_seconds": TOLD_CAP, "cap_seconds": CAP,
                  "baseline_cap_seconds": probe.CAP, "earlier_cap_seconds": probe.EARLIER_CAP,
                  "table": table,
                  "settings": {name: {"summary": summary(rows[name]), "goals": rows[name]}
                               for name in args.settings}}
        args.out.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
