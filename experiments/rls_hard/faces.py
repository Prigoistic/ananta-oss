"""A multiplier SDP for goals with zeros that allows only the squares their zeros allow.

In s * goal = sum of squares every square is zero where the goal is, and flat where it is flat.
Among all squares the SDP of `multiplier_sdp` then finds a margin of zero, and its answer cannot be
rounded. `prove` first takes away what the zeros forbid:

    zeros      Newton's method from many starts and then in high precision. The rational zeros
               become fractions.
    frame      coordinates in which the goal is short: independent zeros, or the hyperplanes with
               the most zeros, become the axes. So no linear change of variables hides a goal.
    face       the exact linear conditions that each zero puts on a square.
    parities   a goal that is even in some coordinates needs no products of squares' terms of
               different parity.
    rounding   the equations s * goal = w^T G w in exact echelon form, which a rounded G solves.

All of this is a guess until the kernel accepts the proof. Nothing here knows where a goal is from.
"""

import itertools
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import mpmath as mp
import numpy as np
from scipy.linalg import lapack, null_space, qr
from scipy.optimize import linprog
from sympy import factorint

from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    cancel_node,
    compose,
    const,
    degree,
    monomials,
    mul,
    mul_node,
    scale,
    scale_node,
    sq,
    var,
)
from experiments.rls_hard.dense_squares import dyadic, values
from experiments.rls_hard.multiplier_sdp import (
    NODE_BITS,
    Fit,
    Found,
    Power,
    arity,
    centred,
    factored,
    positive,
    sampled,
    solution,
)
from experiments.rls_hard.two_steps import jets

STARTS, ROUNDS, BATCHES, MOST = 1500, 120, 6, 150
SPREAD_BITS = 12
ROUND, FLAT = 70, 300
SHARP = 1e-5
LOST = 10
NEAR = {False: 1e-5, True: 0.03}
READINGS = ((10**12, 30), (10**5, 11))
DRAWS, CHOICES, FRAMES = 6000, 60, 60
ORDERS = (4, 8, 12, 16)
SPARES = (4, 8, 14, 22, 34, 50)
Row = dict[int, Fraction]
Matrix = list[list[Fraction]]


def homogeneous(poly: Poly) -> Poly:
    """Coordinate 0 stands for 1."""
    d = degree(poly)
    return {(d - sum(m), *m): c for m, c in poly.items()}


def turned(form: Poly, turn: Matrix) -> Poly:
    n = len(turn)
    return compose(form, [add(*(scale(var(j, n), c) for j, c in enumerate(row))) for row in turn],
                   n)


def times(matrix: Matrix, vector: Sequence) -> list:
    return [sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix]


def units(n: int) -> Matrix:
    return [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]


def inverse(matrix: Matrix) -> Matrix:
    return [list(row) for row in zip(*(solution(matrix, unit) for unit in units(len(matrix))),
                                     strict=True)]


def echelon(rows: Iterable[Row]) -> dict[int, Row]:
    """The reduced echelon form of sparse rows, by pivot."""
    pivots: dict[int, Row] = {}
    for given in rows:
        row = dict(given)
        for p in [p for p in row if p in pivots]:
            subtract(row, row[p], pivots[p])
        if row:
            p = min(row)
            row = {i: c / row[p] for i, c in row.items()}
            for other in pivots.values():
                if p in other:
                    subtract(other, other[p], row)
            pivots[p] = row
    return pivots


def subtract(row: Row, factor: Fraction, other: Row):
    for i, c in other.items():
        value = row.get(i, 0) - factor * c
        if value:
            row[i] = value
        else:
            row.pop(i, None)


def sparse(row: Sequence) -> Row:
    return {i: c for i, c in enumerate(row) if c}


def kernel(rows: Iterable[Row], width: int) -> list[Row]:
    pivots = echelon(rows)
    return [{free: Fraction(1), **{p: -row[free] for p, row in pivots.items() if free in row}}
            for free in range(width) if free not in pivots]


def independent(vectors: Iterable[Sequence], count: int | None = None) -> list[list]:
    """The first of the vectors that are independent of those before."""
    chosen: list[list] = []
    for vector in vectors:
        if len(echelon(map(sparse, [*chosen, vector]))) > len(chosen):
            chosen.append(list(vector))
        if len(chosen) == count:
            break
    return chosen


class Curvature:
    """The second slopes of a form at high-precision points, and Newton's steps from them."""

    def __init__(self, form: Poly):
        self.size, self.degree = arity(form), degree(form)
        self.parts = {(i, j): slope(slope(form, i), j)
                      for i in range(self.size) for j in range(i, self.size)}

    def at(self, z: mp.matrix) -> mp.matrix:
        powers = [[mp.mpf(1)] for _ in z]
        for known, x in zip(powers, z, strict=True):
            for _ in range(self.degree):
                known.append(known[-1] * x)
        shown: dict[Power, mp.mpf] = {}
        out = mp.matrix(self.size, self.size)
        for (i, j), part in self.parts.items():
            for m in part:
                if m not in shown:
                    shown[m] = mp.fprod(known[e] for known, e in zip(powers, m, strict=True) if e)
            out[i, j] = out[j, i] = mp.fsum(shown[m] * c.numerator / c.denominator
                                            for m, c in part.items())
        return out

    def step(self, z: mp.matrix) -> mp.matrix:
        """The next point on the sphere. By Euler's formula the slopes are H z / (degree - 1)."""
        curved = self.at(z)
        rate = max(map(abs, curved))
        curved = curved / rate
        move = mp.lu_solve(curved + z * z.T + mp.sqrt(mp.eps) * mp.eye(self.size),
                           curved * z) / (self.degree - 1)
        return unit(z - move + z * (z.T * move)[0])

    def curve(self, start: np.ndarray) -> mp.matrix | None:
        """The nearest zero across the directions in which the form is flat, if there is one. Then a
        curve or a surface of zeros passes here, and Newton's steps would drift along it."""
        z = unit(mp.matrix(start.tolist()))
        weights, axes = np.linalg.eigh(np.array(self.at(z).tolist(), float))
        steep = mp.matrix(axes[:, weights > SHARP * weights[-1]].tolist())
        for _ in range(7):
            curved = self.at(z)
            rate = max(map(abs, curved))
            z = z - steep * mp.lu_solve(steep.T * curved * steep / rate, steep.T * curved * z / rate
                                        ) / (self.degree - 1)
        return unit(z) if self.slope(z) < mp.mpf(10) ** -150 else None

    def slope(self, z: mp.matrix) -> mp.mpf:
        return mp.norm(self.at(z) * z)

    def height(self, z: mp.matrix) -> mp.mpf:
        curved = self.at(z)
        return abs((z.T * curved * z)[0]) / max(map(abs, curved))


def slope(form: Poly, i: int) -> Poly:
    return {(*m[:i], m[i] - 1, *m[i + 1:]): c * m[i] for m, c in form.items() if m[i]}


def unit(z: mp.matrix) -> mp.matrix:
    return z / mp.norm(z)


def refined(curvature: Curvature, start: np.ndarray, flat: bool) -> tuple[mp.matrix, mp.mpf]:
    """An isolated zero in high precision, and the length of the last step to it. Where the form is
    flat the steps shrink by a fixed ratio, which tells the limit. Every other step there only
    returns to a curved valley, so four are taken at a time, and the better of the last two
    counts."""
    def ahead(z: mp.matrix) -> mp.matrix:
        for _ in range(3):
            z = curvature.step(z)
        return min(z, curvature.step(z), key=curvature.slope)

    z = ahead(unit(mp.matrix(start.tolist())))
    for _ in range(100 if flat else 1):
        one = ahead(z)
        two = ahead(one)
        first, second = one - z, two - one
        if mp.norm(second) < mp.mpf(10) ** -60:
            break
        z, left = two, 1 - (first.T * second)[0] / mp.norm(first) ** 2
        if 0.03 < left < 1:
            limit = ahead(unit(one + second / left))
            if (mp.norm(limit - two) < 2 * mp.norm(second) / left
                    and curvature.slope(limit) < curvature.slope(two)):
                z = limit
    return two, mp.norm(second)


def fraction(x: mp.mpf, most: int, digits: int) -> Fraction | None:
    """The simplest fraction this close to x, unless its denominator is longer than `most`."""
    whole = mp.floor(x)
    above, below, rest = (int(whole), 1), (1, 0), x - whole
    while abs(x - mp.mpf(above[0]) / above[1]) > mp.mpf(10) ** -digits * (1 + abs(x)):
        if not rest or above[1] > most:
            return None
        whole = mp.floor(1 / rest)
        rest = 1 / rest - whole
        above, below = tuple(int(whole) * a + b for a, b in zip(above, below, strict=True)), above
    return Fraction(*above)


@dataclass
class Zeros:
    """Real zeros in homogeneous coordinates. `places` has isolated rational ones as fractions, and
    others, which are irrational or on a curve of zeros, in high precision. `shown` has all of them
    as unit vectors that `spread` takes to these coordinates."""

    places: list[tuple]
    shown: np.ndarray
    spread: Matrix

    @property
    def rational(self) -> list[tuple[Fraction, ...]]:
        return [z for z in self.places if isinstance(z[0], Fraction)]

    @property
    def others(self) -> list[tuple[mp.mpf, ...]]:
        return [z for z in self.places if not isinstance(z[0], Fraction)]


def metric(goal: Poly) -> np.ndarray:
    """A matrix that takes the unit sphere to where the goal is of size 1, roughly."""
    points = sampled(goal, 2 * STARTS)
    return np.linalg.cholesky(points.T @ points / len(points))


def scattered(goal: Poly, count: int) -> np.ndarray:
    """Different points, evenly on that sphere. `sampled` draws a few points over and over if the
    goal's zeros fill a plane, and equations are then missing from the SDP without notice."""
    points = np.random.default_rng(0).normal(size=(count, arity(goal) + 1))
    return normal(points) @ metric(goal).T


def zeros(goal: Poly) -> Zeros:
    """The zeros that Newton's method finds from random starts, in coordinates turned at random:
    published forms have flat zeros on the axes, and rounding errors there hide some of them."""
    n = arity(goal) + 1
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(n, n)))[0]
    spread = dyadic(metric(goal) @ turn, SPREAD_BITS).tolist()
    form = homogeneous(goal)
    even = turned(form, spread)
    curvature, lost = Curvature(even), 0
    ends, sharp = descents(even, 1e-14)
    with mp.workdps(FLAT):
        curves = any(curvature.curve(end) for end in ends[sharp < SHARP][:LOST])
    if not curves:
        ends, sharp = descents(even, 0)
    kept: list[tuple[np.ndarray, float]] = []
    places, shown = [], []
    for end, flat in zip(ends, (sharp < SHARP).tolist(), strict=True):
        if any(apart(end, z) < (near if flat else SHARP) for z, near in kept):
            continue
        with mp.workdps(FLAT if flat else ROUND):
            z = curve = curvature.curve(end) if curves and flat else None
            error = mp.mpf(0)
            if not curve:
                if lost == LOST:
                    continue
                z, error = refined(curvature, end, flat)
            back = point(mp.fsum(mp.mpf(c.numerator) / c.denominator * x
                                 for c, x in zip(row, z, strict=True)) for row in spread)
            exact = next((q for reading in READINGS
                          if None not in (q := tuple(fraction(x, *reading) for x in back))
                          and not at(form, q)), None) if not curve else None
            sure = max(error, curvature.height(z)) < mp.mpf(10) ** -40
        if not exact and not sure:
            lost += 1
            continue
        if exact:
            z = np.linalg.solve(np.array(spread, float), np.array(exact, float))
        z = np.array(z, float).ravel()
        z /= np.linalg.norm(z)
        kept.append((z, NEAR[bool(exact) and flat]))
        if exact not in places:
            places.append(exact or back)
            shown.append(z)
    return Zeros(places, np.array(shown).reshape(-1, n), spread)


def apart(one: np.ndarray, two: np.ndarray) -> float:
    return min(np.abs(one - two).max(), np.abs(one + two).max())


def at(form: Poly, z: Sequence[Fraction]) -> Fraction:
    return sum((c * math.prod(x**e for x, e in zip(z, m, strict=True))
                for m, c in form.items()), Fraction(0))


def descents(form: Poly, still: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors where the form and its slopes vanish, and the least curvature there across the
    vector, as a share of the usual. The best determined come first. A point stops when its slopes
    are at most `still`. On a curve of zeros it would drift on to where the curve is singular, but
    to a single flat zero every step helps."""
    n, jet, rng = arity(form), jets(form), np.random.default_rng(0)
    usual = np.median(np.abs(jet(rng.normal(size=(500, n)))[2].real).max((1, 2)))
    found: list[tuple[np.ndarray, float]] = []
    for batch in range(BATCHES):
        x = normal(rng.normal(size=(4 * STARTS, n)))
        x = x[np.argsort(jet(x)[0].real)[:STARTS]]
        for _ in range(ROUNDS):
            _, slopes, curved = (part.real for part in jet(x))
            size = np.abs(curved).max((1, 2))[:, None] + 1e-300
            curved = curved / size[:, :, None] + x[:, :, None] * x[:, None, :] + 1e-15 * np.eye(n)
            step = np.linalg.solve(curved, (slopes / size)[:, :, None])[:, :, 0]
            step *= np.minimum(1, 0.4 / (np.linalg.norm(step, axis=1) + 1e-300))[:, None]
            moving = (np.abs(slopes).max(1)[:, None] > still * size) & np.isfinite(step)
            x = normal(x - np.where(moving, step, 0))
        height, slopes, _ = (part.real for part in jet(x))
        x = x[(np.abs(height) < 1e-13) & (np.abs(slopes).max(1) < 1e-9)]
        sharp = np.linalg.eigvalsh(jet(x)[2].real)[:, 1] / usual if len(x) else np.zeros(0)
        before = sum(level >= SHARP for _, level in found)
        for k in np.argsort(-sharp):
            if len(found) < MOST and all(apart(x[k], z) > SHARP for z, _ in found):
                found.append((x[k], sharp[k]))
        if batch and before == sum(level >= SHARP for _, level in found):
            break
    found.sort(key=lambda pair: -pair[1])
    return np.array([z for z, _ in found]).reshape(-1, n), np.array([s for _, s in found])


def normal(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1)[:, None]


def frame(form: Poly, found: Zeros) -> tuple[Matrix, Poly]:
    """The change of coordinates, of those that the zeros suggest, that leaves the fewest terms and
    then the shortest coefficients, and the form after it."""
    n = arity(form)

    def seen(turn: Matrix) -> tuple[int, int, Matrix, Poly]:
        shown = primitive(turned(form, turn))
        return len(shown), longest(shown.values()), turn, shown

    turns = (by_zeros(found.rational, n)[:max(1, FRAMES >> 2 * (n - 3))] if found.rational
             else [units(n)])
    best = sorted(map(seen, turns + by_hyperplanes(found, n)), key=lambda f: f[:2])[:3]
    best += [seen([[c * s for c, s in zip(row, scales(shown), strict=True)] for row in turn])
             for _, _, turn, shown in best]
    return min(best, key=lambda f: f[:2])[2:]


def point(z: Iterable) -> tuple:
    """The projective point, with 1 as its largest coordinate."""
    z = tuple(z)
    top = max(z, key=abs)
    return tuple(c / top for c in z)


def primitive(form: Poly) -> Poly:
    common = math.lcm(*(c.denominator for c in form.values()))
    return scale(form, Fraction(common, math.gcd(*(int(c * common) for c in form.values()))))


def longest(numbers: Iterable[Fraction]) -> int:
    return max(max(abs(c.numerator), c.denominator).bit_length() for c in numbers)


def by_zeros(rational: list[tuple[Fraction, ...]], n: int) -> list[Matrix]:
    """Independent zeros as unit vectors, and one more zero that fixes their lengths. The shortest
    coordinates for all zeros come first."""
    pool, rng = [*rational, *independent([*rational, *units(n)])[len(rational):]], random.Random(0)
    if len(pool) < n or len(independent(pool)) < n:
        pool += units(n)
    choices = (list(itertools.combinations(pool, n)) if math.comb(len(pool), n) <= CHOICES
               else [rng.sample(pool, n) for _ in range(CHOICES)])
    ranked = []
    for choice in choices:
        if len(independent(choice)) < n:
            continue
        turn = [list(row) for row in zip(*choice, strict=True)]
        shown = [times(inverse(turn), zero) for zero in rational]
        full = [c or Fraction(1) for c in max(shown, key=lambda z: sum(map(bool, z)))]
        size = sum(longest(filter(None, point(c / f for c, f in zip(z, full, strict=True))))
                   + sum(map(bool, z)) for z in shown)
        ranked.append((size, [[c * f for c, f in zip(row, full, strict=True)] for row in turn]))
    return [turn for _, turn in sorted(ranked, key=lambda pair: pair[0])]


def by_hyperplanes(found: Zeros, n: int) -> list[Matrix]:
    """Coordinates that vanish on the hyperplanes with the most zeros, if n of these have more than
    any n - 1 points must have."""
    if len(found.shown) <= n:
        return []
    rng = np.random.default_rng(0)
    rows = np.argsort(rng.random((DRAWS, len(found.shown))), axis=1)[:, :n - 1]
    _, sizes, axes = np.linalg.svd(found.shown[rows], full_matrices=True)
    normals = axes[sizes[:, -1] > 1e-4][:, -1]
    on = np.abs(normals @ found.shown.T) < 1e-8
    seen: list[np.ndarray] = []
    chosen: list[list[Fraction]] = []
    for k in np.argsort(-on.sum(1), kind="stable"):
        if on[k].sum() < n or len(chosen) == n:
            break
        if any(apart(normals[k], other) < 1e-6 for other in seen):
            continue
        seen.append(normals[k])
        members = np.flatnonzero(on[k])
        best = qr(found.shown[members].T, mode="r", pivoting=True)[1][:n - 1]
        row = hyperplane([found.places[members[i]] for i in best],
                         int(np.argmax(np.abs(np.linalg.solve(np.array(found.spread, float).T,
                                                              normals[k])))))
        if None not in row:
            chosen = independent([*chosen, row])
    return [inverse(chosen)] if len(chosen) == n else []


def hyperplane(points: list[tuple], top: int) -> list[Fraction | None]:
    """The equation of the hyperplane through these points, with 1 for coordinate `top`."""
    with mp.workdps(ROUND):
        rows = mp.matrix([[mp.mpf(1) * x for x in z] for z in points])
        others = [j for j in range(rows.cols) if j != top]
        known = mp.lu_solve(mp.matrix([[rows[i, j] for j in others] for i in range(rows.rows)]),
                            -rows[:, top])
        row = [fraction(x, 10**12, 30) for x in known]
    return [*row[:top], Fraction(1), *row[top:]]


def scales(form: Poly) -> list[Fraction]:
    """Factors for the coordinates that shorten the coefficients: for each prime, the exponents that
    leave the least of it in all of them together. The first is 1, as a common factor is free."""
    n, size = arity(form), len(form)
    powers = np.hstack([np.array(list(form), float), np.ones((size, 1))])
    limits = np.block([[powers, -np.eye(size)], [-powers, -np.eye(size)]])
    out = [Fraction(1)] * n
    for p in sorted({p for c in form.values() for part in (abs(c.numerator), c.denominator)
                     for p in factorint(part, limit=10**5) if 1 < p < 10**9}):
        seen = np.array([valuation(c, p) for c in form.values()], float)
        best = linprog(np.r_[np.zeros(n + 1), np.ones(size)], limits, np.r_[-seen, seen],
                       bounds=[(0, 0)] + [(None, None)] * n + [(0, None)] * size)
        out = [c * Fraction(p) ** int(e) for c, e in zip(out, np.round(best.x[:n]), strict=True)]
    return out


def valuation(c: Fraction, p: int) -> int:
    count = 0
    for part, sign in ((c.numerator, 1), (c.denominator, -1)):
        while part % p == 0:
            part, count = part // p, count + sign
    return count


class Parities:
    """The parities of exponents, up to those that occur in an invariant form."""

    def __init__(self, form: Poly):
        self.basis: list[int] = []
        for m in form:
            if rest := self.of(m):
                self.basis = [b for b in sorted({min(b, b ^ rest) for b in self.basis} | {rest},
                                                reverse=True)]
        self.signs = [e for e in itertools.product((1, -1), repeat=arity(form)) if e[0] == 1
                      and all(math.prod(s for i, s in enumerate(e) if b >> i & 1) == 1
                              for b in self.basis)]

    def of(self, power: Power) -> int:
        bits = sum((e & 1) << i for i, e in enumerate(power))
        for b in self.basis:
            bits = min(bits, bits ^ b)
        return bits


def conditions(form: Poly, zero: Sequence[Fraction], half: list[Power]) -> list[Row]:
    """The equations for the coefficients of squares q^2 <= s * form near a rational zero. Along the
    form's valley, a power series in its flat directions, q has no term outside half the Newton
    polyhedron of the form. At a round zero this says that q is zero there."""
    for order in ORDERS:
        path = valley(form, zero, order)
        low = along(form, path, order)
        flat = arity(next(filter(None, path)))
        if low or not flat:
            break
    outside = [a for a in monomials(flat, order // 2) if not under(a, low)] if flat else [()]
    rows: dict[Power, Row] = {a: {} for a in outside}
    for k, m in enumerate(half):
        shown = along({m: Fraction(1)}, path, max(map(sum, outside), default=0))
        for a in outside:
            if a in shown:
                rows[a][k] = shown[a]
    return [row for row in rows.values() if row]


def valley(form: Poly, zero: Sequence[Fraction], order: int) -> list[Poly]:
    n = len(zero)
    slopes = [slope(form, i) for i in range(n)]
    curved = [[at(slope(s, j), zero) for j in range(n)] for s in slopes]
    level = [[row.get(i, Fraction(0)) for i in range(n)]
             for row in kernel(map(sparse, curved), n)]
    flat = independent([zero, *level])[1:]
    steep = independent([zero, *flat, *units(n)])[1 + len(flat):]
    path = [add(const(z, len(flat)), *(scale(var(k, len(flat)), v[i]) for k, v in enumerate(flat)))
            for i, z in enumerate(zero)]
    matrix = [[sum(map(math.prod, zip(u, times(curved, v), strict=True))) for v in steep]
              for u in steep]
    for total in range(2, order + 1) if flat and steep else ():
        pulls = [along(s, path, total) for s in slopes]
        for m in set().union(*pulls):
            pull = [-sum(c * p.get(m, 0) for c, p in zip(u, pulls, strict=True)) for u in steep]
            move = solution(matrix, pull)
            path = [add(p, {m: c} if (c := sum(a * u[i] for a, u in zip(move, steep, strict=True)))
                        else {}) for i, p in enumerate(path)]
    return path


def along(form: Poly, path: list[Poly], order: int) -> Poly:
    """The form at a path of power series, up to this order."""
    width = arity(next(filter(None, path)))
    powers = [[const(1, width)] for _ in path]

    def cut(one: Poly, two: Poly) -> Poly:
        return {m: c for m, c in mul(one, two).items() if sum(m) <= order}

    terms = []
    for m, c in form.items():
        term = const(c, width)
        for known, series, e in zip(powers, path, m, strict=True):
            while len(known) <= e:
                known.append(cut(known[-1], series))
            if e:
                term = cut(term, known[e])
        terms.append(term)
    return add(*terms)


def under(power: Power, low: Poly) -> bool:
    """Whether twice this power lies in the Newton polyhedron."""
    if not low:
        return False
    corners = np.array(list(low), float)
    return linprog(np.zeros(len(corners)), corners.T, 2 * np.array(power) + 1e-9,
                   np.ones((1, len(corners))), [1]).status == 0


def span(points: list[list[mp.mpf]], half: list[Power]) -> list[Row] | None:
    """The equations q(z) = 0 at irrational zeros or at points on curves of zeros, in echelon form.
    It is rational if none of their conjugates is missing. Otherwise the answer is None."""
    shown = np.stack([np.prod(np.array(points, float) ** np.array(m), axis=1) for m in half])
    _, upper, order = qr(shown, mode="economic", pivoting=True)
    sizes = np.abs(np.diag(upper))
    rows, used = [[mp.fprod(x**e for x, e in zip(points[i], m, strict=True) if e) for m in half]
                  for i in order[:(sizes > 1e-9 * sizes[0]).sum()]], set()
    for r, row in enumerate(rows):
        p = max(set(range(len(half))) - used, key=lambda c: abs(row[c]))
        used.add(p)
        rows[r] = [x / row[p] for x in row]
        for i, other in enumerate(rows):
            if i != r:
                rows[i] = [a - other[p] * b for a, b in zip(other, rows[r], strict=True)]
    exact = [[fraction(x, 10**9, 25) for x in row] for row in rows]
    return None if any(None in row for row in exact) else [sparse(row) for row in exact]


class Face(Fit):
    """The part of a `Fit` that these combinations of its monomials span. Its basis is a matrix over
    them, and `half` only counts them."""

    def __init__(self, points: np.ndarray, powers: list[Power], columns: np.ndarray):
        self.points, self.degree = points, 2 * max(map(sum, powers))
        shown = values(points, powers, self.degree // 2) @ columns
        size = np.sqrt(np.mean(shown**2, axis=0))
        upper = np.linalg.qr(shown / size, mode="r") / math.sqrt(len(points))
        self.half, self.basis = list(range(len(size))), np.linalg.inv(upper) / size[:, None]
        shown = shown @ self.basis
        products = (shown @ shown.T) ** 2
        _, order, rank, _ = lapack.dpstrf(products, lower=1, tol=1e-12 * products.max())
        chosen = points[order[:rank] - 1]
        exponents = np.frexp(np.abs(chosen).max(1))[1].tolist()
        self.units = [Fraction(2) ** (e - NODE_BITS) for e in exponents]
        self.nodes = [[round(math.ldexp(x, NODE_BITS - e)) for x in row]
                      for row, e in zip(chosen.tolist(), exponents, strict=True)]
        self.squares = self.combined(powers, columns @ self.basis, self.degree // 2)
        self.overlap = factored((self.squares @ self.squares.T) ** 2)


class System:
    """s * form = w^T G w over the combinations w of monomials that the zeros allow, with one block
    of G for each parity, in echelon form. `multipliers` spans the s for which G exists. The
    parities whose squares share the largest factor come first, and so hold most pivots: what
    rounding leaves over is then cheap for the kernel to square."""

    def __init__(self, form: Poly, extra: int, face: list[Row], half: list[Power]):
        parities, n = Parities(form), arity(form)
        self.half, self.face = half, face
        self.members = [{half[k]: c for k, c in row.items()} for row in face]
        self.parity = [parities.of(next(iter(w))) for w in self.members]
        shared = {p: sum(common([w for w, q in zip(self.members, self.parity, strict=True)
                                 if q == p])) for p in set(self.parity)}
        self.lines = [m for m in ((extra - sum(m), *m) for m in monomials(n - 1, extra))
                      if not parities.of(m)]
        self.pairs = sorted(((i, j) for i, p in enumerate(self.parity)
                             for j, q in enumerate(self.parity) if i <= j and p == q),
                            key=lambda pair: (-shared[self.parity[pair[0]]], pair))
        rows: dict[Power, Row] = {}
        for k, (i, j) in enumerate(self.pairs):
            for m, c in mul(self.members[i], self.members[j]).items():
                rows.setdefault(m, {})[k] = c * (1 + (i != j))
        for k, line in enumerate(self.lines, len(self.pairs)):
            for m, c in mul({line: Fraction(-1)}, form).items():
                rows.setdefault(m, {})[k] = c
        self.pivots, first = echelon(sorted(rows.values(), key=len)), len(self.pairs)
        self.multipliers = kernel([{k - first: c for k, c in row.items()}
                                   for p, row in self.pivots.items() if p >= first],
                                  len(self.lines))

    def solved(self, entries: dict[int, Fraction]) -> dict[int, Fraction]:
        """These entries of G and s, with the pivots replaced by what the equations ask for."""
        entries = dict(entries)
        for p in sorted(self.pivots, reverse=True):
            entries[p] = -sum(c * entries[k] for k, c in self.pivots[p].items() if k != p)
        return entries


def common(polys: list[Poly]) -> Power:
    """The largest monomial that divides all of these polynomials."""
    return tuple(map(min, zip(*(m for poly in polys for m in poly), strict=True)))


def search(form: Poly, system: System, extra: int) -> Found | None:
    """`multiplier_sdp.search` on the face, for the multipliers that the equations allow."""
    poly = {m[1:]: c for m, c in form.items()}
    n, d, size = arity(poly), degree(form), len(system.face)
    cells = min(math.comb(n + d + extra, n), size * (size + 1) // 2)
    fit = Face(scattered(poly, max(3 * cells, 1500)), [m[1:] for m in system.half],
               filled(system.face, len(system.half)))
    lines = [m[1:] for m in system.lines]
    allowed = filled(system.multipliers, len(lines))
    left, sizes, right = np.linalg.svd(values(fit.points, lines, extra) @ allowed,
                                       full_matrices=False)
    basis = allowed @ right.T / sizes * math.sqrt(len(left))
    mean = left.mean(0) * math.sqrt(len(left))
    first, others = mean / (mean @ mean), null_space(mean[None])
    raw = fit.combined(lines, basis, extra) * fit.at(poly, d)[:, None]
    fixed = raw @ first
    best = centred(fit, fixed, np.hstack([-np.mean(fit.squares**2, axis=1)[:, None], raw @ others]))
    if best is None:
        return None
    gram, lowest, z, weights = best
    s = basis @ (first + others @ z[1:])
    return Found(fit, float(z[0]), float(max(z[0], fixed @ weights)), gram, float(lowest),
                 dict(zip(system.lines, s, strict=True)), z[:0], weights)


def filled(columns: list[Row], size: int) -> np.ndarray:
    out = np.zeros((size, len(columns)))
    for k, column in enumerate(columns):
        for i, c in column.items():
            out[i, k] = c
    return out


def rounded(system: System, found: Found) -> tuple[Poly, list[tuple[Fraction, int, Poly]]] | None:
    """An exact s, and weighted squares, each with its parity, that add up to s * form. Half of the
    room under the SDP's matrix goes to a factor with short columns. The equations then fix the
    pivots, and squares of two terms take up what these leave over."""
    size, first = len(system.face), len(system.pairs)
    top = max(map(abs, found.multiplier.values()))
    parity = np.array(system.parity)
    gram = found.fit.basis @ found.gram @ found.fit.basis.T / top * (parity[:, None] == parity)
    room = 0.5 / size / np.diag(np.linalg.inv(gram))
    try:
        factor = np.linalg.cholesky(gram - np.diag(room / 2))
    except np.linalg.LinAlgError:
        return None
    if not (room > 0).all():
        return None
    for spare in SPARES:
        grains = [short(math.sqrt(r) / size**1.5, spare) for r in room]
        columns = [{i: grains[i] * c for i in range(j, size) if parity[i] == parity[j]
                    and (c := round(Fraction(factor[i, j]) / grains[i]))} for j in range(size)]
        given = add(*(mul_columns(column) for column in columns))
        entries = {k: given.get(pair, Fraction(0)) for k, pair in enumerate(system.pairs)}
        for k, (i, j) in enumerate(system.pairs):
            if i == j:
                grain = short(room[i], spare + 10)
                entries[k] = grain * round(Fraction(gram[i, i]) / grain)
        for k, c in enumerate(found.multiplier.values(), first):
            entries[k] = Fraction(round(math.ldexp(c / top, min(52, 30 + spare))),
                                  2 ** min(52, 30 + spare))
        entries = system.solved(entries)
        left = add({pair: entries[k] for k, pair in enumerate(system.pairs) if entries[k]},
                   scale(given, -1))
        small = taken_up(left, room)
        if small is not None:
            s = {line: entries[k] for k, line in enumerate(system.lines, first) if entries[k]}
            return s, [(weight, system.parity[min(column)],
                        add(*(scale(system.members[i], c) for i, c in column.items())))
                       for weight, column in [*((Fraction(1), c) for c in columns if c), *small]]
    return None


def short(x: float, bits: int) -> Fraction:
    return Fraction(2) ** (math.floor(math.log2(x)) - bits)


def mul_columns(column: Row) -> dict[tuple[int, int], Fraction]:
    """The entries on and above the diagonal of the column times itself."""
    return {(i, j): a * b for (i, a), (j, b) in
            itertools.combinations_with_replacement(column.items(), 2)}


def taken_up(left: dict[tuple[int, int], Fraction], room: np.ndarray
             ) -> list[tuple[Fraction, Row]] | None:
    """A small symmetric matrix as squares of one or two terms, or None if its diagonal is too
    small for that."""
    diagonal = {i: left.get((i, i), Fraction(0)) for i in range(len(room))}
    squares = []
    for (i, j), c in left.items():
        if i != j:
            tilt = Fraction(2) ** round(math.log2(room[i] / room[j]) / 4)
            squares.append((abs(c), {i: tilt, j: (1 if c > 0 else -1) / tilt}))
            diagonal[i] -= abs(c) * tilt**2
            diagonal[j] -= abs(c) / tilt**2
    if min(diagonal.values()) < 0:
        return None
    return squares + [(c, {i: Fraction(1)}) for i, c in diagonal.items() if c]


def node(squares: list[tuple[Fraction, int, Poly]], back: list[Poly], share: Fraction) -> dict:
    """The squares in the goal's coordinates. Those of one parity share a monomial, and it is
    multiplied in once, because the kernel's budget for products is tight."""
    n, groups = arity(next(filter(None, back))), {}
    for weight, parity, poly in squares:
        groups.setdefault(parity, []).append((weight * share, poly))
    parts = []
    for group in groups.values():
        factor = common([poly for _, poly in group])
        part = add_node(*(scale_node(weight, sq(compose(
            {tuple(a - b for a, b in zip(m, factor, strict=True)): c for m, c in poly.items()},
            back, n))) for weight, poly in group))
        lines = [sq(line) for line, e in zip(back, factor, strict=True) for _ in range(e)]
        parts.append(mul_node(part, *lines) if lines else part)
    return add_node(*parts)


def prove(goal: Poly, found: Zeros, extras: Sequence[int]) -> tuple[dict, dict | None]:
    """What was seen on the way, and a proof with the first of these multiplier degrees that gives
    one, or None."""
    n, form = arity(goal), homogeneous(goal)
    turn, shown = frame(form, found)
    into, parities = inverse(turn), Parities(shown)
    exact = {point(s * c for s, c in zip(signs, times(into, zero), strict=True))
             for zero in found.rational for signs in parities.signs}
    row: dict = {"zeros": len(found.rational), "other_zeros": len(found.others),
                 "frame_terms": len(shown)}
    for extra in extras:
        half = [(m0, *m) for m in monomials(n, (degree(goal) + extra) // 2)
                for m0 in [(degree(goal) + extra) // 2 - sum(m)]]
        rows = [line for zero in sorted(exact) for line in conditions(shown, zero, half)]
        if found.others:
            with mp.workdps(ROUND):
                more = span([[s * mp.fsum(mp.mpf(a.numerator) / a.denominator * x
                                          for a, x in zip(line, zero, strict=True))
                              for s, line in zip(signs, into, strict=True)]
                             for zero in found.others for signs in parities.signs], half)
            if more is None:
                continue
            rows += more
        face = kernel(rows, len(half))
        row |= {"degree": extra, "squares": len(half), "face": len(face)}
        system = System(shown, extra, face, half) if face else None
        answer = search(shown, system, extra) if system and system.multipliers else None
        if answer is None:
            continue
        row |= {"margin": answer.margin, "bound": answer.bound}
        exact_answer = rounded(system, answer) if answer.lowest > 0 else None
        if exact_answer is None:
            continue
        s, squares = exact_answer
        back = [add(const(line[0], n), *(scale(var(j, n), c) for j, c in enumerate(line[1:])))
                for line in into]
        power = next(iter(goal))
        strict = positive(compose(s, back, n))
        if strict:
            share = goal[power] / compose(shown, back, n)[power]
            return row, cancel_node(strict, node(squares, back, share), goal)
    return row, None
