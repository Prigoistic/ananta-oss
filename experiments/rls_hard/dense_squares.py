"""Goals that are a lemma image under dense squares, just short of being a sum of squares.

Try 1 of the choice plan (docs/design/2026-12-28-choice-plan.md, section 4). Every goal is exactly

    f(m) * q^2 + s_1^2 + ... + s_k^2

for a training lemma f >= 0, affine maps m, an affine factor q (or 1) and squares s_i so dense that
hardly a coefficient shows the image alone. Their size is bisected against an SDP: at the boundary
the goal becomes a sum of squares and needs no lemma, and a setting's `share` says how far short of
it a goal stops.
Evenly drawn squares reach that point while they are still tiny beside the image. So most settings
shape them: large wherever the functional that separates the image from the sums of squares is
small, which lets them outgrow the image.

The kind did not hold up. 1 + a^2 + b^2 makes both training lemmas f(a, b) sums of squares, so
every goal of this kind times some quadratic is one too. One small SDP finds it without any lemma:
see `multiplier` in dense_look.py.

`separation` proves a goal is no sum of squares, exactly. `told` is the control: it is handed the
lemma and the maps, and must find the factor and the squares.

    goal("base", 0)     the first tuning goal of a setting

Goals of the split "confirmation" are reserved for the plan's rules A1 to A3. Nothing in this
repository draws them, and nobody should look at them before a kind has survived its breaker.
Needs the baselines extra: pip install -e '.[baselines]'.
"""

import contextlib
import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

import clarabel
import numpy as np
import scipy.sparse

from ananta.baselines import Budget
from ananta.baselines.images import FORMS
from ananta.baselines.sdp import sphere
from ananta.domains import sos
from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    compose,
    degree,
    gram_node,
    ldl,
    lemma_node,
    monomials,
    mul,
    mul_node,
    power,
    problem,
    scale,
    scale_node,
    sq,
)
from experiments.rls_hard import choice_probe as probe

SPLITS = ("tuning", "confirmation")
SAMPLE = 20_000
WEIGHT_BITS = 40
BASIS_BITS = 40
FACTOR_BITS = 54
REFINEMENTS = 3
SQUARE_BITS = 14
STEPS = 64
DOUBLINGS = 12
SETTLED = (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved)
Pick = tuple[str, tuple[Poly, Poly]]


class SolverError(Exception):
    """The numeric SDP gave no answer."""


@dataclass(frozen=True)
class Setting:
    """How a goal is drawn. Maps and factor take their coefficients from `values`. With a `floor`,
    the squares are large where the separating functional falls below it. Without one, each of
    their coefficients is drawn alike and kept with chance `density`. `share` is the size of the
    squares, as a share of the size that makes a sum of squares."""

    arity: int = 3
    factor: bool = True
    values: tuple[Fraction, ...] = probe.FRACTIONS[6]
    squares: int = 35
    floor: float | None = 1e-3
    density: float = 1.0
    share: float = 0.9


SETTINGS = {
    "base": Setting(),
    "half way": Setting(share=0.5),
    "a tenth": Setting(share=0.1),
    "a hundredth": Setting(share=0.01),
    "outweighed": Setting(floor=1e-6),
    "even squares": Setting(floor=None),
    "sparse squares": Setting(floor=None, squares=12, density=0.3),
    "three squares": Setting(squares=3),
    "93 fractions": Setting(values=probe.FRACTIONS[12]),
    "whole numbers": Setting(values=probe.INTEGERS[1]),
    "no factor": Setting(factor=False),
    "no factor, whole numbers": Setting(factor=False, values=probe.INTEGERS[2]),
    "no factor, 4 variables": Setting(arity=4, factor=False),
}


@dataclass(frozen=True)
class Goal:
    poly: Poly
    lemma: str
    maps: tuple[Poly, Poly]
    factor: Poly | None
    squares: tuple[Poly, ...]
    margin: float
    draws: int = 1

    @property
    def arity(self) -> int:
        return len(next(iter(self.poly)))


@dataclass(frozen=True)
class Solved:
    """The SDP's optimum: the margin, the functional on the monomials that attains it, the Gram
    matrix of the squares in the cone's own basis, a multiplier matrix for each image and the
    amount of each free polynomial."""

    margin: float
    dual: np.ndarray
    gram: np.ndarray
    weights: list[np.ndarray]
    amounts: np.ndarray


def values(points: np.ndarray, powers: Sequence[tuple[int, ...]], total: int) -> np.ndarray:
    """Every monomial at every point, homogeneous of degree `total`: coordinate 0 stands for 1."""
    exponents = np.array([[total - sum(p), *p] for p in powers])
    out = np.ones((len(points), len(powers)))
    for column, exponent in zip(points.T, exponents.T, strict=True):
        out *= (column[:, None] ** np.arange(total + 1))[:, exponent]
    return out


def packed(matrices: np.ndarray) -> np.ndarray:
    """The upper triangles of n x n matrices (on the first two axes) by columns, scaled so that
    inner products are kept."""
    size = len(matrices)
    return np.stack([matrices[i, j] * (1 if i == j else math.sqrt(2))
                     for j in range(size) for i in range(j + 1)])


def unpacked(entries: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((size, size))
    cells = [(i, j) for j in range(size) for i in range(j + 1)]
    for (i, j), entry in zip(cells, entries, strict=True):
        out[i, j] = out[j, i] = entry if i == j else entry / math.sqrt(2)
    return out


def times(one: tuple[int, ...], *others: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(map(sum, zip(one, *others, strict=True)))


def form(basis: Sequence[tuple[int, ...]], matrix) -> Poly:
    """basis^T matrix basis."""
    return add(*({times(a, b): Fraction(entry)} for a, row in zip(basis, matrix, strict=True)
                 for b, entry in zip(basis, row, strict=True) if entry))


class Cone:
    """The SDP  max t: goal - t r = v^T Q v + sum_j f_j b^T S_j b + sum_i c_i g_i, Q, S_j >= 0.

    v holds the monomials of half the degree, b those that can multiply an image f_j, and the free
    polynomials g_i may enter in any amount c_i. The basis of v is fitted to a positive polynomial
    `size`, usually the goal: r is the sum of its squares, and r / size has mean 1 over a sample
    that no change of variables alters. So the margin t is a share of the goal, whatever the scale
    of its coefficients."""

    def __init__(self, size: Poly, arity: int):
        self.arity, self.degree = arity, degree(size)
        self.powers = monomials(arity, self.degree)
        self.at = {m: i for i, m in enumerate(self.powers)}
        self.half = monomials(arity, self.degree // 2)
        self.free = monomials(arity, (self.degree - 6) // 2)
        self.points, self.shares = self._sample(self.vector(size))
        self.mean = self.shares @ values(self.points, self.powers, self.degree)
        shown = values(self.points, self.half, self.degree // 2)
        spread, axes = np.linalg.eigh((shown * self.shares[:, None]).T @ shown * len(self.half))
        self.basis = axes / np.sqrt(spread) @ axes.T
        cells = np.zeros((len(self.half),) * 2 + (len(self.powers),))
        for (i, a), (j, b) in itertools.product(enumerate(self.half), repeat=2):
            cells[i, j, self.at[times(a, b)]] = 1
        self.cells = np.einsum("ai,ijm,bj->abm", self.basis, cells, self.basis, optimize=True)
        table = packed(self.cells)
        _, sizes, turn = np.linalg.svd(table, full_matrices=False)
        self.turn = turn.T / sizes
        self.table = table @ self.turn

    def _sample(self, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points scaled to size = 1, and shares that spread them by size^(-(n + 1) / degree),
        the one density of its kind that no change of variables alters."""
        rng, dimension = np.random.default_rng(0), self.arity + 1
        spread = np.eye(dimension)
        for _ in range(4):
            points = rng.normal(size=(SAMPLE, dimension)) @ spread.T
            height = values(points, self.powers, self.degree) @ size
            height = np.maximum(height, 1e-15 * height.max())
            drawn = np.sum((points @ np.linalg.inv(spread).T) ** 2, axis=1) ** (-dimension / 2)
            shares = height ** (-dimension / self.degree) / drawn
            shares /= shares.sum()
            points /= height[:, None] ** (1 / self.degree)
            spread = np.linalg.cholesky((points * shares[:, None]).T @ points)
        return points, shares

    def vector(self, poly: Poly) -> np.ndarray:
        out = np.zeros(len(self.powers))
        for m, c in poly.items():
            out[self.at[m]] = float(c)
        return out

    def moments(self, dual: np.ndarray) -> np.ndarray:
        """The functional's values on products of the fitted basis: trace 1, and PSD on squares."""
        return self.cells @ dual

    def multiplied(self, image: Poly) -> tuple[np.ndarray, np.ndarray]:
        """The map from a functional y to the matrix y(image * c c^T), and c in terms of b. In c,
        the image times c c^T has mean 1 on the sample, whatever the image's scale."""
        size = len(self.free)
        cells = np.zeros((size, size, len(self.powers)))
        for (i, a), (j, b) in itertools.product(enumerate(self.free), repeat=2):
            for m, c in image.items():
                cells[i, j, self.at[times(m, a, b)]] += float(c)
        spread, axes = np.linalg.eigh(cells @ self.mean)
        even = axes / np.sqrt(spread) @ axes.T
        return packed(np.einsum("ai,ijm,bj->abm", even, cells, even)) @ self.turn, even

    def solve(self, goal: Poly, images: Sequence[Poly] = (), free: Sequence[Poly] = ()) -> Solved:
        cost = self.vector(goal) @ self.turn
        height = np.abs(cost).max()
        trace = np.einsum("aam->m", self.cells) @ self.turn
        multiplied = [self.multiplied(image) for image in images]
        rows = np.vstack([trace, *(self.vector(g) @ self.turn for g in free), -self.table,
                          *(-block for block, _ in multiplied)])
        cones = [clarabel.ZeroConeT(1 + len(free)), clarabel.PSDTriangleConeT(len(self.half)),
                 *(clarabel.PSDTriangleConeT(len(self.free)) for _ in images)]
        settings = clarabel.DefaultSettings()
        settings.verbose, settings.max_threads = False, 1
        settings.dynamic_regularization_enable = False
        settings.static_regularization_constant = 1e-7
        found = clarabel.DefaultSolver(
            scipy.sparse.csc_matrix((len(cost),) * 2), cost / height,
            scipy.sparse.csc_matrix(rows), np.eye(len(rows))[0], cones, settings).solve()
        if found.status not in SETTLED:
            raise SolverError(f"the SDP ended with {found.status}")
        margin = float(cost @ found.x)
        cuts = np.cumsum([1, len(free), len(self.table), *(len(block) for block, _ in multiplied)])
        _, amounts, gram, *weights = np.split(np.array(found.z) * height, cuts)[:-1]
        weights = [even @ unpacked(weight, len(self.free)) @ even
                   for weight, (_, even) in zip(weights, multiplied, strict=True)]
        return Solved(margin, self.turn @ found.x,
                      unpacked(gram, len(self.half)) + margin * np.eye(len(self.half)),
                      [(weight + weight.T) / 2 for weight in weights], -amounts)

    def smallest(self, poly: Poly) -> np.ndarray:
        """The Gram matrix of `poly` with the smallest entries, in the fitted basis."""
        return unpacked(self.table @ (self.vector(poly) @ self.turn), len(self.half))


def separation(cone: Cone, goal: Poly, solved: Solved) -> Poly | None:
    """A functional, by its values on the monomials, that is nonnegative on every square and
    negative on the goal. It proves in exact arithmetic that the goal is no sum of squares."""
    share = min(-solved.margin, 0.5) / 3
    mixed = (1 - share) * solved.dual + share * cone.mean
    exact = {m: Fraction(v) for m, v in zip(cone.powers, mixed, strict=True)}
    if share <= 0 or sum(c * exact[m] for m, c in goal.items()) >= 0:
        return None
    return exact if ldl([[exact[times(a, b)] for b in cone.half] for a in cone.half]) else None


def whole(matrix: np.ndarray, bits: int) -> tuple[np.ndarray, Fraction]:
    """The matrix as integers times a power of two, `bits` bits below its largest entry."""
    shift = bits - math.frexp(np.abs(matrix).max())[1]
    entries = [[round(math.ldexp(entry, shift)) for entry in row] for row in matrix.tolist()]
    return np.array(entries, dtype=object), Fraction(2) ** -shift


def dyadic(matrix: np.ndarray, bits: int) -> np.ndarray:
    entries, unit = whole(matrix, bits)
    return entries * unit


def squares_nodes(cone: Cone, gram: np.ndarray, poly: Poly) -> list[dict] | None:
    """Proof nodes that add up to exactly `poly`, near which `gram` is in the fitted basis: squares
    of a numeric factor, whose exact leftover corrects the matrix, and small squares of one or two
    monomials for the end. Their `room` is a diagonal over the monomials that at most halves it."""
    if np.linalg.eigvalsh(gram)[0] <= 0:
        return None
    back = np.linalg.inv(cone.basis)
    room = 0.5 / len(gram) / np.einsum("ia,ij,ja->a", back, np.linalg.inv(gram), back)
    spare = {times(m, m): Fraction(r) for m, r in zip(cone.half, room, strict=True)}
    basis, unit = whole(cone.basis, BASIS_BITS)
    for _ in range(REFINEMENTS):
        kept = gram - back @ np.diag(room) @ back
        if np.linalg.eigvalsh(kept)[0] <= 0:
            return None
        factor, step = whole(np.linalg.cholesky(kept), FACTOR_BITS)
        columns, size = basis @ factor, unit * step
        left = add(poly, scale(form(cone.half, columns @ columns.T), -(size**2)))
        gram = gram + cone.smallest(add(left, scale(spare, -1)))
    nodes = [sq({m: c * size for m, c in zip(cone.half, column, strict=True) if c})
             for column in columns.T]
    widest: dict = {}
    for (one, a), (two, b) in itertools.combinations(zip(room, cone.half, strict=True), 2):
        widest[times(a, b)] = max(widest.get(times(a, b), (0,)), (one * two, one / two, a, b))
    halves = {times(m, m): m for m in cone.half}
    for m, c in list(left.items()):
        if m not in halves:
            _, ratio, a, b = widest[m]
            tilt = Fraction(2) ** round(math.log2(ratio) / 2)
            part = abs(c) / (2 * tilt)
            nodes.append(scale_node(part, sq({a: tilt, b: Fraction(1 if c > 0 else -1)})))
            left = add(left, {m: -c}, {times(a, a): -part * tilt**2}, {times(b, b): -part})
    if any(c < 0 for c in left.values()):
        return None
    return nodes + [scale_node(c, sq({halves[m]: Fraction(1)})) for m, c in left.items()]


def image(pick: Pick, arity: int) -> Poly:
    return compose(FORMS[pick[0]], list(pick[1]), arity)


def proof(cone: Cone, goal: Poly, picks: Sequence[Pick], solved: Solved, budget: Budget
          ) -> dict | None:
    """Evidence that these lemma images times squares, plus squares, give the goal, or None."""
    if solved.margin <= 0:
        return None
    rest, nodes = goal, []
    for (name, maps), weight in zip(picks, solved.weights, strict=True):
        short = dyadic(weight, WEIGHT_BITS)
        short += np.eye(len(short), dtype=int) * Fraction(np.trace(weight)) / 2 ** (WEIGHT_BITS - 4)
        nodes.append(mul_node(lemma_node(sos.BASES[name].affine.id,
                                         dict(zip(sos.AFFINE, maps, strict=True))),
                              gram_node(cone.free, short)))
        rest = add(rest, scale(mul(image((name, maps), cone.arity), form(cone.free, short)), -1))
    remainder = squares_nodes(cone, solved.gram, rest)
    if remainder is None:
        return None
    lemmas = [lemma.record() for name in sorted({name for name, _ in picks})
              for lemma in (sos.BASES[name].multiplied, sos.BASES[name].affine)]
    evidence = {"kind": "proof", "lemmas": lemmas, "tree": add_node(*nodes, *remainder)}
    proved = budget.check(problem(probe.names(cone.arity), goal), evidence)["verdict"] == "PROVED"
    return evidence if proved else None


def told(goal: Goal, budget: Budget) -> dict | None:
    cone, pick = Cone(goal.poly, goal.arity), (goal.lemma, goal.maps)
    solved = cone.solve(goal.poly, [image(pick, goal.arity)])
    budget.trace.append(f"margin={solved.margin:.1e}")
    budget.tick()
    return proof(cone, goal.poly, [pick], solved, budget)


def seed(setting: str, index: int, split: str) -> str:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}")
    return f"dense_squares:{split}:{setting}:{index}"


def directions(planted: Poly, maps: tuple[Poly, Poly], setting: Setting, rng: np.random.Generator
               ) -> np.ndarray:
    """The squares' coefficients as columns, at the size where the functional that separates the
    bare image stops separating the goal. So the boundary lies at that size or beyond it."""
    n = setting.arity
    near = add(sphere(n), *(mul(m, m) for m in maps))
    cone = Cone(mul(power(near, 3, n), *[sphere(n)] * setting.factor), n)
    dual = cone.solve(planted).dual
    moments = cone.moments(dual)
    drawn = rng.normal(size=(len(cone.half), setting.squares))
    if setting.floor is None:
        drawn *= rng.random(drawn.shape) < setting.density
        fitted = np.linalg.solve(cone.basis, drawn)
    else:
        weight, axes = np.linalg.eigh(moments)
        fitted = axes / np.sqrt(np.maximum(weight, 0) + setting.floor) @ axes.T @ drawn
    reach = -(cone.vector(planted) @ dual) / np.sum(fitted * (moments @ fitted))
    return cone.basis @ fitted * math.sqrt(reach)


def rounded(columns: np.ndarray, setting: Setting) -> tuple[Poly, ...]:
    """The squares' factors in a common unit that the image's coefficients are multiples of too,
    so that no residue of the goal shows the image alone."""
    unit = math.lcm(*(v.denominator for v in setting.values)) ** 3
    unit <<= max(0, SQUARE_BITS - math.frexp(np.abs(columns).max() * unit)[1])
    half = monomials(setting.arity, 4 if setting.factor else 3)
    return tuple({m: Fraction(c, unit) for m, c in zip(half, column, strict=True) if c}
                 for column in np.rint(columns * unit).T.astype(int).tolist())


def boundary(planted: Poly, squares: Poly, arity: int) -> float | None:
    """The size, within about 1%, at which adding the squares makes a sum of squares."""
    def separated(step: int) -> bool:
        poly = add(planted, scale(squares, 2 ** (step / STEPS)))
        return Cone(poly, arity).solve(poly).margin < 0

    high = 0
    while separated(high):
        high += STEPS
        if high > STEPS * DOUBLINGS:
            return None
    low = high - STEPS
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if separated(middle) else (low, middle)
    return 2 ** (low / STEPS)


def drawn(setting: Setting, key: str) -> Goal | None:
    """One goal, or None if its squares have no boundary in reach or no functional proves that it
    is no sum of squares."""
    rng, n = random.Random(key), setting.arity
    planted, [(lemma, maps, factor)] = probe.drawn(
        rng, probe.Family(n, 1, setting.factor, setting.values, 0, (), 0))
    columns = directions(planted, maps, setting, np.random.default_rng(rng.getrandbits(64)))
    size = boundary(planted, add(*(mul(s, s) for s in rounded(columns, setting))), n)
    if size is None:
        return None
    squares = rounded(columns * math.sqrt(setting.share * size), setting)
    poly = add(planted, *(mul(s, s) for s in squares))
    cone = Cone(poly, n)
    solved = cone.solve(poly)
    if separation(cone, poly, solved) is None:
        return None
    return Goal(poly, lemma, maps, factor, squares, solved.margin)


def goal(name: str, index: int, split: str = "tuning") -> Goal:
    """The first draw of this seed that is proved to be no sum of squares."""
    for draw in itertools.count():
        with contextlib.suppress(SolverError):
            made = drawn(SETTINGS[name], f"{seed(name, index, split)}:{draw}")
            if made:
                return replace(made, draws=draw + 1)
