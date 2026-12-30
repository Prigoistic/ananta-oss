"""Is s * goal a sum of squares for some s > 0 of a chosen degree? A small SDP, and exact proofs.

`search` solves

    max t:  s * goal - t r = v^T Q v,   Q >= 0

over the polynomials s of that degree with mean 1 on a sample of points where the goal is 1. The
basis v is fitted to these points, and r is the mean of its squares, so t is a share of the goal
whatever the scale of its coefficients. No lemma enters. `proof` turns an answer with room to spare
into a proof for the kernel: exact squares for s * goal, and an s that is strictly positive.

The equations are written at integer points, as many as there are coefficients, and the polynomials
are evaluated there in exact arithmetic. In monomials a dense goal of degree 18 would lose half the
digits of a double. The dual has one unknown for each point, and a step of Newton's method on it
costs one factorisation of that size.

A `View` says which squares may occur. `plain` allows all of them. `vanishing` and `in_ideal` allow
only those that vanish where the goal does. A goal with zeros needs that: every square in a proof
of it vanishes there, and among all squares the SDP finds no room.
"""

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lapack, null_space, solve_triangular

from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    cancel_node,
    compose,
    const_node,
    degree,
    ldl,
    linear,
    monomials,
    mul,
    nullspace,
    scale,
    scale_node,
    sq,
    var,
)
from experiments.rls_hard.dense_squares import form, times, values, whole

SAMPLE = 20_000
FLOOR = 1e-3
NODE_BITS = 26
BASIS_BITS = 120
GRAM_BITS = 300
SPARE_BITS = 2
LIFT_BITS = 6
WEIGHT_BITS = 60
CORRECTIONS = 12
MOMENT_BITS = 40
STEPS = 150
DROP = 0.2
LAST = 1e-13
Power = tuple[int, ...]
Point = tuple[Fraction, ...]


def arity(poly: Poly) -> int:
    return len(next(iter(poly)))


def sampled(size: Poly, count: int) -> np.ndarray:
    """Homogeneous points, scaled to size = 1 and spread by size^(-(n + 1) / degree), the one
    density of its kind that no change of variables alters. Coordinate 0 stands for 1. A small
    multiple of a sphere is added to the size, so that its zeros do not draw all points."""
    n, d = arity(size), degree(size)
    coefficients = np.array([float(c) for c in size.values()])
    rng, spread = np.random.default_rng(0), np.eye(n + 1)
    for turn in range(4):
        points = rng.normal(size=(SAMPLE, n + 1)) @ spread.T
        radius = np.sum((points @ np.linalg.inv(spread).T) ** 2, axis=1)
        height = np.maximum(values(points, list(size), d) @ coefficients, 0)
        height += FLOOR * (radius / (n + 1)) ** (d / 2) * (turn > 0) + 1e-15 * height.max()
        shares = height ** (-(n + 1) / d) * radius ** ((n + 1) / 2)
        shares /= shares.sum()
        points /= height[:, None] ** (1 / d)
        spread = np.linalg.cholesky((points * shares[:, None]).T @ points)
    return points[rng.choice(SAMPLE, count, p=shares)]


@dataclass(frozen=True)
class View:
    """A goal in coordinates in which monomials span the squares that may occur.

    `half` lists these monomials for a multiplier of a given degree, and `points` draws homogeneous
    points. `back` takes a polynomial, read as homogeneous of a given degree, to the goal's own
    coordinates, and sends the polynomials in `free` to zero."""

    goal: Poly
    poly: Poly
    degree: int
    half: Callable[[int], list[Power]]
    points: Callable[[int], np.ndarray]
    back: Callable[[Poly, int], Poly]
    free: Callable[[int], list[Poly]]


def plain(goal: Poly) -> View:
    n, d = arity(goal), degree(goal)
    return View(goal, goal, d, lambda extra: monomials(n, (d + extra) // 2),
                lambda count: sampled(goal, count), lambda poly, _: poly, lambda extra: [])


def moved(poly: Poly, turn: list[list[Fraction]], total: int) -> Poly:
    """The polynomial, made homogeneous of degree `total`, at the point turn @ (1, y)."""
    n = arity(poly)
    return compose({(total - sum(m), *m): c for m, c in poly.items()},
                   [linear([*row[1:], row[0]], n) for row in turn], n)


def vanishing(goal: Poly, zeros: list[Point]) -> View:
    """Only squares that vanish at these independent zeros, given in homogeneous coordinates. A
    linear change of coordinates takes zero j to the j-th unit vector, where a polynomial of
    degree h vanishes if it lacks the h-th power of coordinate j."""
    n, d = arity(goal), degree(goal)
    columns = [list(zero) for zero in zeros]
    for i in range(n + 1):
        unit = [Fraction(int(i == j)) for j in range(n + 1)]
        if not nullspace([list(row) for row in zip(*columns, unit, strict=True)],
                         len(columns) + 1):
            columns.append(unit)
    turn = [list(row) for row in zip(*columns, strict=True)]
    back = [list(row) for row in zip(*(solution(turn, [int(i == j) for i in range(n + 1)])
                                       for j in range(n + 1)), strict=True)]
    poly = moved(goal, turn, d)

    def half(extra: int) -> list[Power]:
        h = (d + extra) // 2
        powers = {tuple(h * (i == j) for i in range(1, n + 1)) for j in range(len(zeros))}
        return [m for m in monomials(n, h) if m not in powers]

    return View(goal, poly, d, half, lambda count: sampled(poly, count),
                lambda q, total: moved(q, back, total), lambda extra: [])


def in_ideal(goal: Poly, u: Poly, v: Poly) -> View | None:
    """Only squares (a u + b v)^2, for a goal in x and y that lies in the squared ideal (u, v)^2,
    or None if it does not. It becomes a polynomial in x, y, U and V, quadratic in the last two.
    U = u and V = v take it back. They also send v U - u V to zero, so its multiples are free. The
    multiplier's degree must stay below 4 deg u - deg goal. From there on the squares include
    (v U - u V)^2, which is zero, and the SDP's dual has no interior."""
    lifted = lift(goal, u, v)
    if lifted is None:
        return None
    e, d = degree(u), degree(goal)
    own = [var(0, 2), var(1, 2), u, v]
    twisted = [add(raised(v, 2, 0), scale(raised(u, 1, 1), -1)),
               add(raised(v, 1, 1), scale(raised(u, 0, 2), -1))]

    def points(count: int) -> np.ndarray:
        at, rng = sampled(goal, count), np.random.default_rng(1)
        sizes = [values(at, list(g), e) @ np.array([float(c) for c in g.values()])
                 for g in (u, v)]
        return np.column_stack([at, *(size * rng.normal(size=count) for size in sizes)])

    def free(extra: int) -> list[Poly]:
        return [mul(t, {(*m, 0, 0): Fraction(1)}) for t in twisted
                for m in monomials(2, d - 3 * e + extra)]

    return View(goal, lightest(lifted, free(0), points(1000)), d - 2 * e + 2,
                lambda extra: [(*m, *last) for last in ((1, 0), (0, 1))
                               for m in monomials(2, (d + extra) // 2 - e)],
                points, lambda poly, _: compose(poly, own, 2), free)


def raised(poly: Poly, i: int, j: int) -> Poly:
    """poly * U^i * V^j in the variables x, y, U and V."""
    return {(*m, i, j): c for m, c in poly.items()}


def lift(goal: Poly, u: Poly, v: Poly) -> Poly | None:
    """a U^2 + b U V + c V^2 with goal = a u^2 + b u v + c v^2, or None. One linear system for each
    degree, from the top, finds the parts of a, b and c. The top forms of u and v, which have the
    same degree, must share no factor."""
    def part(poly: Poly, total: int) -> Poly:
        return {m: c for m, c in poly.items() if sum(m) == total}

    products, e = [mul(u, u), mul(u, v), mul(v, v)], degree(u)
    parts: list[Poly] = []
    for k in range(degree(goal) - 2 * e, -1, -1):
        shapes = [(i, m) for i in range(3) for m in part(dict.fromkeys(monomials(2, k)), k)]
        columns = [mul({m: Fraction(1)}, part(products[i], 2 * e)) for i, m in shapes]
        cells = list(part(dict.fromkeys(monomials(2, k + 2 * e)), k + 2 * e))
        found = solution([[column.get(m, 0) for column in columns] for m in cells],
                         [goal.get(m, 0) for m in cells])
        if found is None:
            return None
        for (i, m), c in zip(shapes, found, strict=True):
            goal = add(goal, scale(mul({m: Fraction(1)}, products[i]), -c))
            parts.append(raised({m: c}, 2 - i, i))
    return None if goal else {m: c for m, c in add(*parts).items() if c}


def lightest(poly: Poly, free: list[Poly], points: np.ndarray) -> Poly:
    """`poly` less the multiples of `free` that leave the least at these points, each as short as
    that allows. `lift` may choose terms that are 10^5 times larger and cancel, and then the SDP
    runs out of digits."""
    if not free:
        return poly
    shown = np.stack([values(points, list(p), degree(poly)) @ [float(c) for c in p.values()]
                      for p in (poly, *free)], axis=1)
    amounts = np.linalg.lstsq(shown[:, 1:], shown[:, 0])[0]
    left = np.linalg.norm(shown[:, 0] - shown[:, 1:] @ amounts)
    heights = np.log2(left / np.linalg.norm(shown[:, 1:], axis=0))
    units = [Fraction(2) ** (math.floor(height) - LIFT_BITS) for height in heights]
    return add(poly, *(scale(p, -unit * round(amount / unit))
                       for p, amount, unit in zip(free, amounts.tolist(), units, strict=True)))


def solution(rows: list[list[Fraction]], right: list[Fraction]) -> list[Fraction] | None:
    """An exact solution of rows @ x = right, zero where it is free, or None."""
    kernel = nullspace([[*row, -b] for row, b in zip(rows, right, strict=True)], len(rows[0]) + 1)
    return kernel[-1][:-1] if kernel and kernel[-1][-1] else None


def orthonormal(points: np.ndarray, powers: list[Power], total: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """Coefficient columns of polynomials that are orthonormal on the sample, and their values."""
    shown = values(points, powers, total)
    size = np.sqrt(np.mean(shown**2, axis=0))
    upper = np.linalg.qr(shown / size, mode="r") / math.sqrt(len(points))
    basis = solve_triangular(upper, np.eye(len(powers))) / size[:, None]
    return basis, shown @ basis


def factored(matrix: np.ndarray) -> tuple:
    return cho_factor(matrix + 1e-15 * np.trace(matrix) / len(matrix) * np.eye(len(matrix)))


class Fit:
    """A basis of squares over the monomials `half` that is orthonormal on a sample of points, and
    integer nodes, chosen from the sample, whose values determine what such squares add up to."""

    def __init__(self, points: np.ndarray, half: list[Power]):
        self.points, self.half, self.degree = points, half, 2 * max(map(sum, half))
        self.basis, shown = orthonormal(points, half, self.degree // 2)
        kernel = (shown @ shown.T) ** 2
        _, order, rank, _ = lapack.dpstrf(kernel, lower=1, tol=1e-13 * kernel.max())
        span = len({times(a, b) for a in half for b in half})
        chosen = points[order[:min(rank, span)] - 1]
        exponents = np.frexp(np.abs(chosen).max(1))[1].tolist()
        self.units = [Fraction(2) ** (e - NODE_BITS) for e in exponents]
        self.nodes = [[round(math.ldexp(x, NODE_BITS - e)) for x in row]
                      for row, e in zip(chosen.tolist(), exponents, strict=True)]
        self.squares = self.combined(half, self.basis, self.degree // 2)
        self.overlap = factored((self.squares @ self.squares.T) ** 2)

    def table(self, powers: list[Power], total: int) -> np.ndarray:
        """These monomials at the integer nodes, homogeneous of degree `total`."""
        columns = [np.array([[x**e for e in range(total + 1)] for x in column], dtype=object)
                   for column in zip(*self.nodes, strict=True)]
        return np.stack([math.prod(column[:, e] for column, e in
                                   zip(columns, (total - sum(m), *m), strict=True))
                         for m in powers], axis=1)

    def floats(self, entries: np.ndarray, total: int, unit: Fraction) -> np.ndarray:
        return np.array([[float(entry * unit * step**total) for entry in row]
                         for row, step in zip(entries, self.units, strict=True)])

    def combined(self, powers: list[Power], columns: np.ndarray, total: int) -> np.ndarray:
        """The polynomials with these columns of coefficients, at the nodes."""
        entries, unit = whole(columns, BASIS_BITS)
        return self.floats(self.table(powers, total) @ entries, total, unit)

    def at(self, poly: Poly, total: int) -> np.ndarray:
        if not poly:
            return np.zeros(len(self.nodes))
        common = math.lcm(*(c.denominator for c in poly.values()))
        entries = np.array([[int(c * common)] for c in poly.values()], dtype=object)
        shown = self.table(list(poly), total) @ entries
        return self.floats(shown, total, Fraction(1, common))[:, 0]

    def smallest(self, at: np.ndarray) -> np.ndarray:
        """The Gram matrix with the smallest entries of the polynomial with these values. It is
        exactly symmetric, as `fixed_cholesky` demands of what it corrects."""
        gram = (self.squares * cho_solve(self.overlap, at)[:, None]).T @ self.squares
        return (gram + gram.T) / 2


@dataclass(frozen=True)
class Found:
    """The SDP's answer: the margin t, the Gram matrix of s * goal in the fitted basis and its
    lowest eigenvalue, s, the amounts of the free polynomials, and the weights at the nodes of a
    functional that is nonnegative on squares. It proves that no margin exceeds `bound`. If that is
    far above `margin`, the solver stopped early and the margin says nothing."""

    fit: Fit
    margin: float
    bound: float
    gram: np.ndarray
    lowest: float
    multiplier: Poly
    amounts: np.ndarray
    weights: np.ndarray


def search(view: View, extra: int) -> Found | None:
    half = view.half(extra)
    span = len({times(a, b) for a in half for b in half})
    fit = Fit(view.points(max(2 * span, 1500)), half)
    own = arity(view.goal)
    lines = [(*m, *(0,) * (len(half[0]) - own)) for m in monomials(own, extra)]
    basis, shown = orthonormal(fit.points, lines, extra)
    mean = shown.mean(0)
    first, others = mean / (mean @ mean), null_space(mean[None])
    raw = fit.combined(lines, basis, extra) * fit.at(view.poly, view.degree)[:, None]
    free = [fit.at(poly, fit.degree)[:, None] for poly in view.free(extra)]
    fixed = raw @ first
    best = centred(fit, fixed,
                   np.hstack([-np.mean(fit.squares**2, axis=1)[:, None], raw @ others, *free]))
    if best is None:
        return None
    gram, lowest, z, weights = best
    cut = 1 + others.shape[1]
    return Found(fit, z[0], max(z[0], float(fixed @ weights)), gram, lowest,
                 dict(zip(lines, basis @ (first + others @ z[1:cut]), strict=True)), z[cut:],
                 weights)


def centred(fit: Fit, fixed: np.ndarray, columns: np.ndarray
            ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """max z_0 with v^T Q v = fixed + columns @ z at the nodes and Q > 0. Newton's method follows
    the barrier path of the dual. Of the matrices on the way, each with z_0 shared out over its
    diagonal, the answer is the one whose lowest eigenvalue is largest."""
    size, shown = len(fit.half), fit.squares
    scales = np.abs(columns).max(0)
    columns = columns / scales
    aim = -np.eye(len(scales))[0] / scales[0]
    y = 1 / np.sum(shown**2, axis=1)
    y *= aim[0] / (columns[:, 0] @ y)
    barrier, best = 1.0, None
    for _ in range(STEPS):
        try:
            low = np.linalg.cholesky((shown * y[:, None]).T @ shown)
            seen = solve_triangular(low, shown.T, lower=True)
            curvature = factored((seen.T @ seen) ** 2)
        except np.linalg.LinAlgError:
            break
        pulled = cho_solve(curvature, columns)
        ahead = cho_solve(curvature, np.sum(seen**2, axis=0) - fixed / barrier)
        z = np.linalg.solve(columns.T @ pulled, barrier * (columns.T @ (y + ahead) - aim))
        step = ahead - pulled @ z / barrier
        change = (seen * step) @ seen.T
        if not np.isfinite(change).all():
            break
        lowest, highest = np.linalg.eigvalsh(change)[[0, -1]]
        inside = max(-lowest, highest)
        if inside < 1:
            back = solve_triangular(low, np.eye(size), lower=True)
            gram = barrier * back.T @ (np.eye(size) - change) @ back
            gram = settled(fit, gram + z[0] / scales[0] / size * np.eye(size),
                           fixed + columns[:, 1:] @ z[1:])
            floor = np.linalg.eigvalsh(gram)[0]
            if best is None or floor > best[1]:
                best = gram, floor, z / scales, y
        y = y + step * min(1, 0.9 / max(-lowest, 1e-9))
        if inside < 0.9:
            barrier *= DROP
        if barrier < LAST:
            break
    return best


def settled(fit: Fit, gram: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The matrix, moved until v^T gram v has these values at the nodes: first in its own metric,
    which keeps it positive, and then by the smallest entries."""
    shown = fit.squares
    for _ in range(3):
        overlap = shown @ gram @ shown.T
        try:
            move = cho_solve(factored(overlap**2), at - np.diag(overlap))
        except np.linalg.LinAlgError:
            break
        gram = gram + gram @ ((shown * move[:, None]).T @ shown) @ gram
    for _ in range(2):
        gram = gram + fit.smallest(at - np.sum((shown @ gram) * shown, axis=1))
    return (gram + gram.T) / 2


def exact_squares(fit: Fit, gram: np.ndarray, poly: Poly) -> list[tuple[Fraction, Poly]] | None:
    """Weighted squares that add up to exactly `poly`, near which `gram` is in the fitted basis: the
    columns of a factor, shortened, and small squares for what they leave over. `room` is set aside
    for these, a diagonal over the monomials that at most halves the matrix. The columns are only
    as long as it asks for, because the kernel limits the length of every number."""
    size, back = len(gram), np.linalg.inv(fit.basis)
    room = 0.5 / size / np.einsum("ia,ij,ja->a", back, np.linalg.inv(gram), back)
    if not (room > 0).all():
        return None
    spots = widest(fit.half, room)
    matrix = corrected(fit, gram, poly, spots) - np.diag([Fraction(r) for r in room])
    factor = fixed_cholesky([[int(entry * 2**GRAM_BITS) for entry in row] for row in matrix])
    if factor is None:
        return None
    tight = min(math.sqrt(r / row[i]) for i, (r, row) in enumerate(zip(room, matrix, strict=True)))
    grains = [Fraction(2) ** math.floor(math.log2(math.sqrt(r) * tight / size**1.5) - SPARE_BITS)
              for r in room]
    columns = [{fit.half[i]: grains[i] * c for i in range(k, size)
                if (c := round(Fraction(factor[i][k], 2**GRAM_BITS) / grains[i]))}
               for k in range(size)]
    small = absorbed(add(poly, *(scale(mul(c, c), -1) for c in columns)), fit.half, spots)
    return None if small is None else [(Fraction(1), column) for column in columns] + small


def widest(half: list[Power], room: np.ndarray) -> dict[Power, tuple[float, float, Power, Power]]:
    """For every product of two monomials, the two with the most room between them: the geometric
    mean of their room, the room of the first, and both."""
    out: dict[Power, tuple] = {}
    pairs = itertools.combinations_with_replacement(zip(room, half, strict=True), 2)
    for (one, a), (two, b) in pairs:
        key = times(a, b)
        out[key] = max(out.get(key, (0.0,)), (math.sqrt(one * two), one, a, b))
    return out


def corrected(fit: Fit, gram: np.ndarray, poly: Poly, spots: dict[Power, tuple]) -> np.ndarray:
    """The Gram matrix over the monomials, in fixed-point numbers, corrected until what is missing
    from `poly` is small beside the room for it."""
    basis, unit = whole(fit.basis, BASIS_BITS)
    matrix, move = np.zeros(gram.shape, dtype=object), gram
    for _ in range(CORRECTIONS):
        entries, step = whole(move, BASIS_BITS)
        matrix = matrix + basis @ entries @ basis.T * (unit**2 * step)
        left = add(poly, scale(form(fit.half, matrix), -1))
        if all(abs(c) * len(gram) ** 2 < spots[m][0] for m, c in left.items()):
            break
        move = fit.smallest(fit.at(left, fit.degree))
    return matrix


def absorbed(left: Poly, half: list[Power], spots: dict[Power, tuple]
             ) -> list[tuple[Fraction, Poly]] | None:
    """`left` as squares of one or two monomials, or None if there is too little room for it."""
    own, squares = {times(m, m): m for m in half}, []
    for m in [m for m in left if m not in own]:
        _, one, a, b = spots[m]
        part = Fraction(2) ** math.floor(math.log2(one / (2 * len(half))) / 2)
        square = {a: part, b: left[m] / (2 * part)}
        squares.append((Fraction(1), square))
        left = add(left, scale(mul(square, square), -1))
    if any(c < 0 for c in left.values()):
        return None
    return squares + [(c, {own[m]: Fraction(1)}) for m, c in left.items()]


def fixed_cholesky(rows: list[list[int]]) -> list[list[int]] | None:
    """The lower factor of a positive matrix, both in units of 2^-GRAM_BITS, or None."""
    factor: list[list[int]] = []
    for i, given in enumerate(rows):
        row: list[int] = []
        for j in range(i + 1):
            above = row if j == i else factor[j]
            left = (given[j] << GRAM_BITS) - sum(map(int.__mul__, row, above))
            if j < i:
                row.append(left // factor[j][j])
            elif left <= 0:
                return None
            else:
                row.append(math.isqrt(left))
        factor.append(row)
    return factor


def square_nodes(view: View, fit: Fit, gram: np.ndarray, poly: Poly) -> dict | None:
    """A node for `poly`, in the view's coordinates, as a sum of squares."""
    common = math.lcm(*(c.denominator for c in poly.values()))
    squares = exact_squares(fit, gram * common, scale(poly, common))
    if squares is None:
        return None
    shown = [(weight, sq(view.back(square, fit.degree // 2))) for weight, square in squares]
    return scale_node(Fraction(1, common), add_node(*(
        node if weight == 1 else scale_node(weight, node) for weight, node in shown)))


def positive(s: Poly) -> dict | None:
    """A node that proves s > 0: a positive constant plus squares."""
    view, one = plain(s), (0,) * arity(s)
    found = search(view, 0)
    if found is None or found.lowest <= 0:
        return None
    first = np.linalg.inv(found.fit.basis)[:, found.fit.half.index(one)]
    most = 1 / (first @ np.linalg.solve(found.gram, first))
    constant = Fraction(2) ** math.floor(math.log2(most / 2))
    squares = square_nodes(view, found.fit, found.gram - float(constant) * np.outer(first, first),
                           add(s, {one: -constant}))
    return squares and add_node(const_node(constant), squares)


def proof(view: View, extra: int) -> tuple[Found | None, dict | None]:
    """The SDP's answer for multipliers of this degree, and a node that proves the goal, or None.
    In three or more variables an s > 0 of degree 4 need not be a sum of squares, and then it has no
    proof here."""
    found = search(view, extra)
    if found is None or found.lowest <= 0:
        return found, None
    top = 2.0 ** math.frexp(max(map(abs, found.multiplier.values())))[1] if extra else 1.0

    def short(c: float) -> Fraction:
        return Fraction(round(math.ldexp(c / top, WEIGHT_BITS)), 2**WEIGHT_BITS)

    s = {m: short(c) if extra else Fraction(1) for m, c in found.multiplier.items()}
    free = [scale(poly, short(c)) for poly, c in zip(view.free(extra), found.amounts, strict=True)]
    squares = square_nodes(view, found.fit, found.gram / top, add(mul(view.poly, s), *free))
    if squares is None or not extra:
        return found, squares
    strict = positive(view.back(s, extra))
    return found, strict and cancel_node(strict, squares, view.goal)


def separated(found: Found, poly: Poly) -> bool:
    """Whether the functional proves in exact arithmetic that `poly` is no sum of squares. Mixed
    with a little of one that has only positive weights, it must be negative on `poly` and positive
    on every square. Its values on products of the fitted basis are rounded for the second check,
    which leaves the rounding more than it can have cost."""
    fit, size = found.fit, len(found.fit.half)
    share = min(-found.bound, 0.5) / 3
    if share <= 0:
        return False
    even = size / len(fit.nodes) / np.sum(fit.squares**2, axis=1)
    entries, unit = whole(((1 - share) * found.weights + share * even)[None], WEIGHT_BITS)
    weights = [w * unit * step**fit.degree for w, step in zip(entries[0], fit.units, strict=True)]
    at = fit.table(list(poly), fit.degree) @ np.array(list(poly.values()), dtype=object)
    if sum(w * v for w, v in zip(weights, at, strict=True)) >= 0:
        return False
    common = math.lcm(*(w.denominator for w in weights))
    basis, grain = whole(fit.basis, BASIS_BITS)
    shown = fit.table(fit.half, fit.degree // 2) @ basis
    moments = shown.T @ (np.array([[int(w * common)] for w in weights], dtype=object) * shown)
    unit = grain**2 / common * 2**MOMENT_BITS
    return ldl([[Fraction(round(entry * unit) - size * (i == j), 2**MOMENT_BITS)
                 for j, entry in enumerate(row)] for i, row in enumerate(moments)]) is not None
