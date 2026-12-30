"""A first look at the dense-square goals of `dense_squares.py`, and the attacks that break them.

Each goal is a lemma image times a square, plus dense squares, and is proved to be no sum of
squares itself. The attacks:

    multiplier  uses no lemma. One SDP looks for a quadratic s > 0 that makes s * goal a sum of
                squares. It exists for every goal of this kind: 1 + a^2 + b^2 does it for both
                training lemmas f(a, b), and that is how this repository proves them.
    ball        the same with s = 1 + |x|^2, which is often enough. The registered `sdp_full` tries
                that too, but in plain monomials the margin can drown in the solver's error.
    ruled       the choices that the ontology's rule offers for the goal: all of them, or 4,096
                drawn from them if there are more. One SDP may use any listed image, and its dual
                prices the whole list in one pass. If it gives up, no choice on the list works.
    found       maps that no list holds: fitted to the goal where the dual lives, moved downhill on
                its price, and handed to the same SDP.
    baselines   the registered ones, each in a process that is killed at its cap: 20 seconds for
                the five that began as the choice probe's attacks, and 5 for the eight older ones.

Two controls know the planted choice. `told` is handed the lemma and the maps, like a perfect
choice. `listed` is `ruled` with the planted choice hidden in the list, as the plan's rule A3 asks,
and filled up to 4,096 with random maps. "proved" always means a proof that the kernel accepted.

Each goal is a unit of two parts that take a few minutes at most. Finished units are kept in a
directory, so a run can stop, resume or be split. `baselines` needs a second process. Its rows can
also come from another machine, with `--baselines FILE`, and each names the machine that made it.

    OMP_NUM_THREADS=1 python -m experiments.rls_hard.dense_look --units DIR --out record.json
"""

import argparse
import dataclasses
import functools
import hashlib
import itertools
import json
import platform
import random
import statistics
import time
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy.optimize

from ananta.baselines import BASELINES, Budget
from ananta.baselines.core import OutOfBudget
from ananta.baselines.images import FORMS, independent
from ananta.baselines.sdp import solve_gram
from ananta.domains import sos
from ananta.domains.algebra import (
    Poly,
    add,
    add_node,
    cancel_node,
    const_node,
    degree,
    gram_node,
    linear,
    monomials,
    mul,
    problem,
    scale,
    terms,
)
from ananta.evaluation.sos_bench import Worker
from ananta.rls.rules import PROBES, order, probes
from experiments.rls_hard import choice_probe as probe
from experiments.rls_hard import dense_squares
from experiments.rls_hard.dense_squares import (
    SETTINGS,
    WEIGHT_BITS,
    Cone,
    Goal,
    Pick,
    SolverError,
    dyadic,
    form,
    image,
    proof,
    squares_nodes,
    values,
)

CAP = 60.0
TOLD_CAP = 30.0
GOALS = 8
LIST = 4096
KEEP = 8
FITS = 60
MAPS, ROWS = 5000, 600_000
MAP_BITS = 12
SIDE_BITS = 20
Price = Callable[[Cone, np.ndarray, Budget], list[Pick]]


def lifted(goal: Poly, sides: np.ndarray, pairs: list[tuple[int, int]], budget: Budget
           ) -> dict | None:
    """Evidence that s * goal is a sum of squares. The quadratic s > 0 starts as the sum of the
    squared `sides`, which are rows over 1 and the variables. The SDP may add any amount of the
    products of these pairs of sides. What it adds to one square it takes from the first."""
    arity = len(sides) - 1
    lines = monomials(arity, 1)
    affine = [dict(zip(lines, row, strict=True)) for row in sides]
    whole = mul(goal, add(*(mul(side, side) for side in affine)))
    first = scale(mul(goal, affine[0], affine[0]), -1)
    free = [add(mul(goal, affine[i], affine[j]), *[first] * (i == j)) for i, j in pairs]
    budget.tick()
    cone = Cone(whole, arity)
    solved = cone.solve(whole, free=free)
    budget.trace.append(f"margin={solved.margin:.1e}")
    budget.tick()
    weight = np.eye(len(sides))
    for (i, j), amount in zip(pairs, solved.amounts, strict=True):
        weight[i, j] -= amount / 2
        weight[j, i] -= amount / 2
        weight[0, 0] += amount * (i == j)
    exact = sides.T @ dyadic(weight, WEIGHT_BITS) @ sides
    nodes = squares_nodes(cone, solved.gram, mul(goal, form(lines, exact)))
    if nodes is None:
        return None
    constant = Fraction(0.5 / np.linalg.inv(exact.astype(float))[0, 0])
    exact[0, 0] -= constant
    evidence = {"kind": "proof", "lemmas": [], "tree": cancel_node(
        add_node(const_node(constant), gram_node(lines, exact.tolist())), add_node(*nodes), goal)}
    proved = budget.check(problem(probe.names(arity), goal), evidence)["verdict"] == "PROVED"
    return evidence if proved else None


def multiplier(goal: Poly, arity: int, budget: Budget) -> dict | None:
    """Evidence that s * goal is a sum of squares for some quadratic s > 0."""
    cone = Cone(goal, arity)
    spread = np.linalg.cholesky((cone.points * cone.shares[:, None]).T @ cone.points)
    pairs = list(itertools.combinations_with_replacement(range(arity + 1), 2))
    return lifted(goal, dyadic(np.linalg.inv(spread), SIDE_BITS), pairs[1:], budget)


def ball(goal: Poly, arity: int, budget: Budget) -> dict | None:
    """Evidence that (1 + |x|^2) * goal is a sum of squares."""
    return lifted(goal, np.eye(arity + 1, dtype=object), [], budget)


def lemma_at(name: str, a, b, c) -> np.ndarray:
    return sum(float(v) * a**i * b**j * c**k for (i, j, k), v in sos.FORMS[name].items())


def lemma_slopes(name: str, a, b, c) -> tuple[np.ndarray, np.ndarray]:
    parts = [(i, j, k, float(v)) for (i, j, k), v in sos.FORMS[name].items()]
    return (sum(v * i * a ** (i - 1) * b**j * c**k for i, j, k, v in parts if i),
            sum(v * j * a**i * b ** (j - 1) * c**k for i, j, k, v in parts if j))


class Prices:
    """What a functional y says about lemma images: the lowest y(image * q^2) over factors q, as a
    share of the image's size beside the goal. Only an image priced below zero can help. Maps are
    rows in coordinates in which the sampled points, where the goal is 1, spread evenly."""

    def __init__(self, cone: Cone, dual: np.ndarray, rng: np.random.Generator):
        at = cone.points[rng.choice(len(cone.points), 3 * len(cone.powers), p=cone.shares)]
        self.weights = dual @ np.linalg.pinv(values(at, cone.powers, cone.degree))
        self.axes = np.linalg.cholesky(at.T @ at / len(at))
        self.points, self.last = at @ np.linalg.inv(self.axes).T, at[:, 0]
        free = values(at, cone.free, (cone.degree - 6) // 2)
        self.free = free @ np.linalg.inv(np.linalg.cholesky(free.T @ free / len(at))).T
        weight, axes = np.linalg.eigh(cone.moments(dual))
        shown = values(cone.points, cone.half, cone.degree // 2) @ cone.basis @ axes
        spread = np.maximum(weight, 0) + 1e-3 / len(weight)
        near = cone.shares / np.sum(shown**2 / spread, axis=1)
        self.near = cone.points[rng.choice(len(near), 400, p=near / near.sum())]

    def score(self, name: str, maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The prices of maps of shape (count, 2, arity + 1), and their slopes."""
        a, b = (maps[:, i] @ self.points.T for i in (0, 1))
        images, k = lemma_at(name, a, b, self.last), self.free.shape[1]
        pairs = (self.free[:, :, None] * self.free[:, None]).reshape(-1, k * k)
        low = ((images * self.weights) @ pairs).reshape(-1, k, k)
        size = (images @ pairs).reshape(-1, k, k) / len(self.last)
        size += 1e-9 * np.trace(size, axis1=1, axis2=2)[:, None, None] * np.eye(k)
        back = np.linalg.inv(np.linalg.cholesky(size))
        found, axes = np.linalg.eigh(back @ low @ back.transpose(0, 2, 1))
        factor = np.einsum("sji,sj->si", back, axes[:, :, 0]) @ self.free.T
        pull = (self.weights - found[:, :1] / len(self.last)) * factor**2
        slopes = [(pull * s) @ self.points for s in lemma_slopes(name, a, b, self.last)]
        return found[:, 0], np.stack(slopes, 1)

    def descend(self, name: str, maps: np.ndarray) -> tuple[float, np.ndarray]:
        def value(flat):
            price, slope = self.score(name, flat.reshape(1, 2, -1))
            return price[0], slope.ravel()

        found = scipy.optimize.minimize(value, maps.ravel(), jac=True, method="BFGS",
                                        options={"maxiter": 60})
        return float(found.fun), found.x.reshape(2, -1)

    def fit(self, name: str, start: np.ndarray) -> tuple[float, np.ndarray]:
        """The error and the maps of an image times a square that comes near the goal itself where
        the functional lives. `start` holds two maps and, if the goal has one, a factor."""
        at, last = self.near @ np.linalg.inv(self.axes).T, self.near[:, 0]

        def parts(flat):
            rows = flat.reshape(start.shape) @ at.T
            return rows[0], rows[1], rows[2] if len(rows) == 3 else np.ones(len(at))

        def off(flat):
            a, b, q = parts(flat)
            return lemma_at(name, a, b, last) * q**2 - 1

        def slope(flat):
            a, b, q = parts(flat)
            pulls = [s * q**2 for s in lemma_slopes(name, a, b, last)]
            pulls.append(2 * q * lemma_at(name, a, b, last))
            return np.hstack([pull[:, None] * at for pull in pulls[:len(start)]])

        found = scipy.optimize.least_squares(off, start.ravel(), slope, method="lm", max_nfev=80)
        return found.cost, found.x.reshape(start.shape)[:2]


def columns(goal: Poly, arity: int, price: Price, budget: Budget, picks: list[Pick]
            ) -> dict | None:
    """Add to `picks` the images that the SDP's dual prices lowest, until those it has prove the
    goal or no other is priced below zero."""
    cone = Cone(goal, arity)
    solved = cone.solve(goal)
    while fresh := price(cone, solved.dual, budget):
        budget.tick()
        picks += fresh
        solved = cone.solve(goal, [image(pick, arity) for pick in picks])
        budget.trace.append(f"images={len(picks)} margin={solved.margin:.1e}")
        evidence = proof(cone, goal, picks, solved, budget)
        if evidence:
            return evidence
    return None


def listed(goal: Goal, offered: list[Pick], family: tuple[Fraction, ...], rng: random.Random
           ) -> list[Pick]:
    """A list of 4,096: the planted choice, those that the rule offers, and random ones."""
    picks = offered[:LIST - 1]
    while len(picks) < LIST - 1:
        rows = tuple(tuple(rng.choice(family) for _ in range(goal.arity + 1)) for _ in range(2))
        if independent(rows):
            picks.append((rng.choice(sos.TRAIN_FORMS),
                          tuple(linear([*r[1:], r[0]], goal.arity) for r in rows)))
    picks.insert(rng.randrange(LIST), (goal.lemma, goal.maps))
    return picks


def priced(cone: Cone, dual: np.ndarray, picks: list[Pick]) -> np.ndarray:
    prices, out = Prices(cone, dual, np.random.default_rng(0)), np.zeros(len(picks))
    for name in sorted({name for name, _ in picks}):
        at = [i for i, pick in enumerate(picks) if pick[0] == name]
        rows = np.array([[probe.row(m, cone.arity) for m in picks[i][1]] for i in at], dtype=float)
        out[at] = prices.score(name, rows @ prices.axes)[0]
    return out


def from_list(picks: list[Pick]) -> Price:
    def price(cone: Cone, dual: np.ndarray, budget: Budget) -> list[Pick]:
        prices = priced(cone, dual, picks)
        return [picks[i] for i in np.argsort(prices)[:KEEP] if prices[i] < 0]

    return price


def from_dual(rng: np.random.Generator) -> Price:
    def price(cone: Cone, dual: np.ndarray, budget: Budget) -> list[Pick]:
        rows = 2 + (len(cone.free) > 1)
        while True:
            prices, found = Prices(cone, dual, rng), []
            size = np.sqrt(np.mean(prices.last**2))
            for name in FORMS:
                fits = []
                for _ in range(FITS):
                    budget.tick()
                    start = rng.normal(size=(rows, cone.arity + 1))
                    start[:2] *= size * np.exp(rng.uniform(-1.2, 1.2))
                    fits.append(prices.fit(name, start))
                for _, maps in sorted(fits, key=lambda fit: fit[0])[:KEEP // 2]:
                    value, maps = prices.descend(name, maps)
                    found.append((value, name, maps @ np.linalg.inv(prices.axes)))
            if picks := distinct(found, cone.arity):
                return picks

    return price


def distinct(found: list[tuple[float, str, np.ndarray]], arity: int) -> list[Pick]:
    """The maps priced below zero, cheapest first, as short fractions and up to their signs."""
    picks: list[Pick] = []
    for value, name, rows in sorted(found, key=lambda f: f[0]):
        signs = np.sign(rows[[0, 1], np.abs(rows).argmax(1)])
        short = dyadic(rows * signs[:, None], MAP_BITS)
        pick = (name, tuple(linear([*r[1:], r[0]], arity) for r in short))
        if value < 0 and pick not in picks:
            picks.append(pick)
    return picks


def spellings(goal: Goal) -> Iterator[list[Fraction]]:
    """The planted maps' coefficients in every form with the same image: signs, Motzkin's swap."""
    one, two = (probe.row(m, goal.arity) for m in goal.maps)
    orders = [(one, two), (two, one)] if goal.lemma == "motzkin" else [(one, two)]
    for (a, b), s, t in itertools.product(orders, (1, -1), (1, -1)):
        yield [*(s * v for v in a), *(t * v for v in b)]


def near_list(goal: Goal, family: tuple[Fraction, ...], picks: list[Pick]) -> bool:
    """Whether the planted choice is on the list of at most 4,096 that takes, around each of these
    maps, the family's two nearest values for every coefficient."""
    around = [[sorted(family, key=lambda v: abs(v - c))[:2] for m in maps
               for c in probe.row(m, goal.arity)] for name, maps in picks if name == goal.lemma]
    return any(all(v in cell for v, cell in zip(spelled, cells, strict=True))
               for cells in around[:LIST // 4 ** (goal.arity + 1)] for spelled in spellings(goal))


def filled(maps: np.ndarray, pairs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """These maps with one more variable, by every pair of coefficients if that makes no more than
    600,000, and otherwise by some drawn for each."""
    count = ROWS // max(len(maps), 1)
    tried = (np.tile(np.arange(len(pairs)), (len(maps), 1)) if count >= len(pairs)
             else rng.integers(len(pairs), size=(len(maps), count)))
    return np.concatenate([np.repeat(maps, tried.shape[1], 0), pairs[tried.ravel(), :, None]], 2)


def rule_list(goal: Poly, arity: int, family: tuple[Fraction, ...], rng: np.random.Generator
              ) -> tuple[float, list[Pick]]:
    """About how many pairs of independent maps the rule `apply_lemma` offers, up to signs, and
    4,096 of them, or all if there are fewer. Its obligations drop maps one variable at a time.
    Where a step leaves too many, the next one fills a sample of them, and the estimate multiplies
    the survivors per map (Knuth 1975)."""
    exact = {float(v): v for v in family}
    pairs = np.array(list(itertools.product(exact, repeat=2)))
    turn, spots = order(goal, arity), np.array(probes(arity, PROBES), dtype=float)
    coefficients, offered = [float(c) for c in goal.values()], {}
    for name in FORMS:
        maps, length = pairs[:, :, None], float(len(pairs))
        for place, variable in enumerate(turn):
            rows = filled(rng.permutation(maps)[:MAPS], pairs, rng)
            at = np.concatenate([np.where(np.isin(range(arity), free), spots, 0)
                                 for free in ([variable], turn[:place + 1])])
            at = np.hstack([np.ones((len(at), 1)), at])
            ceiling = values(at, list(goal), degree(goal)) @ coefficients
            ceiling += 1e-9 * (1 + np.abs(ceiling))
            shown, maps = at[:, [0, *(1 + v for v in turn[:place + 1])]], rows
            for few in np.array_split(np.arange(len(at)), 8):
                a, b = (maps[:, i] @ shown[few].T for i in (0, 1))
                maps = maps[(lemma_at(name, a, b, 1) <= ceiling[few]).all(1)]
            if place == arity - 1:
                maps = maps[np.linalg.matrix_rank(maps[:, :, 1:]) == 2]
            length *= len(pairs) * len(maps) / max(len(rows), 1)
        offered[name] = length, maps
    total = sum(length for length, _ in offered.values())
    places = [0, *(1 + variable for variable in turn)]
    picks = []
    for name, (length, maps) in offered.items():
        for pair in rng.permutation(maps)[:round(LIST * length / max(total, LIST))]:
            rows = [dict(zip(places, map(exact.get, row), strict=True)) for row in pair]
            picks.append((name, tuple(linear([*(row[1 + i] for i in range(arity)), row[0]], arity)
                                      for row in rows)))
    return total / 4, picks


def squares_over_image(goal: Goal, cone: Cone) -> float:
    """The squares' size beside the image, as a median over the sample."""
    planted = cone.vector(probe.expanded((goal.lemma, goal.maps, goal.factor), goal.arity))
    share = np.maximum(values(cone.points, cone.powers, cone.degree) @ planted, 1e-300)
    ratio = (1 - share) / share
    ranked = np.argsort(ratio)
    return float(np.interp(0.5, np.cumsum(cone.shares[ranked]), ratio[ranked]))


def timed(attack: Callable[[Budget], object], seconds: float) -> dict:
    """How an attack on a goal ended, its time, and what it noted on the way."""
    budget = Budget(seconds)
    try:
        outcome = "proved" if attack(budget) else "gave up"
    except OutOfBudget:
        outcome = "over budget"
    except SolverError:
        outcome = "solver error"
    return {"outcome": outcome, "seconds": round(time.perf_counter() - budget.started, 2),
            "trace": budget.trace}


def digest(goal: Poly) -> str:
    return hashlib.sha256(json.dumps(terms(goal)).encode()).hexdigest()[:16]


def own(name: str, index: int) -> dict:
    """The goal's numbers, the controls, the attacks of this file and the A3 estimates."""
    started = time.perf_counter()
    goal, family = dense_squares.goal(name, index), SETTINGS[name].values
    made, poly, n = time.perf_counter() - started, goal.poly, goal.arity
    plain = solve_gram(scale(poly, 1 / max(map(abs, poly.values()))),
                       monomials(n, degree(poly) // 2), Budget(CAP))
    length, offered = rule_list(poly, n, family, np.random.default_rng(index))
    picks = listed(goal, offered, family, random.Random(f"{name}:{index}"))
    cone = Cone(poly, n)
    prices = priced(cone, cone.solve(poly).dual, picks)
    planted = prices[picks.index((goal.lemma, goal.maps))]
    found: list[Pick] = []

    def by_columns(price: Price, used: list[Pick]) -> dict:
        return timed(lambda budget: columns(poly, n, price, budget, used), CAP)

    row = {"planted_lemma": goal.lemma, "terms": len(poly), "draws": goal.draws,
           "made_seconds": round(made, 2), "digest": digest(poly),
           "margin": goal.margin, "plain_margin": None if plain is None else plain[1],
           "squares_over_image": squares_over_image(goal, cone),
           "planted_rank": int((prices < planted).sum()) + 1,
           "priced_below_zero": int((prices < 0).sum()), "rule_list": length,
           "told": timed(functools.partial(dense_squares.told, goal), TOLD_CAP),
           "multiplier": timed(functools.partial(multiplier, poly, n), CAP),
           "ball": timed(functools.partial(ball, poly, n), CAP),
           "ruled": by_columns(from_list(offered), []),
           "listed": by_columns(from_list(picks), []),
           "found": by_columns(from_dual(np.random.default_rng(index)), found)}
    return {**row, "near_list": near_list(goal, family, found)}


def registered(goal: Poly) -> dict:
    """How the registered baselines do on a goal, and what they ran on."""
    worker, row = Worker(), {"digest": digest(goal), "baseline_machine": platform.machine()}
    for name in BASELINES:
        cap = probe.EARLIER_CAP if name in probe.EARLIER else probe.CAP
        tried = worker.run(name, problem(probe.names(len(next(iter(goal)))), goal), cap)
        failed = tried["note"] or tried["status"]
        row[name] = {"outcome": "proved" if tried["verdict"] == "PROVED" else failed,
                     "seconds": round(tried["seconds"], 2), "trace": tried["trace"]}
    worker.close()
    return row


def baselines(name: str, index: int) -> dict:
    return registered(dense_squares.goal(name, index).poly)


def joined(parts: Iterable[dict]) -> dict:
    """One goal's parts as one row. They must agree where they overlap, and do not if they were run
    at different times and drew different goals."""
    row: dict = {}
    for part in parts:
        if clash := [key for key in part if row.get(key, part[key]) != part[key]]:
            raise ValueError(f"the parts disagree on {clash}")
        row |= part
    return row


PARTS = {"own": own, "baselines": baselines}
CONTROLS = ("told", "listed")
ATTACKS = ("multiplier", "ball", "ruled", "found", *BASELINES)


def summary(rows: list[dict]) -> dict:
    """One setting's rows, in the terms of the plan's rules."""
    def column(key):
        return [row[key] for row in rows if row[key] is not None]

    def proved(row, attack):
        return row[attack]["outcome"] == "proved"

    out = {"goals": len(rows), "most_terms": max(column("terms")),
           "most_draws": max(column("draws")),
           "margin": [min(column("margin")), statistics.median(column("margin")),
                      max(column("margin"))],
           "plain_check_sees_no_gap": len(rows) - sum(m < probe.NOT_SOS
                                                      for m in column("plain_margin")),
           "squares_over_image": statistics.median(column("squares_over_image")),
           "planted_rank": sorted(column("planted_rank")),
           "priced_below_zero": sorted(column("priced_below_zero")),
           "rule_list": sorted(column("rule_list")),
           "near_list": sum(column("near_list")),
           "proved_by_an_attack": sum(any(proved(row, a) for a in ATTACKS) for row in rows)}
    for way in (*CONTROLS, *ATTACKS):
        times = [row[way]["seconds"] for row in rows if proved(row, way)]
        out[way] = {"proved": len(times),
                    "median_seconds": round(statistics.median(times), 2) if times else None,
                    "max_seconds": max(times) if times else None}
    return out


def unit(units: Path, name: str, index: int, part: str) -> Path:
    return units / f"{name.replace(' ', '_')}-{index}-{part}.json"


def take_baselines(path: Path, title: str, units: Path) -> None:
    """Make finished units of the baselines' rows that another machine measured for one try."""
    measured = json.loads(path.read_text())
    for name, goals in measured[title].items():
        for index, row in enumerate(goals):
            unit(units, name, index, "baselines").write_text(
                json.dumps({"baseline_machine": measured["machine"], **row}))


def kept(path: Path, make: Callable[[], dict]) -> dict:
    """A finished unit, made now if its file does not exist yet."""
    if not path.exists():
        path.write_text(json.dumps(make()))
        print(path.stem, path.read_text(), flush=True)
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=Path, required=True, help="where finished units are kept")
    parser.add_argument("--settings", nargs="*", default=list(SETTINGS), choices=SETTINGS)
    parser.add_argument("--parts", nargs="*", default=list(PARTS), choices=PARTS)
    parser.add_argument("--goals", type=int, default=GOALS, help="goals per setting")
    parser.add_argument("--baselines", type=Path, help="the baselines' rows of another machine")
    parser.add_argument("--out", type=Path, help="the record of all these units")
    args = parser.parse_args()
    args.units.mkdir(parents=True, exist_ok=True)
    if args.baselines:
        take_baselines(args.baselines, "try 1", args.units)
    rows: dict[str, list[dict]] = {name: [] for name in args.settings}
    for index, name in itertools.product(range(args.goals), args.settings):
        rows[name].append(joined([kept(unit(args.units, name, index, part),
                                       functools.partial(PARTS[part], name, index))
                                  for part in args.parts]))
    if args.out:
        record = {"machine": platform.machine(), "told_cap_seconds": TOLD_CAP, "cap_seconds": CAP,
                  "baseline_cap_seconds": probe.CAP, "earlier_cap_seconds": probe.EARLIER_CAP,
                  "settings": {name: {**dataclasses.asdict(SETTINGS[name]),
                                      "values": list(map(str, SETTINGS[name].values)),
                                      "summary": summary(rows[name]), "goals": rows[name]}
                               for name in args.settings}}
        args.out.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
