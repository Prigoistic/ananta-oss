"""Freeze what the redesign is scored on: sets K and N, and what a policy solves without learning.

K is S1's 145 gate items. N is what `scored.draw` gives for the first seed, from 0, whose draw
passes these marks. The record keeps every draw.

    apart    no item is a goal of an item that S1 or the benchmark scores, and none follows from
             a Motzkin or Choi-Lam lemma in one step with maps up to height 2, by a search that
             misses no such step.
    blind    at most 5% are solved at RULE_BUDGET checks by a policy that never reads the goal. A
             generous estimate, not a bound: it knows the item's size and which lemmas the item
             may apply, plays the slices likeliest in a sample first and never follows a wrong
             one. For N it knows the very lemma.
    reader   at least 90% are solved there by the depth-first reader, a policy that proposes, in
             random order, only maps that fit the axis, and goes on from its last accepted slice
             after a refused one.

No mark reads a third policy, the independent reader. It draws among the maps that fit the axis,
through the search that scores a model (ananta.sleb.rollout), which starts over from the goal after
a refused step. It says how much of a set a model that reads each axis perfectly would solve.

The first two policies are those of experiments/rls_hard/slice_probe.py, draw for draw, and solve
of K what its record says. That script takes every form as even, which N's are not, and it needs the
baselines' packages, which the CI job that checks the committed records does not install.

    python -m experiments.sleb_v1.freeze --out experiments/sleb_v1/sets.json
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import pairwise, product
from math import inf, prod
from pathlib import Path

from ananta.domains import sos
from ananta.domains.algebra import compose, linear
from ananta.rls.polynomial import Polynomial, polynomial
from ananta.rls.rules import order
from ananta.rls.statement import Statement, digest, statement
from ananta.sleb import data, scored
from ananta.sleb.actions import Use
from ananta.sleb.library import Library
from ananta.sleb.rollout import solve_in_steps
from ananta.sleb.steps import Fill, Open, Walk
from ananta.sleb.tokens import encode_action

from . import admit

BUDGETS = (4, scored.RULE_BUDGET, 16, 64)
BLIND_SHARE = 0.05
READER_SHARE = 0.90
BLIND_DRAWS = 30_000
READER_RUNS = 10
INDEPENDENT_RUNS = 20
COEFFICIENTS = range(-2, 3)
POINT = tuple(random.Random(place).getrandbits(64) for place in range(3))
W6 = sos.Base.from_gram({(0, 0, 6): Fraction(1)}, [(1, 0, 3), (0, 1, 3), (0, 0, 4)],
                        [[Fraction(i == j) for j in range(3)] for i in range(3)])


def value(poly: Polynomial, at) -> int | Fraction:
    """The polynomial at an integer point. At POINT the value stands for the polynomial: equal ones
    always agree there, so a search by values misses no match, and two that differ agree with a
    chance below 2^-60."""
    total = 0
    for power, coefficient in poly.items():
        total += coefficient * prod(x ** e for x, e in zip(at, power, strict=True))
    return total


def moved(at, column, x: int) -> list[int]:
    """Every map's value once a variable worth `x` comes in with its coefficients `column`."""
    return [a + c * x for a, c in zip(at, column, strict=True)]


def shown(claim: Statement) -> tuple[list, list]:
    """What the goal shows as its variables are filled in, as values at POINT: on each variable's
    own axis, and on the face of the variables filled so far."""
    arity = len(claim.variables)
    turn = order(claim.target, arity)

    def on(filled) -> int | Fraction:
        """The goal with these variables at POINT, in this order, and every other at zero."""
        places = {i: POINT[place] for place, i in enumerate(filled)}
        return value(claim.target, [places.get(i, 0) for i in range(arity)])

    return [on([i]) for i in turn], [on(turn[:filled]) for filled in range(1, arity + 1)]


class Opened:
    """A polynomial f with integer coefficients that a step subtracts through maps, and
    `openings`: every first slice of the maps, their constants and one column of coefficients, by
    what f shows on that variable's axis. Slices that differ only by signs that leave f as it is
    are one proposal, and it holds one of them."""

    def __init__(self, poly: Polynomial):
        self.poly = {power: int(coefficient) for power, coefficient in poly.items()}
        self.size = len(next(iter(poly)))
        turns = [signs for signs in product((1, -1), repeat=self.size)
                 if all(prod(s ** e for s, e in zip(signs, power, strict=True)) == 1
                        for power in poly)]
        self.openings = defaultdict(list)
        for drawn in product(COEFFICIENTS, repeat=2 * self.size):
            constants, column = drawn[::2], drawn[1::2]
            pairs = list(zip(column, constants, strict=True))
            if pairs == max([(s * a, s * b) for s, (a, b) in zip(signs, pairs, strict=True)]
                            for signs in turns):
                at = value(self.poly, moved(constants, column, POINT[0]))
                self.openings[at].append((constants, column))


def affine(form: Polynomial) -> Opened:
    """What the affine lemma of a form f(u, v, w) subtracts: f(a, b, 1)."""
    return Opened(sos.dehomogenized(form))


def checks(axes: list, faces: list, lemmas: list[Opened], rng: random.Random) -> int | None:
    """The checks the depth-first reader spends on a goal with these slices. It proposes in random
    order the maps up to height 2 that fit the axis it is shown, and follows one that fits the
    face too to its end before it tries the next. None when no such maps into any of `lemmas` give
    the goal: it has tried them all."""
    spent = 0

    def fill(filled: int, lemma: Opened, constants, at) -> bool:
        nonlocal spent
        if filled == len(axes):
            return True
        fit = [column for column in product(COEFFICIENTS, repeat=lemma.size)
               if value(lemma.poly, moved(constants, column, POINT[0])) == axes[filled]]
        for column in rng.sample(fit, len(fit)):
            spent += 1
            after = moved(at, column, POINT[filled])
            if (value(lemma.poly, after) == faces[filled]
                    and fill(filled + 1, lemma, constants, after)):
                return True
        return False

    starts = [(lemma, *opening) for lemma in lemmas for opening in lemma.openings.get(axes[0], ())]
    for lemma, constants, column in rng.sample(starts, len(starts)):
        spent += 1
        if fill(1, lemma, constants, moved(constants, column, POINT[0])):
            return spent
    return None


def depth_first_reader(cases: list[tuple[sos.Item, list[Opened]]]) -> dict[str, float]:
    """How many of the items the depth-first reader solves within each budget, on average over
    READER_RUNS. Each item comes with the lemmas its library shows."""
    rng, spent = random.Random(0), []
    for item, lemmas in cases:
        slices = shown(statement(item.problem))
        spent += [checks(*slices, lemmas, rng) for _ in range(READER_RUNS)]
    return {str(budget): round(sum(cost <= budget for cost in spent) / READER_RUNS, 1)
            for budget in BUDGETS}


def line(arity: int, variable: int, slope: int, constant: int = 0) -> Polynomial:
    return linear([*(slope * (place == variable) for place in range(arity)), constant], arity)


@cache
def opened(terms: tuple) -> Opened:
    return Opened(dict(terms))


class Independent:
    """A proposer of small steps for one walk. Every sample is drawn anew and uniformly from the
    steps up to height 2 that fit the axis shown, and adds nothing where none fits."""

    def __init__(self, walk: Walk, rng: random.Random):
        self.walk, self.rng = walk, rng
        self.arity, self.axes = len(walk.order), shown(walk.claim)[0]
        self.first = [(slot, lemma, constants, column)
                      for slot, entry in enumerate(walk.library.entries) if entry.base is None
                      for lemma in [opened(tuple(entry.target.items()))]
                      for constants, column in lemma.openings.get(self.axes[0], ())]
        self.opens = [encode_action(Open(Use(slot, tuple(
            line(self.arity, walk.order[0], slope, constant)
            for slope, constant in zip(column, constants, strict=True)))), self.arity)
            for slot, _, constants, column in self.first]

    def fits(self, start: list[str], filled: int) -> list[list[str]]:
        """The next fills for a transcript that opened with `start`."""
        _, lemma, constants, _ = self.first[self.opens.index(start)]
        columns = [column for column in product(COEFFICIENTS, repeat=lemma.size)
                   if value(lemma.poly, moved(constants, column, POINT[0])) == self.axes[filled]]
        return [encode_action(Fill(tuple(line(self.arity, self.walk.order[filled], slope)
                                         for slope in column)), self.arity)
                for column in columns or [(0,) * lemma.size]]

    def __call__(self, state: list[str], count: int) -> list[list[str]]:
        filled = state.count("[OBL]") - 1
        steps = self.opens
        if filled:
            at = state.index("open")
            steps = self.fits(state[at:state.index("[END]", at) + 1], filled)
        return [self.rng.choice(steps) for _ in range(count)]


def independent_reader(cases: list[tuple[sos.Item, Library]]) -> float:
    """How many of the cases the independent reader solves at RULE_BUDGET, on average over
    INDEPENDENT_RUNS."""
    walks = [Walk(statement(item.problem), library) for item, library in cases]
    solves = sum(solve_in_steps(Independent(walk, random.Random(run)), walk, scored.RULE_BUDGET,
                                visible=True).solved
                 for walk in walks for run in range(INDEPENDENT_RUNS))
    return round(solves / INDEPENDENT_RUNS, 1)


@cache
def drawn_maps(arity: int, forms: int) -> list[tuple[int, tuple, list[tuple]]]:
    """What BLIND_DRAWS draws of the A.affine generator give at height 2, less those it rejects:
    which of `forms` equally likely forms, the maps' constants, and each variable's column. The
    maps do not depend on the form they go into, so all are drawn with the quickest one, w^6."""
    rng = random.Random(f"slice_probe.blind:{arity}")
    knobs = [{"base": which, "vars": arity, "height": 2, "support": 2} for which in range(forms)]
    bases = dict.fromkeys(range(forms), W6)
    powers = [tuple(int(i == j) for j in range(arity)) for i in range(arity)]
    found = []
    for _ in range(BLIND_DRAWS):
        drawn = rng.choice(knobs)
        try:
            _, evidence, _ = sos.build("A.affine", rng, drawn, bases)
        except sos.Reject:
            continue
        maps = [polynomial(terms, arity) for terms in evidence["tree"]["map"].values()]
        constants, *columns = [tuple(int(m.get(power, 0)) for m in maps)
                               for power in [(0,) * arity, *powers]]
        found.append((drawn["base"], constants, columns))
    return found


def blind(items: list[sos.Item], forms: list[Polynomial]) -> list[float]:
    """The checks each of `items`, all of one size, costs a policy that does not read its goal. It
    knows the size and that the lemma is one of `forms`, and plays each next slice in the order of
    its frequency in `drawn_maps` after the slices already found."""
    (arity,) = {item.knobs["vars"] for item in items}
    flat = [affine(form).poly for form in forms]

    @cache
    def terms(which: int, constants, column) -> int:
        """How many terms the goal keeps on the axis of a variable with this column."""
        lines = [linear(pair, 1) for pair in zip(column, constants, strict=True)]
        return len(compose(flat[which], lines, 1))

    seen: dict = defaultdict(Counter)
    for which, constants, columns in drawn_maps(arity, len(forms)):
        at, faces = constants, [None]
        turn = sorted(columns, key=lambda column: -terms(which, constants, column))
        for place, column in enumerate(turn):
            at = moved(at, column, POINT[place])
            faces.append(value(flat[which], at))
        for before, after in pairwise(faces):
            seen[before][after] += 1
    ranks = {before: {after: rank for rank, (after, _) in enumerate(counts.most_common(), 1)}
             for before, counts in seen.items()}
    return [sum(ranks.get(before, {}).get(after, inf) for before, after in
                pairwise([None, *shown(statement(item.problem))[1]])) for item in items]


def within(costs: list[float]) -> dict[str, int]:
    return {str(budget): sum(cost <= budget for cost in costs) for budget in BUDGETS}


@cache
def named() -> list[Opened]:
    """Everything that one step with a Motzkin or a Choi-Lam lemma can subtract: f(u, v, w), which
    at w = 1 is also the affine lemma's f(a, b, 1), and (u^2 + v^2 + w^2) f(u, v, w)."""
    return [Opened(poly) for name in sos.TRAIN_FORMS
            for poly in (sos.FORMS[name], statement(sos.BASES[name].multiplied.statement).target)]


def follows(problem: dict) -> bool:
    """Whether one step with a named lemma and maps up to height 2 proves the problem."""
    return checks(*shown(statement(problem)), named(), random.Random(0)) is not None


def by_size(items: list[sos.Item]) -> list[list[sos.Item]]:
    return [[item for item in items if item.knobs["vars"] == arity]
            for arity in sorted({item.knobs["vars"] for item in items})]


def passes(draw: dict, items: int) -> bool:
    """Whether a draw of N with this many items has all three marks."""
    at = str(scored.RULE_BUDGET)
    return (draw["scored_elsewhere"] == draw["one_named_step"] == 0
            and draw["blind"][at] <= BLIND_SHARE * items
            and draw["depth_first_reader"][at] >= READER_SHARE * items)


def judged(seed: int, elsewhere: frozenset[str]) -> dict:
    """What the record says of the draw of N by `seed`, where `elsewhere` holds every goal of the
    items scored outside N."""
    drawn = scored.draw(seed)
    items = [item for _, mine in drawn for item in mine]
    trained = [affine(sos.FORMS[name]) for name in sos.TRAIN_FORMS]
    result = {
        "seed": seed,
        "lemmas": [data.goal_key(base.form) for base, _ in drawn],
        "scored_elsewhere": sum(data.problem_key(item.problem) in elsewhere for item in items),
        "one_named_step": sum(follows(item.problem) for item in items),
        "blind": within([cost for base, mine in drawn for group in by_size(mine)
                         for cost in blind(group, [base.form])]),
        "depth_first_reader": depth_first_reader([(item, [*trained, affine(base.form)])
                                                  for base, mine in drawn for item in mine])}
    return {**result, "accepted": passes(result, len(items))}


def tried(elsewhere: frozenset[str]) -> list[dict]:
    """Every draw of N from seed 0 to the first that passes."""
    found: list[dict] = []
    while not found or not found[-1]["accepted"]:
        found.append(judged(len(found), elsewhere))
    return found


def solved(gate: list[sos.Item]) -> dict:
    """What the blind policy and the depth-first reader solve of K, whose items may apply Motzkin
    or Choi-Lam and whose library shows Robinson too."""
    trained = [sos.FORMS[name] for name in sos.TRAIN_FORMS]
    every = [affine(form) for form in sos.FORMS.values()]
    return {"blind": within([cost for group in by_size(gate) for cost in blind(group, trained)]),
            "depth_first_reader": depth_first_reader([(item, every) for item in gate])}


def frozen(items: list[sos.Item]) -> dict:
    """The items' ids, each with the key of its problem, and the digest of them all."""
    keys = {item.id: data.problem_key(item.problem) for item in items}
    return {"digest": digest(keys), "items": keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    validation = scored.validation_items()
    gate = [item for item, _ in scored.known(validation)]
    draws_of_n = tried(scored.other_goals(validation))
    seed = draws_of_n[-1]["seed"]
    new = [item for _, items in scored.draw(seed) for item in items]
    record = {"known": {**solved(gate),
                        "independent_reader": independent_reader(scored.known(validation)),
                        **frozen(gate)},
              "draws": draws_of_n,
              "new": {"seed": seed,
                      "independent_reader": independent_reader(scored.new(admit.view())),
                      **frozen(new)}}
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"N is the draw of seed {seed}")


if __name__ == "__main__":
    main()
