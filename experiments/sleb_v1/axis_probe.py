"""What one axis of a goal tells about its lemma, before anything trains on that question.

    python -m experiments.sleb_v1.axis_probe --out experiments/sleb_v1/axis_probe.json

A question shows the goal on the first axis that a step fills. A lemma fits the axis when some
first slice of its maps, up to height 2, gives exactly that polynomial. Enumeration answers this
in full, so the record holds what a policy could reach and what it gets when it reads only part of
the question: no axis, no lemma, or one coefficient of the axis. A lemma that fits the axis counts
as named rightly, whether or not the item was made from it. Ties count as their average. Set U is
N's items with two more of N's new lemmas as the other choices: beside Motzkin's and Choi-Lam's,
a policy that knows only those two finds the new lemma by elimination.

Needs the baselines extra: pip install -e '.[baselines]'.
"""

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from ananta.baselines.slices import values
from ananta.rls.statement import statement
from ananta.sleb import scored, tokens
from ananta.sleb.library import Library
from ananta.sleb.steps import Walk

from . import admit

# A slice is (a's coefficient, a's constant, b's coefficient, b's constant).
SLICES = np.array(list(itertools.product(range(-2, 3), repeat=4)))
# Both sides have degree 6 at most, so seven points tell any two of them apart.
POINTS = np.arange(-3, 4)
IMAGES = np.stack([np.outer(SLICES[:, 0], POINTS) + SLICES[:, 1:2],
                   np.outer(SLICES[:, 2], POINTS) + SLICES[:, 3:4]], axis=-1)

# The powers of t in an axis polynomial from its values at POINTS.
POWERS = np.linalg.inv(np.vander(POINTS, increasing=True)).T
# A square in a synthetic lemma: two cubic monomials in a and b, and their coefficients. Turning
# both signs changes nothing, so the first is positive. See ananta.sleb.synthetic.
CUBICS = [(i, j) for i in range(4) for j in range(4 - i)]
BINOMIALS = [{one: c, other: d} for one, other in itertools.combinations(CUBICS, 2)
             for c in (1, 2) for d in (-2, -1, 1, 2)]


def degree(poly) -> int:
    return max(map(sum, poly))


def unseen() -> list[tuple]:
    """Set U: every item of N with its own lemma and the two other new ones nearest in degree,
    the draw deciding between equals, in random order."""
    drawn = scored.draw()
    rng = random.Random("ananta.sleb_v1.axis_probe.unseen")
    cases = []
    for base, items in drawn:
        others = [other for other, _ in drawn if other is not base]
        for item in items:
            rng.shuffle(others)
            near = sorted(others, key=lambda other: abs(
                degree(statement(other.affine.statement).target)
                - degree(statement(base.affine.statement).target)))[:2]
            shown = [base, *near]
            rng.shuffle(shown)
            cases.append((item, Library.from_bases(shown)))
    return cases


def question(item, library) -> tuple:
    """The lemmas to choose from, the place of the right one, and what the axis shows."""
    lemmas = [entry for entry in library.entries if entry.base is None]
    right = [entry.id for entry in lemmas].index(item.evidence["tree"]["id"])
    return lemmas, right, Walk(statement(item.problem), library).shown(0)


def on_axis(shown) -> np.ndarray:
    """What the axis shows, as values at POINTS."""
    (variable,) = shown.free
    return values({(power[variable],): value for power, value in shown.shown.items()},
                  POINTS[:, None])


def fitting(lemma, shown) -> np.ndarray:
    """Which SLICES of the lemma's maps give what the axis shows."""
    return (values(lemma.target, IMAGES) == on_axis(shown)).all(axis=1)


def named_by(powers, lemmas, shown) -> float:
    """The chance to name a lemma that fits for a policy that reads only the axis's coefficients
    of these `powers` of its variable, and picks the lemma with the most slices that give them."""
    goal = np.rint(on_axis(shown) @ POWERS)[powers]
    counts = np.array([(np.rint(values(lemma.target, IMAGES) @ POWERS)[:, powers] == goal)
                       .all(axis=1).sum() for lemma in lemmas])
    picked = [lemma for lemma, count in zip(lemmas, counts, strict=True) if count == counts.max()]
    return sum(fitting(lemma, shown).any() for lemma in picked) / len(picked)


def met_without_lemma(cases) -> float:
    """How many axes a policy meets that never reads the lemma: it plays the slice that the axis
    makes likeliest when lemmas are drawn as training draws synthetic ones, two or three squares
    of BINOMIALS. It leaves out that a draw without all three variables is drawn again."""
    asked = [question(item, library) for item, library in cases]
    fits = np.array([fitting(lemmas[right], shown) for lemmas, right, shown in asked])
    weights = np.random.default_rng(0).integers(1, 2**62, len(POINTS))
    goals = np.array([on_axis(shown) for *_, shown in asked]) @ weights
    squares = np.stack([values(binomial, IMAGES) ** 2 @ weights for binomial in BINOMIALS])
    chance = np.zeros(fits.shape)
    for at in range(len(SLICES)):
        if not SLICES[at, [0, 2]].any():
            continue
        one, ones = np.unique(squares[:, at], return_counts=True)
        two, place = np.unique(one[:, None] + one, return_inverse=True)
        twos = np.bincount(place.ravel(), weights=np.outer(ones, ones).ravel())

        def pairs(sums, two=two, twos=twos):
            found = np.minimum(np.searchsorted(two, sums), len(two) - 1)
            return np.where(two[found] == sums, twos[found], 0)

        chance[:, at] = (pairs(goals) / len(BINOMIALS) ** 2
                         + pairs(goals[:, None] - one) @ ones / len(BINOMIALS) ** 3)
    likeliest = chance >= chance.max(axis=1, keepdims=True) * (1 - 1e-9)
    return round(float(((fits & likeliest).sum(axis=1) / likeliest.sum(axis=1)).sum()), 1)


def study(cases) -> dict:
    fits, by_degree, slices = Counter(), 0.0, 0
    partly: Counter = Counter()
    met: dict[str, np.ndarray] = {}
    length: Counter = Counter()
    for item, library in cases:
        lemmas, right, shown = question(item, library)
        ways = [fitting(lemma, shown) for lemma in lemmas]
        count = sum(way.any() for way in ways)
        if not ways[right].any():
            raise RuntimeError(f"the lemma of {item.id} does not fit its own goal")
        fits[count] += 1
        for name, powers in (("constant", [0]), ("t^6", [6]), ("both", [0, 6])):
            partly[name] += named_by(powers, lemmas, shown)
        slices += int(ways[right].sum())
        own = lemmas[right]
        met[own.id] = met.get(own.id, 0) + ways[right].astype(int)
        goal = statement(item.problem)
        size = degree(goal.target)
        by_degree += 1 / sum(degree(lemma.target) == size for lemma in lemmas)
        arity = len(goal.variables)
        axis = len(tokens.encode_obligation(shown, arity, True))
        texts = [3 + len(tokens.encode_poly(lemma.target, lemma.variables)) + 1
                 for lemma in lemmas]
        length["arm T's first state"] += axis + len(
            tokens.encode_problem(library, goal.target, arity))
        length["one lemma and the axis"] += 1 + texts[right] + axis
        length["three lemmas and the axis"] += 1 + sum(texts) + axis
    size = len(cases)
    return {"items": size,
            "items_by_lemmas_that_fit": {str(k): v for k, v in sorted(fits.items())},
            "lemma_named_by_degree_alone": round(by_degree / size, 3),
            "lemma_named_by_coefficients": {name: round(total / size, 3)
                                            for name, total in partly.items()},
            "slices_that_fit_mean": round(slices / size, 2),
            "axis_met_by_best_fixed_slice_per_lemma": int(sum(way.max() for way in met.values())),
            "mean_tokens": {name: round(total / size) for name, total in length.items()}}


def record() -> dict:
    known = scored.known(scored.validation_items())
    return {"slices": len(SLICES), "K": study(known), "N": study(scored.new(admit.view())),
            "U": study(unseen()) | {"axis_met_without_lemma": met_without_lemma(unseen())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(record(), indent=1) + "\n")


if __name__ == "__main__":
    main()
