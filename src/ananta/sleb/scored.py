"""The items that are scored, whose goals no training example may show.

Evaluation items are the committed benchmark's, and only S3 scores them. Validation items are
held-in items of fresh seeds. The S1 stop rule reads the validation items that `gated` picks, at
the largest of `BUDGETS`, against `THRESHOLD`.

The redesign (docs/design/2026-12-27-phase3-redesign.md, sections 6 and 7) reads two sets at
RULE_BUDGET checks. `known` is K, the gate once more: rule G1 asks for KNOWN_PASS of its 145 items.
`new` is N, items of eight lemmas that training may never show (`banned`): rule G2 asks for
NEW_PASS of its 144. Rule G3 asks that `gain`'s interval on both together lie above zero, and that
the difference be positive in every seed.
"""

import itertools
import random
from collections.abc import Mapping, Sequence
from functools import cache

from ananta.domains import sos
from ananta.rls import VERSION, check_request
from ananta.rls.ontology import View
from ananta.rls.statement import statement

from . import data, imitation, synthetic
from .actions import replay
from .library import Library, standard

EVALUATION_SEEDS = (0, 1, 2)
EVALUATION_PER_FAMILY = 8
VALIDATION_SEEDS = tuple(range(2000, 2024))
VALIDATION_PER_FAMILY = 100
BUDGETS = (1, 4, 16, 64)
THRESHOLD = 0.10
RULE_BUDGET = 8
RUN_TOKENS = 30_000_000
KNOWN_PASS = 73
NEW_PASS = 36
NEW_SEED = 0
RESAMPLES = 10_000


@cache
def evaluation_items() -> tuple[sos.Item, ...]:
    """The committed benchmark items, in every family."""
    return tuple(item for seed in EVALUATION_SEEDS
                 for item in sos.generate(seed, EVALUATION_PER_FAMILY))


@cache
def evaluation_keys() -> frozenset[str]:
    """The problems of the committed benchmark items."""
    return frozenset(data.problem_key(item.problem) for item in evaluation_items())


def reserved(key: str) -> bool:
    """Whether validation may score the goal with this key: true for half of all goals, by their
    hash. The named lemmas have few goals of the trained sizes, so without a half kept free the
    scored items would leave training almost none of them."""
    return int(key[0], 16) < 8


def validation_items(seeds: tuple[int, ...] = VALIDATION_SEEDS,
                     per_family: int = VALIDATION_PER_FAMILY) -> dict[str, list[sos.Item]]:
    """Held-in items by family: the train split of `seeds`, one item per problem, none that
    states an evaluation problem, and only items whose every goal is `reserved`. The defaults
    are the registered S1 validation set."""
    seen = set(evaluation_keys())
    items: dict[str, list[sos.Item]] = {family: [] for family in data.FAMILIES}
    for seed in seeds:
        for item in sos.split(sos.generate(seed, per_family, data.FAMILIES))["train"]:
            key = data.problem_key(item.problem)
            if key not in seen and reserved(key) and all(map(reserved, goals(item))):
                seen.add(key)
                items[item.family].append(item)
    return items


def goals(item: sos.Item) -> frozenset[str]:
    """The key of every goal on the way through `item`'s certificate: its problem and, where the
    action language reaches its family, what each step but the last leaves. The parts of a sum
    may be used in any order, so a sum has what is left after each choice of them."""
    claim = statement(item.problem)
    keys = {data.goal_key(claim.target)}
    if item.family in imitation.FAMILIES:
        library = standard()
        path = imitation.path(item.evidence["tree"], len(claim.variables), library)
        orders = itertools.permutations(path) if item.family == "B.sum" else [path]
        keys.update(data.goal_key(step.rest) for order in orders
                    for step in replay(claim, order[:-1], library))
    return frozenset(keys)


def other_goals(validation: dict[str, list[sos.Item]]) -> frozenset[str]:
    """Every goal of every scored item outside N: the benchmark's and `validation`'s."""
    scored_items = [*evaluation_items(), *(item for items in validation.values() for item in items)]
    return frozenset().union(*map(goals, scored_items))


def withheld(validation: dict[str, list[sos.Item]]) -> frozenset[str]:
    """What training may not show: every goal of every scored item. A later state of a training
    item is a problem of its own, and it was often a scored one: the image that a product or a sum
    leaves is an A.affine problem. An item of N is one step, so its problem is its only goal."""
    return other_goals(validation) | {data.problem_key(item.problem)
                                      for _, items in draw() for item in items}


def gated(item: sos.Item) -> bool:
    """Whether the stop rule reads this item. Height-1 maps are few enough to guess without
    reading the goal (`control`), so they show nothing."""
    return item.family == "A.affine" and item.knobs["height"] == 2


def known(validation: dict[str, list[sos.Item]]) -> list[tuple[sos.Item, Library]]:
    """Set K, each item with the library it is scored with: the gate items of `validation`, with
    every standing lemma. The registered validation set has 145."""
    library = standard()
    return [(item, library) for item in validation["A.affine"] if gated(item)]


def draw(seed: int = NEW_SEED) -> list[tuple[sos.Base, list[sos.Item]]]:
    """Set N as `seed` draws it: eight synthetic lemmas, each with nine A.affine items of two
    variables and nine of three, at height 2. K is A.affine at height 2 too, so the sets differ
    in their lemmas alone. No lemma is an earlier one with its variables renamed, and no two items
    state one problem. No lemma is a named form: a synthetic form is a sum of squares, and Motzkin,
    Choi-Lam and Robinson are not."""
    rng = random.Random(f"ananta.sleb.scored.new:{seed}")
    forms: set[str] = set()
    problems: set[str] = set()
    drawn: list[tuple[sos.Base, list[sos.Item]]] = []
    while len(drawn) < 8:
        base = synthetic.base(rng)
        if data.goal_key(base.form) in forms:
            continue
        forms.add(data.goal_key(base.form))
        name, items = f"new{len(drawn)}", []
        for arity in (2, 3):
            knobs = {"base": name, "vars": arity, "height": 2, "support": 2}
            wanted = len(items) + 9
            while len(items) < wanted:
                try:
                    problem, evidence, expect = sos.build("A.affine", rng, knobs, {name: base})
                except sos.Reject:
                    continue
                key = data.problem_key(problem)
                if key not in problems:
                    problems.add(key)
                    items.append(sos.Item("A", "A.affine", knobs, problem, evidence, expect))
        drawn.append((base, items))
    return drawn


def new(view: View) -> list[tuple[sos.Item, Library]]:
    """Set N, each item with the library it is scored with: of the lemmas in `view`, Motzkin's,
    Choi-Lam's and the item's own. The view is the caller's, so no code that trains opens the log
    that holds the new lemmas."""
    found = []
    for base, items in draw():
        pairs = [*(sos.BASES[name] for name in sos.TRAIN_FORMS), base]
        shown = {view.theorem(lemma.id) for pair in pairs
                 for lemma in (pair.multiplied, pair.affine)}
        library = Library.from_view(view.without(
            record.id for record in view.records() if record.id not in shown))
        found += [(item, library) for item in items]
    return found


def unseen() -> list[tuple[sos.Item, Library]]:
    """Set U of the lemma matching plan: every item of N with its own lemma and the two other new
    ones nearest in degree, the draw deciding between equals, in random order. Beside Motzkin's
    and Choi-Lam's, a policy that knows only those two finds the new lemma by elimination."""
    drawn = draw()
    rng = random.Random("ananta.sleb_v1.axis_probe.unseen")
    cases = []
    for base, items in drawn:
        others = [other for other, _ in drawn if other is not base]
        for item in items:
            rng.shuffle(others)
            near = sorted(others, key=lambda other: abs(_degree(other) - _degree(base)))[:2]
            shown = [base, *near]
            rng.shuffle(shown)
            cases.append((item, Library.from_bases(shown)))
    return cases


def _degree(base: sos.Base) -> int:
    return max(map(sum, statement(base.affine.statement).target))


def banned() -> frozenset[str]:
    """The lemmas that training may not show: the `goal_key` of each new lemma's form f(u, v, w),
    which the form keeps whatever its variables are called and whatever their signs."""
    return frozenset(data.goal_key(base.form) for base, _ in draw())


def gain(typed: Sequence[Mapping[str, bool]], hidden: Sequence[Mapping[str, bool]]
         ) -> tuple[float, float]:
    """Rule G3's interval: the 95% paired-bootstrap interval of the share of items that `typed`
    solves less the share that `hidden` solves. Each arm gives one run per seed, in one order of
    seeds, and a run says of every item, by its id, whether it was solved. Items are resampled, and
    all runs of an item stay together. The same runs always give the same interval."""
    runs = list(zip(typed, hidden, strict=True))
    items = sorted(typed[0])
    if any(run.keys() != typed[0].keys() for pair in runs for run in pair):
        raise ValueError("every run must score the same items")
    gains = [sum(one[item] - other[item] for one, other in runs) for item in items]
    rng = random.Random("ananta.sleb.scored.gain")
    totals = sorted(sum(rng.choices(gains, k=len(gains))) for _ in range(RESAMPLES))
    outside = RESAMPLES // 40
    most = len(runs) * len(items)
    return totals[outside] / most, totals[-1 - outside] / most


def solved(cases: Sequence[tuple[sos.Item, Library]], proofs: Mapping[str, dict | None]
           ) -> dict[str, bool]:
    """Which cases a run solved, by item id: those whose proof tree the kernel proves from the
    item's own problem and library. A tree that it refuses raises ValueError. `proofs` must hold
    every item, with None for one that was not solved."""
    found = {}
    if proofs.keys() != {item.id for item, _ in cases}:
        raise ValueError("a run must score every item of the set and no other")
    for item, library in cases:
        tree = proofs[item.id]
        if tree is not None:
            result = check_request({"version": VERSION, "problem": item.problem, "evidence": {
                "kind": "proof", "lemmas": library.records(range(len(library.entries))),
                "tree": tree}})
            if result["verdict"] != "PROVED":
                raise ValueError(f"the kernel refuses the proof of {item.id}: {result}")
        found[item.id] = tree is not None
    return found


def verdict(typed: Sequence[Mapping[str, Mapping[str, bool]]],
            hidden: Sequence[Mapping[str, Mapping[str, bool]]]) -> dict:
    """Rules G1 to G3 from the runs of arms T and H, in one order of seeds from seed 0. A run says
    of the sets "K" and "N" which items it solved. G1 and G2 read T's seed 0. G3 is None until
    there are three seeds of each arm, or when G1 or G2 fails, since it is then not read."""
    first = {name: sum(typed[0][name].values()) for name in ("K", "N")}
    g1, g2 = first["K"] >= KNOWN_PASS, first["N"] >= NEW_PASS
    record = {"G1": {"solved": first["K"], "of": len(typed[0]["K"]), "needs": KNOWN_PASS,
                     "passes": g1},
              "G2": {"solved": first["N"], "of": len(typed[0]["N"]), "needs": NEW_PASS,
                     "passes": g2},
              "G3": None}
    if g1 and g2 and len(typed) == len(hidden) == 3:
        ours, theirs = ([{**run["K"], **run["N"]} for run in arm] for arm in (typed, hidden))
        low, high = gain(ours, theirs)
        by_seed = [sum(one.values()) - sum(other.values())
                   for one, other in zip(ours, theirs, strict=True)]
        record["G3"] = {"interval": [low, high], "more_solved_by_seed": by_seed,
                        "passes": low > 0 and min(by_seed) > 0}
    return record


def size(knobs: dict) -> str:
    """The name of an item's size: its variable count and its height, whichever it has."""
    return ", ".join(f"{name} {knobs[name]}" for name in ("vars", "height") if name in knobs)
