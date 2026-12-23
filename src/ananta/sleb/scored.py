"""The items that are scored, whose goals no training example may show.

Evaluation items are the committed benchmark's, and only S3 scores them. Validation items are
held-in items of fresh seeds. The S1 stop rule reads the validation items that `gated` picks, at
the largest of `BUDGETS`, against `THRESHOLD`.
"""

import itertools
from functools import cache

from ananta.domains import sos
from ananta.rls.statement import statement

from . import data, imitation
from .actions import replay
from .library import standard

EVALUATION_SEEDS = (0, 1, 2)
EVALUATION_PER_FAMILY = 8
VALIDATION_SEEDS = tuple(range(2000, 2024))
VALIDATION_PER_FAMILY = 100
BUDGETS = (1, 4, 16, 64)
THRESHOLD = 0.10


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


def withheld(validation: dict[str, list[sos.Item]]) -> frozenset[str]:
    """What training may not show: every goal of every scored item, the benchmark's and
    `validation`'s. A later state of a training item is a problem of its own, and it was often
    a scored one: the image that a product or a sum leaves is an A.affine problem."""
    scored_items = [*evaluation_items(), *(item for items in validation.values() for item in items)]
    return frozenset().union(*map(goals, scored_items))


def gated(item: sos.Item) -> bool:
    """Whether the stop rule reads this item. Height-1 maps are few enough to guess without
    reading the goal (`control`), so they show nothing."""
    return item.family == "A.affine" and item.knobs["height"] == 2


def size(knobs: dict) -> str:
    """The name of an item's size: its variable count and its height, whichever it has."""
    return ", ".join(f"{name} {knobs[name]}" for name in ("vars", "height") if name in knobs)
