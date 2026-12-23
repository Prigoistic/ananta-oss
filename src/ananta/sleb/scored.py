"""The problems that are scored, which no training example may state.

Evaluation items are the committed benchmark's, and only S3 scores them. Validation items are
held-in items of fresh seeds. The S1 stop rule reads the validation items that `gated` picks, at
the largest of `BUDGETS`, against `THRESHOLD`.
"""

from functools import cache

from ananta.domains import sos

from . import data

EVALUATION_SEEDS = (0, 1, 2)
EVALUATION_PER_FAMILY = 8
VALIDATION_SEEDS = tuple(range(2000, 2008))
VALIDATION_PER_FAMILY = 100
BUDGETS = (1, 4, 16, 64)
THRESHOLD = 0.10


@cache
def evaluation_keys() -> frozenset[str]:
    """The problems of the committed benchmark items, in every family."""
    return frozenset(data.problem_key(item.problem) for seed in EVALUATION_SEEDS
                     for item in sos.generate(seed, EVALUATION_PER_FAMILY))


def validation_items(seeds: tuple[int, ...] = VALIDATION_SEEDS,
                     per_family: int = VALIDATION_PER_FAMILY) -> dict[str, list[sos.Item]]:
    """Held-in items by family: the train split of `seeds`, one item per problem and none that
    states an evaluation problem. The defaults are the registered S1 validation set."""
    seen = set(evaluation_keys())
    items: dict[str, list[sos.Item]] = {family: [] for family in data.FAMILIES}
    for seed in seeds:
        for item in sos.split(sos.generate(seed, per_family, data.FAMILIES))["train"]:
            key = data.problem_key(item.problem)
            if key not in seen:
                seen.add(key)
                items[item.family].append(item)
    return items


def gated(item: sos.Item) -> bool:
    """Whether the stop rule reads this item. Height-1 maps are few enough to guess without
    reading the goal (`control`), so they show nothing."""
    return item.family == "A.affine" and item.knobs["height"] == 2


def size(knobs: dict) -> str:
    """The name of an item's size: its variable count and its height, whichever it has."""
    return ", ".join(f"{name} {knobs[name]}" for name in ("vars", "height") if name in knobs)
