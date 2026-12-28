"""The ontology's typed rules, and the obligations a rule sets while a lemma's maps are filled in.

Applying a lemma through maps m to a goal p subtracts f(m) and leaves the residual r = p - f(m),
which must be nonnegative everywhere. For `apply_lemma`, f is the lemma's polynomial. For
`apply_multiplied_lemma` the lemma is s * f for a sum of squares s, which the step cancels.

The maps are filled one variable at a time: the constants and the first variable's terms, then
each next variable's. Where the variables still to fill are zero, their terms vanish and r is
already exact, so it can be judged before the maps are complete.

Obligations only prune, and never prove: a `dead` one rules out every completion of the fill, and
a proof is still what the kernel says it is.
"""

import random
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from .polynomial import LimitExceeded, Polynomial, add, evaluate, scale
from .proof import RULE_NAMES
from .statement import Statement, digest

KINDS = ("axis", "face")
PROBES = 64


@dataclass(frozen=True)
class Rule:
    """A named way to act on a goal, and the obligations it sets.

    `conclusion` is the kernel rule its proof step is built with, `obligations` are kinds from
    KINDS, and `soundness` says why a dead obligation rules the step out.
    """

    name: str
    version: int
    conclusion: str
    obligations: tuple[str, ...]
    soundness: str

    def __post_init__(self):
        if type(self.name) is not str or not self.name.isidentifier():
            raise ValueError("a rule's name must be an identifier")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("a rule's version must be a positive integer")
        if self.conclusion not in RULE_NAMES:
            raise ValueError(f"a rule must conclude by a kernel rule: {', '.join(RULE_NAMES)}")
        if (type(self.obligations) is not tuple
                or any(kind not in KINDS for kind in self.obligations)
                or len(set(self.obligations)) != len(self.obligations)):
            raise ValueError("a rule's obligations must be a tuple of distinct kinds: "
                             f"{', '.join(KINDS)}")
        if type(self.soundness) is not str or not self.soundness:
            raise ValueError("a rule must say why its obligations are sound")

    def entry(self) -> dict:
        return {"type": "rule", "source": "human", "name": self.name, "version": self.version,
                "conclusion": self.conclusion, "obligations": list(self.obligations),
                "soundness": self.soundness}

    @property
    def id(self) -> str:
        return digest(self.entry())


_VANISH = ("What the step leaves, p - f(m), must be nonnegative everywhere. Where some variables "
           "are zero, the maps' terms in them vanish, so a negative value there rules out every "
           "way to fill them.")
APPLY_LEMMA = Rule(
    "apply_lemma", 1, "lemma", KINDS,
    f"The step subtracts f(m) from the goal p, for a lemma f >= 0 and maps m. {_VANISH}")
APPLY_MULTIPLIED_LEMMA = Rule(
    "apply_multiplied_lemma", 1, "cancel", KINDS,
    "The step subtracts f(m) from the goal p, for a lemma s * f >= 0 and maps m, where s is a sum "
    f"of squares that the step cancels. {_VANISH}")
RULES = (APPLY_LEMMA, APPLY_MULTIPLIED_LEMMA)


@dataclass(frozen=True)
class Obligation:
    """Where the variables outside `free` are zero, what is left of the goal must be nonnegative.

    An `axis` frees only the variable being filled, a `face` every variable filled so far.
    `shown` is the goal there, over all `arity` variables of the goal.
    """

    rule: str
    goal: str
    kind: str
    free: tuple[int, ...]
    arity: int
    shown: Polynomial


@dataclass(frozen=True)
class Diagnostic:
    """`met` when nothing is left, `dead` when `residual` is negative at `witness`, else `open`."""

    code: str
    obligation: Obligation
    residual: Polynomial
    witness: tuple[Fraction, ...] | None = None


@cache
def probes(arity: int, count: int) -> tuple[tuple[Fraction, ...], ...]:
    """The first `count` of a fixed list of rational points. A residual negative at any of them
    can never be proved."""
    rng = random.Random(f"ananta.sleb.probes:{arity}")
    return tuple(tuple(Fraction(rng.randint(-6, 6), 3) for _ in range(arity))
                 for _ in range(count))


def negative(poly: Polynomial, point: tuple[Fraction, ...]) -> bool:
    """Whether `poly` is negative at `point`. A value past the kernel's arithmetic limits
    decides nothing: the kernel never evaluates at probes, so no proof depends on it."""
    try:
        return evaluate(poly, point) < 0
    except LimitExceeded:
        return False


def _restrict(poly: Polynomial, free: tuple[int, ...]) -> Polynomial:
    """`poly` where every variable outside `free` is zero."""
    return {power: c for power, c in poly.items()
            if all(not e or i in free for i, e in enumerate(power))}


def order(target: Polynomial, arity: int) -> tuple[int, ...]:
    """The variables as a rule fills them: the one whose axis keeps most of the terms first."""
    return tuple(sorted(range(arity), key=lambda i: -len(_restrict(target, (i,)))))


def obligations(rule: Rule, goal: Statement) -> list[tuple[Obligation, ...]]:
    """For each variable in `order`, the obligations its fill must satisfy."""
    identifier, turn = goal.identifier(), order(goal.target, len(goal.variables))
    steps = []
    for place, variable in enumerate(turn):
        free = {"axis": (variable,), "face": tuple(sorted(turn[:place + 1]))}
        steps.append(tuple(Obligation(rule.id, identifier, kind, free[kind],
                                      len(turn), _restrict(goal.target, free[kind]))
                           for kind in rule.obligations))
    return steps


def judge(obligation: Obligation, image: Polynomial) -> Diagnostic:
    """Judge a fill by `image`, which is f(m) for the maps m as filled so far. For a multiplied
    lemma f is the base form, not the lemma. Raises LimitExceeded when the residual is too large
    for the kernel's arithmetic, and ValueError for an image that is not over the goal's
    variables."""
    if any(len(power) != obligation.arity for power in image):
        raise ValueError(f"the image must be over the goal's {obligation.arity} variables")
    residual = add(obligation.shown, scale(_restrict(image, obligation.free), Fraction(-1)))
    if not residual:
        return Diagnostic("met", obligation, residual)
    for probe in probes(obligation.arity, PROBES):
        point = tuple(x if i in obligation.free else Fraction(0) for i, x in enumerate(probe))
        if negative(residual, point):
            return Diagnostic("dead", obligation, residual, point)
    return Diagnostic("open", obligation, residual)
