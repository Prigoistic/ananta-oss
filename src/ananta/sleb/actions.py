"""The v0 action language on one open goal, and the assembly of a finished path into a proof.

Every action maps onto kernel rules, so `evidence` builds an ordinary RLS `proof` request, and
the kernel's verdict on that request is the only verdict that counts.
"""

import random
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from ananta.domains.algebra import (
    add_node,
    cancel_node,
    const_node,
    lemma_node,
    mul_node,
    sq,
    squares_node,
)
from ananta.rls.polynomial import (
    Budget,
    LimitExceeded,
    Polynomial,
    add,
    compose,
    constant,
    evaluate,
    scale,
    square,
)

from .library import Library, divide, graded

PROBES = 8
INVALID = ("syntax", "unknown_lemma", "bad_map", "not_multiplied", "not_strict",
           "not_divisible", "no_squares", "limit")


@dataclass(frozen=True)
class Use:
    """Subtract lemma(maps) from the goal. What remains is the next goal."""

    slot: int
    maps: tuple[Polynomial, ...]


@dataclass(frozen=True)
class UseCancel:
    """Subtract f(maps) for a multiplied lemma (sum of squares) * f, through `cancel` by the
    maps' sum of squares. What remains is the next goal."""

    slot: int
    maps: tuple[Polynomial, ...]


@dataclass(frozen=True)
class Divide:
    """Divide the goal exactly by 1 + the sum of the squares. The quotient is the next goal."""

    squares: tuple[Polynomial, ...]


Action = Use | UseCancel | Divide


@dataclass(frozen=True)
class Step:
    """An applied action. `node` proves a part of the goal; the goal is part + rest when `join`
    is "add" and part * rest when it is "mul". Nothing left means the goal is closed."""

    node: dict
    join: str
    rest: Polynomial
    dead: bool
    slots: frozenset[int]

    @property
    def closed(self) -> bool:
        return not self.rest


@dataclass(frozen=True)
class Invalid:
    """An action that yields no step, with one of the codes in INVALID."""

    code: str


@dataclass(frozen=True)
class Diagnostic:
    """What a state shows about the last outcome: a code, and the residual when there is one."""

    code: str
    poly: Polynomial | None = None


@cache
def probes(arity: int) -> tuple[tuple[Fraction, ...], ...]:
    """Fixed rational points. A residual negative at any of them can never be proved."""
    rng = random.Random(f"ananta.sleb.probes:{arity}")
    return tuple(tuple(Fraction(rng.randint(-6, 6), 3) for _ in range(arity))
                 for _ in range(PROBES))


def apply(goal: Polynomial, arity: int, action: Action, library: Library) -> Step | Invalid:
    """Apply one action to a nonzero goal over `arity` variables, in exact arithmetic."""
    if not goal:
        raise ValueError("a closed goal takes no actions")
    try:
        if isinstance(action, Divide):
            return _divide(goal, arity, action, Budget())
        return _use(goal, arity, action, library, Budget())
    except LimitExceeded:
        return Invalid("limit")


def _fits(polys, arity: int) -> bool:
    return all(len(power) == arity for poly in polys for power in poly)


def _use(goal, arity, action, library, budget):
    if not 0 <= action.slot < len(library.entries):
        return Invalid("unknown_lemma")
    lemma = library.entries[action.slot]
    if len(action.maps) != len(lemma.variables) or not _fits(action.maps, arity):
        return Invalid("bad_map")
    cited = lemma_node(lemma.id, dict(zip(lemma.variables, action.maps, strict=True)))
    if isinstance(action, Use):
        part, node = compose(lemma.target, list(action.maps), arity, budget), cited
    else:
        if lemma.base is None:
            return Invalid("not_multiplied")
        multiplier = _multiplier(action.maps, arity)
        if not _strict(multiplier):
            return Invalid("not_strict")
        part = compose(lemma.base, list(action.maps), arity, budget)
        node = cancel_node(multiplier, cited, part)
    return _step(node, "add", add(goal, scale(part, Fraction(-1))), arity, {action.slot})


def _multiplier(maps, arity: int) -> dict | None:
    """Weighted squares for the maps' sum of squares: exact LDL of its Gram matrix, with the
    constant monomial last so that a positive final pivot makes the conclusion strict."""
    zero = (0,) * arity
    basis = sorted({p for poly in maps for p in poly if p != zero}, key=graded, reverse=True)
    basis.append(zero)
    rows = [[poly.get(p, Fraction(0)) for p in basis] for poly in maps]
    gram = [[sum(row[i] * row[j] for row in rows) for j in range(len(basis))]
            for i in range(len(basis))]
    return squares_node(basis, gram)


def _strict(node: dict | None) -> bool:
    if node is None:
        return False
    if node["rule"] == "const":
        return Fraction(*node["value"]) > 0
    return node["rule"] == "add" and any(map(_strict, node["of"]))


def _divide(goal, arity, action, budget):
    if not action.squares or not all(action.squares):
        return Invalid("no_squares")
    if not _fits(action.squares, arity):
        return Invalid("bad_map")
    factor = constant(Fraction(1), arity)
    for poly in action.squares:
        factor = add(factor, square(poly, budget))
    quotient = divide(goal, factor, budget)
    if quotient is None:
        return Invalid("not_divisible")
    node = add_node(const_node(1), *map(sq, action.squares))
    return _step(node, "mul", quotient, arity, set())


def _step(node, join, rest, arity, slots) -> Step:
    dead = any(evaluate(rest, point) < 0 for point in probes(arity))
    return Step(node, join, rest, dead, frozenset(slots))


def diagnose(outcome: Step | Invalid) -> Diagnostic:
    if isinstance(outcome, Invalid):
        return Diagnostic(outcome.code)
    if outcome.closed:
        return Diagnostic("closed")
    return Diagnostic("dead" if outcome.dead else "residual", outcome.rest)


def replay(goal: Polynomial, arity: int, actions, library: Library) -> list[Step | Invalid]:
    """Apply actions in order, stopping after an invalid, dead or closing outcome."""
    outcomes: list[Step | Invalid] = []
    for action in actions:
        outcome = apply(goal, arity, action, library)
        outcomes.append(outcome)
        if isinstance(outcome, Invalid) or outcome.dead or outcome.closed:
            break
        goal = outcome.rest
    return outcomes


def evidence(steps: list[Step], library: Library) -> dict:
    """The kernel `proof` evidence for a path whose last step, and only that step, closes."""
    if not steps or not steps[-1].closed or any(step.closed for step in steps[:-1]):
        raise ValueError("a proof needs a path that closes at its last step")
    tree = steps[-1].node
    for step in reversed(steps[:-1]):
        tree = add_node(step.node, tree) if step.join == "add" else mul_node(tree, step.node)
    used = frozenset().union(*(step.slots for step in steps))
    return {"kind": "proof", "lemmas": library.records(used), "tree": tree}
