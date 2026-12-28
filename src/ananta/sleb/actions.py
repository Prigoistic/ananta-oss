"""The v0 action language on one open goal, and the assembly of a finished path into a proof.

Every action maps onto kernel rules. The kernel's own parser and rules read each step's node,
and a path closes only when the kernel proves the proof it assembles into, so the kernel's
verdict is the only one that counts.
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
from ananta.rls import VERSION, check_request
from ananta.rls.polynomial import (
    Budget,
    LimitExceeded,
    Polynomial,
    add,
    compose,
    evaluate,
    scale,
)
from ananta.rls.proof import Rejected, Scope, parse
from ananta.rls.statement import Statement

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
    is "add" and part * rest when it is "mul". Nothing left closes the path, which `extend`
    allows only when the kernel proves the whole path."""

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


def extend(claim: Statement, steps, action: Action, library: Library) -> Step | Invalid:
    """The outcome of `action` on what `steps` leave of `claim`, in exact arithmetic.

    A step whose node the kernel cannot read or afford on its own is Invalid("limit"). A step
    that closes the goal stands only if the kernel proves the whole path; when the path breaks
    a whole-proof limit (one budget, its node count, its depth) the step is Invalid("limit").
    """
    goal = steps[-1].rest if steps else claim.target
    if not goal:
        raise ValueError("a closed goal takes no actions")
    outcome = _apply(Statement(claim.variables, goal), action, library)
    if isinstance(outcome, Step) and outcome.closed and not _proves(claim, [*steps, outcome],
                                                                    library):
        return Invalid("limit")
    return outcome


def replay(claim: Statement, actions, library: Library) -> list[Step | Invalid]:
    """Extend a path from `claim` action by action, stopping after an invalid, dead or closing
    outcome."""
    outcomes: list[Step | Invalid] = []
    for action in actions:
        outcome = extend(claim, outcomes, action, library)
        outcomes.append(outcome)
        if isinstance(outcome, Invalid) or outcome.dead or outcome.closed:
            break
    return outcomes


def _apply(goal: Statement, action: Action, library: Library) -> Step | Invalid:
    try:
        if isinstance(action, Divide):
            return _divide(goal, action, library)
        return _use(goal, action, library)
    except LimitExceeded:
        return Invalid("limit")


def _conclude(node: dict, goal: Statement, library: Library) -> Polynomial:
    """What the kernel's own parser and rules conclude from `node` alone, on one fresh budget,
    with the library's lemma statements taken as given."""
    _, tree = parse(goal, [], node)
    return tree.conclude(Scope(len(goal.variables), library.claims, Budget()), "tree").poly


def _fits(polys, arity: int) -> bool:
    return all(len(power) == arity for poly in polys for power in poly)


def _use(goal, action, library):
    arity = len(goal.variables)
    if not 0 <= action.slot < len(library.entries):
        return Invalid("unknown_lemma")
    lemma = library.entries[action.slot]
    if len(action.maps) != len(lemma.variables) or not _fits(action.maps, arity):
        return Invalid("bad_map")
    node = lemma_node(lemma.id, dict(zip(lemma.variables, action.maps, strict=True)))
    if isinstance(action, UseCancel):
        if lemma.base is None:
            return Invalid("not_multiplied")
        quotient = compose(lemma.base, list(action.maps), arity, Budget())
        node = cancel_node(_multiplier(action.maps, arity), node, quotient)
    try:
        part = _conclude(node, goal, library)
    except Rejected as exc:
        if exc.rule != "proof.multiplier_not_strict":
            raise
        return Invalid("not_strict")
    return _step(node, "add", add(goal.target, scale(part, Fraction(-1))), arity, {action.slot})


def _multiplier(maps, arity: int) -> dict:
    """Weighted squares for the maps' sum of squares: exact LDL of its Gram matrix, with the
    constant monomial last so that a positive final pivot makes the conclusion strict."""
    zero = (0,) * arity
    basis = sorted({p for poly in maps for p in poly if p != zero}, key=graded, reverse=True)
    basis.append(zero)
    rows = [[poly.get(p, Fraction(0)) for p in basis] for poly in maps]
    gram = [[sum(row[i] * row[j] for row in rows) for j in range(len(basis))]
            for i in range(len(basis))]
    return squares_node(basis, gram)


def _divide(goal, action, library):
    arity = len(goal.variables)
    if not action.squares or not all(action.squares):
        return Invalid("no_squares")
    if not _fits(action.squares, arity):
        return Invalid("bad_map")
    node = add_node(const_node(1), *map(sq, action.squares))
    quotient = divide(goal.target, _conclude(node, goal, library), Budget())
    if quotient is None:
        return Invalid("not_divisible")
    return _step(node, "mul", quotient, arity, set())


def _step(node, join, rest, arity, slots) -> Step:
    dead = any(_negative(rest, point) for point in probes(arity))
    return Step(node, join, rest, dead, frozenset(slots))


def _negative(poly: Polynomial, point) -> bool:
    """Whether `poly` is negative at `point`. A value past the kernel's arithmetic limits
    decides nothing: the kernel never evaluates at probes, so no proof depends on it."""
    try:
        return evaluate(poly, point) < 0
    except LimitExceeded:
        return False


def _proves(claim: Statement, steps: list[Step], library: Library) -> bool:
    """Whether the kernel proves `claim` by the path. The kernel's rules already concluded every
    step's node, so a whole-proof limit is the only refusal left; any other is a bug here."""
    result = check_request({"version": VERSION, "problem": claim.record(),
                            "evidence": evidence(steps, library)})
    if result["status"] == "RESOURCE_LIMIT":
        return False
    if result["verdict"] != "PROVED":
        raise RuntimeError(f"the kernel refused a path whose steps it concluded: {result}")
    return True


def diagnose(outcome: Step | Invalid) -> Diagnostic:
    if isinstance(outcome, Invalid):
        return Diagnostic(outcome.code)
    if outcome.closed:
        return Diagnostic("closed")
    return Diagnostic("dead" if outcome.dead else "residual", outcome.rest)


def evidence(steps: list[Step], library: Library) -> dict:
    """The kernel `proof` evidence for a path whose last step, and only that step, closes."""
    if not steps or not steps[-1].closed or any(step.closed for step in steps[:-1]):
        raise ValueError("a proof needs a path that closes at its last step")
    tree = steps[-1].node
    for step in reversed(steps[:-1]):
        tree = add_node(step.node, tree) if step.join == "add" else mul_node(tree, step.node)
    used = frozenset().union(*(step.slots for step in steps))
    return {"kind": "proof", "lemmas": library.records(used), "tree": tree}
