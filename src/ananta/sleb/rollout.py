"""Policy-only search: rollouts of a proposer's samples under a checker budget.

A rollout starts at the claim and takes one sample at each state it reaches. A state with no
sample left asks the proposer for more: up to 64 at the claim, up to 8 at a later state, and
never more than the checks left in the budget. Judging a sample costs one check: decode it, then
`extend` the path. A sample that repeats one already judged after the same steps costs nothing
and goes where that one went.

A step that closes the claim ends the search: `extend` lets a step close only when the kernel
proves the whole path. An invalid or dead step ends its rollout, and so does a fourth step. Any
other step leaves a residual, and the rollout goes on from the state that shows it.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from ananta.rls.statement import Statement

from .actions import Invalid, Step, diagnose, extend
from .library import Library
from .tokens import ACTION_ROOM, INDEX, Malformed, Overflow, decode_action, encode_state

_CLAIM_SAMPLES = 64
_LATER_SAMPLES = 8
_DEPTH = 4
_TAKEN_PER_CHECK = 4

Propose = Callable[[list[str], int], list[list[str]]]


@dataclass(frozen=True)
class Attempt:
    """What a search found and what it spent.

    `steps` is the path the kernel proved, empty when the claim was not solved. `checks` counts
    the proposals judged, and `taken` the samples the search took from its states, each judged
    or found to repeat a judged one. `samples` and `tokens` count everything the proposer
    returned, taken or not. `codes` counts the judged proposals by diagnostic code and, under
    "overflow", the states too long for the context, which cost no check.
    """

    steps: tuple[Step, ...]
    checks: int
    taken: int
    samples: int
    tokens: int
    codes: dict[str, int]

    @property
    def solved(self) -> bool:
        return bool(self.steps)


@dataclass
class _Node:
    """A state the search reached: the steps to it, the tokens that show it, its samples not yet
    taken, and where each judged sample led, which is None when it ended the rollout."""

    steps: tuple[Step, ...]
    state: list[str]
    queue: deque[tuple[str, ...]] = field(default_factory=deque)
    judged: dict[tuple[str, ...], "_Node | None"] = field(default_factory=dict)


def solve(propose: Propose, claim: Statement, library: Library, budget: int) -> Attempt:
    """Search for a proof of `claim`, judging at most `budget` proposals.

    `propose(state, count)` returns `count` samples for a state's tokens, each a run of
    vocabulary tokens that ends at its only [END] or has ACTION_ROOM tokens and none. Samples may
    repeat, and one that spells no action is judged as "syntax". ValueError is raised for
    another number of samples than `count`, for a sample of tokens that is no such run, and for a
    token outside the vocabulary.

    The search ends when a step closes the claim, when `budget` checks are spent, or once it has
    taken `4 * budget` samples, which is what ends a search of endless repeats. Samples drawn
    and never taken count toward neither limit. A state too long for the context ends its
    rollout and is counted once, under "overflow".
    """
    if budget < 0:
        raise ValueError(f"a budget counts checks, so it cannot be {budget}")
    arity = len(claim.variables)
    codes: dict[str, int] = {}

    def count(code: str) -> None:
        codes[code] = codes.get(code, 0) + 1

    def reach(steps: tuple[Step, ...]) -> _Node | None:
        goal, shown = (steps[-1].rest, diagnose(steps[-1])) if steps else (claim.target, None)
        try:
            return _Node(steps, encode_state(library, goal, arity, shown))
        except Overflow:
            count("overflow")
            return None

    checks = taken = samples = tokens = 0
    root = node = reach(())
    while node and checks < budget and taken < _TAKEN_PER_CHECK * budget:
        if not node.queue:
            most = _LATER_SAMPLES if node.steps else _CLAIM_SAMPLES
            batch = _draw(propose, node.state, min(budget - checks, most))
            samples += len(batch)
            tokens += sum(map(len, batch))
            node.queue.extend(batch)
        sample = node.queue.popleft()
        taken += 1
        if sample not in node.judged:
            outcome = _judge(claim, node.steps, sample, library)
            checks += 1
            code = diagnose(outcome).code
            count(code)
            steps = (*node.steps, outcome)
            if code == "closed":
                return Attempt(steps, checks, taken, samples, tokens, codes)
            live = code == "residual" and len(steps) < _DEPTH
            node.judged[sample] = reach(steps) if live else None
        node = node.judged[sample] or root
    return Attempt((), checks, taken, samples, tokens, codes)


def within(budget: int, checks: int, taken: int) -> bool:
    """Whether a search at `budget` judges the sample that a search at a larger budget judged as
    its check number `checks` and took as its sample number `taken`.

    A budget decides where a search stops, not which samples it takes or in what order, as long
    as the samples dealt after the same steps do not depend on the sizes of the batches. So for
    samples drawn independently from a distribution over each state, a search at `budget` solves
    as often as a larger one solves with `within(budget, attempt.checks, attempt.taken)`.
    """
    return checks <= budget and taken <= _TAKEN_PER_CHECK * budget


def _draw(propose: Propose, state: list[str], count: int) -> list[tuple[str, ...]]:
    batch = [tuple(sample) for sample in propose(state, count)]
    if len(batch) != count:
        raise ValueError(f"the proposer returned {len(batch)} samples when asked for {count}")
    for sample in batch:
        end = sample.index("[END]") + 1 if "[END]" in sample else ACTION_ROOM
        if len(sample) != min(end, ACTION_ROOM) or not set(sample) <= INDEX.keys():
            raise ValueError("a sample must be vocabulary tokens that end at their only [END] or "
                             f"number {ACTION_ROOM} without one, not: {' '.join(map(str, sample))}")
    return batch


def _judge(claim: Statement, steps: tuple[Step, ...], sample: tuple[str, ...],
           library: Library) -> Step | Invalid:
    try:
        action = decode_action(list(sample), len(claim.variables))
    except Malformed:
        return Invalid("syntax")
    return extend(claim, steps, action, library)
