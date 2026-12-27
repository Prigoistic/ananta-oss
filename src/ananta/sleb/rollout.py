"""Policy-only search: rollouts of a proposer's samples under a checker budget.

A rollout starts at the claim and takes one sample at each state it reaches. A state with no
sample left asks the proposer for more: up to 64 at the claim, up to 8 at a later state, and
never more than the checks left in the budget. Judging a sample costs one check, whatever comes
of it. A sample that repeats one already judged after the same steps costs nothing and goes where
that one went.

`solve` samples whole actions, and `solve_in_steps` the small steps that fill one lemma
application. One engine runs both, so their checks and samples count alike. A sample that closes
the claim ends the search: `extend` lets a step close only when the kernel proves the whole path.
An invalid or dead one ends its rollout, and so does the last that a path has room for: the
fourth action, or the step that fills the last variable. After any other, the rollout goes on
from the state it leaves.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from ananta.rls.statement import Statement

from . import transcript
from .actions import Action, Invalid, Step, diagnose, extend
from .library import Library
from .steps import Fill, Open, Partial, Walk
from .tokens import (
    ACTION_ROOM,
    INDEX,
    Malformed,
    Overflow,
    decode_action,
    decode_step,
    encode_state,
)

_CLAIM_SAMPLES = 64
_LATER_SAMPLES = 8
_DEPTH = 4
_TAKEN_PER_CHECK = 4
_GOES_ON = ("residual", "met", "open")

Propose = Callable[[list[str], int], list[list[str]]]
_Path = tuple[tuple[Action | Open | Fill, Step | Partial], ...]
_Show = Callable[[_Path], list[str]]
_Judge = Callable[[_Path, list[str]], tuple[Action | Open | Fill, Step | Partial | Invalid]]


@dataclass(frozen=True)
class Attempt:
    """What a search found and what it spent.

    `steps` is the path the kernel proved, empty when the claim was not solved. `checks` counts
    the proposals judged, and `taken` the samples the search took from its states, each judged
    or found to repeat a judged one. `samples` and `tokens` count everything the proposer
    returned, taken or not. `codes` counts the judged proposals by diagnostic code, where a small
    step that goes on is "met" or "open", and under "overflow" the states too long for the
    context, which cost no check. `fills` holds the `Open` and the `Fill`s that make up the one
    step of a claim solved in small steps.
    """

    steps: tuple[Step, ...]
    checks: int
    taken: int
    samples: int
    tokens: int
    codes: dict[str, int]
    fills: tuple[Open | Fill, ...] = ()

    @property
    def solved(self) -> bool:
        return bool(self.steps)


@dataclass
class _Node:
    """A state the search reached: the path to it, each action with its outcome, the tokens that
    show it, its samples not yet taken, and where each judged sample led, which is None when it
    ended the rollout."""

    path: _Path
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
    arity = len(claim.variables)

    def show(path):
        if not path:
            return encode_state(library, claim.target, arity)
        _, last = path[-1]
        return encode_state(library, last.rest, arity, diagnose(last))

    def judge(path, sample):
        action = decode_action(sample, arity)
        return action, extend(claim, [step for _, step in path], action, library)

    return _search(propose, show, judge, _DEPTH, budget)


def solve_in_steps(propose: Propose, walk: Walk, budget: int, visible: bool) -> Attempt:
    """Search as `solve` does, by one lemma application that is filled in small steps.

    A state is the transcript of the steps accepted so far, so a step that failed is never shown
    to the ones sampled after it. A step that leaves its obligation met or open goes on to the
    next variable. `visible` says whether the transcript shows the obligations' polynomials. It
    changes the tokens that the proposer reads, and with them whether a state fits the context,
    but never a verdict or what a step costs.
    """
    arity = len(walk.order)

    def show(path):
        return transcript.state(walk, [step for step, _ in path], visible)

    def judge(path, sample):
        step = decode_step(sample, arity)
        return step, walk.take(path[-1][1] if path else None, step)

    return _search(propose, show, judge, arity, budget)


def _search(propose: Propose, show: _Show, judge: _Judge, depth: int, budget: int) -> Attempt:
    """The search that `solve` describes, over paths of at most `depth` actions of any kind.
    `show` spells the state after a path, or raises Overflow. `judge` reads the sample taken
    there as an action and gives it with its outcome, or raises Malformed."""
    if budget < 0:
        raise ValueError(f"a budget counts checks, so it cannot be {budget}")
    codes: dict[str, int] = {}

    def count(code: str) -> None:
        codes[code] = codes.get(code, 0) + 1

    def reach(path: _Path) -> _Node | None:
        try:
            return _Node(path, show(path))
        except Overflow:
            count("overflow")
            return None

    checks = taken = samples = tokens = 0
    root = node = reach(())
    while node and checks < budget and taken < _TAKEN_PER_CHECK * budget:
        if not node.queue:
            most = _LATER_SAMPLES if node.path else _CLAIM_SAMPLES
            batch = _draw(propose, node.state, min(budget - checks, most))
            samples += len(batch)
            tokens += sum(map(len, batch))
            node.queue.extend(batch)
        sample = node.queue.popleft()
        taken += 1
        if sample not in node.judged:
            try:
                action, outcome = judge(node.path, list(sample))
            except Malformed:
                action, outcome = None, Invalid("syntax")
            checks += 1
            code = outcome.code if isinstance(outcome, Partial) else diagnose(outcome).code
            count(code)
            path = (*node.path, (action, outcome))
            if code == "closed":
                steps = tuple(outcome for _, outcome in path if isinstance(outcome, Step))
                fills = tuple(action for action, _ in path if isinstance(action, Open | Fill))
                return Attempt(steps, checks, taken, samples, tokens, codes, fills)
            live = code in _GOES_ON and len(path) < depth
            node.judged[sample] = reach(path) if live else None
        node = node.judged[sample] or root
    return Attempt((), checks, taken, samples, tokens, codes)


def within(budget: int, checks: int, taken: int) -> bool:
    """Whether a search at `budget` judges the sample that a search at a larger budget judged as
    its check number `checks` and took as its sample number `taken`.

    A budget decides where a search stops, not which samples it takes or in what order, as long
    as the samples dealt after the same steps do not depend on the sizes of the batches. That
    holds in whole actions and in small steps: where a sample leads depends on the sample and on
    the path before it, never on the budget. So for samples drawn independently from a
    distribution over each state, a search at `budget` solves as often as a larger one solves
    with `within(budget, attempt.checks, attempt.taken)`.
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
