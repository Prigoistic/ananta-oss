"""Training data: streams of imitation examples whose every label the kernel proved.

`chunk` is the stream that S1 trained on, and `arm_chunk` is the redesign's.
"""

import hashlib
import itertools
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ananta.domains import sos
from ananta.rls.polynomial import Polynomial
from ananta.rls.statement import Statement, statement

from . import imitation, synthetic, tokens, transcript
from .actions import Invalid, Step, diagnose, extend, replay
from .library import Library
from .steps import Partial, Walk

FAMILIES = ("A.proj", "A.affine", "B.sum", "B.product", "B.substitution")
ARMS = ("T", "H", "F")
ARM_FAMILIES = ("A.affine", "A.proj")
_PAIRS = 3
_MAX_DRAWS = 1000


@dataclass(frozen=True)
class Example:
    """One row of training tokens: a state that ends with [ACT], then its action through [END],
    and in a transcript the same again for every later step."""

    family: str
    tokens: tuple[str, ...]

    @property
    def spans(self) -> tuple[tuple[int, int], ...]:
        """Where each action is: the index of its first token and the index after its [END]."""
        starts = (at + 1 for at, token in enumerate(self.tokens) if token == "[ACT]")
        ends = (at + 1 for at, token in enumerate(self.tokens) if token == "[END]")
        return tuple(zip(starts, ends, strict=True))


def goal_key(goal: Polynomial) -> str:
    """The key of the problem that `goal` is nonnegative everywhere. Goals of one problem share
    it: whatever the order and the signs of their variables, and whether or not they have
    variables that the polynomial does not use."""
    used = [place for place in range(len(next(iter(goal), ())))
            if any(power[place] for power in goal)]
    least, signs = None, None
    for order in itertools.permutations(used):
        terms = sorted((tuple(power[place] for place in order), abs(value.numerator),
                        value.denominator, value < 0) for power, value in goal.items())
        sizes = [term[:3] for term in terms]
        if least is None or sizes < least:
            least, signs = sizes, _least_signs(terms)
        elif sizes == least:
            signs = min(signs, _least_signs(terms))
    return hashlib.sha256(json.dumps([least, signs]).encode()).hexdigest()


def _least_signs(terms) -> list[bool]:
    """Which of the sorted `terms` are negative once the signs of the variables are chosen to
    make the earliest terms positive. A sign flips the terms where its variable has an odd
    power, so a term's sign is free unless earlier terms fix it: elimination over GF(2)."""
    fixed: dict[int, tuple[int, bool]] = {}
    signs = []
    for power, _, _, negative in terms:
        odd = sum((exponent % 2) << place for place, exponent in enumerate(power))
        while odd and odd.bit_length() in fixed:
            other, flipped = fixed[odd.bit_length()]
            odd, negative = odd ^ other, negative ^ flipped
        if odd:
            fixed[odd.bit_length()] = (odd, negative)
            negative = False
        signs.append(negative)
    return signs


def problem_key(problem: dict) -> str:
    """The key of the problem a record states: its polynomial's `goal_key`, however the record
    writes the polynomial and whatever it calls the variables."""
    return goal_key(statement(problem).target)


def chunk(seed: int, index: int, items: int,
          exclude: frozenset[str] = frozenset()) -> list[Example]:
    """The examples of `items` training items, one example per action of an item's path. A pure
    function of its arguments that touches no shared state, so threads may call it at once. No
    example shows a goal whose key is in `exclude`: not an item's problem, and not what a step
    of its path leaves."""
    return [example for number in range(items)
            for example in _item(random.Random(f"ananta.sleb.data:{seed}:{index}:{number}"),
                                 FAMILIES, lambda *drawn: _path(*drawn, exclude))]


def arm_chunk(arm: str, seed: int, index: int, items: int, exclude: frozenset[str],
              banned: frozenset[str]) -> list[Example]:
    """The examples of `items` training items of the redesign, one for each, as `arm` reads them:

    - "T": the transcript of small steps, with every obligation shown;
    - "H": the same transcript, with only the variable of each obligation;
    - "F": one state and the whole action, as S1 had it.

    A pure function of its arguments, like `chunk`. An item is made for all three arms at once and
    drawn again when any of them cannot use it, so for the same other arguments every arm reads
    the same items in the same order. Only a limit may keep a label from replaying. One that fails
    in any other way raises RuntimeError.

    No example shows a goal whose key is in `exclude`, and no library holds a lemma whose base
    form, the ternary sextic of its `sos.Base`, has its `goal_key` in `banned`. That key is one
    for the forms that a reordering of their variables and changes of their signs turn into each
    other, and tells all others apart: a multiple of a banned form is another lemma."""
    return [_item(random.Random(f"ananta.sleb.data.arms:{seed}:{index}:{number}"), ARM_FAMILIES,
                  lambda *drawn: _arms(*drawn, exclude, banned))[arm]
            for number in range(items)]


def _item(rng: random.Random, families: Sequence[str], read: Callable):
    """What `read` makes of one item: a family, a claim, its proof tree and a library. The family
    and its train-split knob set are drawn once, each uniformly, and stay through every redraw,
    which sos.Reject and tokens.Overflow ask for."""
    family = rng.choice(families)
    knobs = rng.choice(sos.train_knobs(family))
    for _ in range(_MAX_DRAWS):
        try:
            return read(family, *_draw(rng, family, knobs))
        except (sos.Reject, tokens.Overflow):
            continue
    raise RuntimeError(f"{family} rejected {_MAX_DRAWS} draws for knobs {knobs}")


def _draw(rng, family, knobs) -> tuple[Statement, dict, Library]:
    names = dict.fromkeys(knobs.get("bases") or [knobs["base"]])
    bases = {name: _base(rng, [sos.BASES[name]]) for name in names}
    problem, evidence, _ = sos.build(family, rng, knobs, bases)
    return statement(problem), evidence["tree"], _library(rng, bases.values())


def _path(family, claim, tree, library, exclude) -> list[Example]:
    """The examples of a path of whole actions, one for each."""
    arity = len(claim.variables)
    actions = imitation.path(tree, arity, library)
    outcomes = replay(claim, actions, library)
    if not (isinstance(outcomes[-1], Step) and outcomes[-1].closed):
        raise sos.Reject(f"a path that ends {diagnose(outcomes[-1]).code}")
    examples, goal, diagnostic = [], claim.target, None
    for action, outcome in zip(actions, outcomes, strict=True):
        if goal_key(goal) in exclude:
            raise sos.Reject("a goal kept for scoring")
        state = tokens.encode_state(library, goal, arity, diagnostic)
        examples.append(Example(family, (*state, *tokens.encode_action(action, arity))))
        goal, diagnostic = outcome.rest, diagnose(outcome)
    return examples


def _arms(family, claim, tree, library, exclude, banned) -> dict[str, Example]:
    """The one example that each arm reads, once the labels of all of them have replayed."""
    if goal_key(claim.target) in exclude:
        raise sos.Reject("a goal kept for scoring")
    if any(goal_key(lemma.base) in banned for lemma in library.entries if lemma.base):
        raise sos.Reject("a lemma kept for scoring")
    arity = len(claim.variables)
    walk = Walk(claim, library)
    *steps, last = imitation.steps(tree, arity, library, walk.order)
    filled = None
    for step in steps:
        filled = walk.take(filled, step)
        _demand("met", filled)
    _demand("closed", walk.take(filled, last))
    (action,) = imitation.path(tree, arity, library)
    _demand("closed", extend(claim, (), action, library))
    spelled = tokens.encode_action(last, arity)
    rows = {"T": [*transcript.state(walk, steps, visible=True), *spelled],
            "H": [*transcript.state(walk, steps, visible=False), *spelled],
            "F": [*tokens.encode_state(library, claim.target, arity),
                  *tokens.encode_action(action, arity)]}
    return {arm: Example(family, tuple(row)) for arm, row in rows.items()}


def _demand(wanted: str, outcome: Partial | Step | Invalid) -> None:
    """Hold a label to the verdict that a true one gets. Only a limit can keep it from that, and
    the item is then drawn again. Anything else is a fault in a label or in its judge, which
    another draw would hide."""
    code = diagnose(outcome).code if isinstance(outcome, Step) else outcome.code
    if code == "limit":
        raise sos.Reject("a label past a limit")
    if code != wanted:
        raise RuntimeError(f"a label is {code} and a true one is {wanted}")


def _base(rng: random.Random, named: list[sos.Base]) -> sos.Base:
    """One of `named` or a fresh synthetic base, either kind with probability 1/2."""
    if named and rng.random() < 0.5:
        return rng.choice(named)
    return synthetic.base(rng)


def _library(rng: random.Random, used) -> Library:
    """The used bases' lemma pairs and distractors, `_PAIRS` in all, in random order. A
    distractor is a train form the library lacks or a fresh synthetic base."""
    pairs = {base.multiplied.id: base for base in used}
    while len(pairs) < _PAIRS:
        spare = [sos.BASES[name] for name in sos.TRAIN_FORMS
                 if sos.BASES[name].multiplied.id not in pairs]
        base = _base(rng, spare)
        pairs.setdefault(base.multiplied.id, base)
    order = list(pairs.values())
    rng.shuffle(order)
    return Library.from_bases(order)
