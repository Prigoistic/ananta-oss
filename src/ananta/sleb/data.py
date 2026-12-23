"""Round-0 training data: a stream of imitation examples whose every label the kernel proved."""

import hashlib
import itertools
import json
import random
from dataclasses import dataclass

from ananta.domains import sos
from ananta.rls.polynomial import Polynomial
from ananta.rls.statement import statement

from . import imitation, synthetic, tokens
from .actions import Step, diagnose, replay
from .library import Library

FAMILIES = ("A.proj", "A.affine", "B.sum", "B.product", "B.substitution")
_PAIRS = 3
_MAX_DRAWS = 1000


@dataclass(frozen=True)
class Example:
    """One step of a proved path: a state's tokens, then its action's through [END]. `start` is
    the index of the action's first token."""

    family: str
    tokens: tuple[str, ...]
    start: int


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
                                 exclude)]


def _item(rng: random.Random, exclude: frozenset[str]) -> list[Example]:
    """The examples of one item. Its family and its train-split knob set are drawn once, each
    uniformly, and stay through every redraw."""
    family = rng.choice(FAMILIES)
    knobs = rng.choice(sos.train_knobs(family))
    for _ in range(_MAX_DRAWS):
        try:
            return _draw(rng, family, knobs, exclude)
        except (sos.Reject, tokens.Overflow):
            continue
    raise RuntimeError(f"{family} rejected {_MAX_DRAWS} draws for knobs {knobs}")


def _draw(rng, family, knobs, exclude) -> list[Example]:
    """One draw of an item's bases, problem and library, as its examples. Raises sos.Reject or
    tokens.Overflow for a draw to make again."""
    names = dict.fromkeys(knobs.get("bases") or [knobs["base"]])
    bases = {name: _base(rng, [sos.BASES[name]]) for name in names}
    problem, evidence, _ = sos.build(family, rng, knobs, bases)
    library = _library(rng, bases.values())
    claim = statement(problem)
    arity = len(claim.variables)
    actions = imitation.path(evidence["tree"], arity, library)
    outcomes = replay(claim, actions, library)
    if not (isinstance(outcomes[-1], Step) and outcomes[-1].closed):
        raise sos.Reject(f"a path that ends {diagnose(outcomes[-1]).code}")
    examples, goal, diagnostic = [], claim.target, None
    for action, outcome in zip(actions, outcomes, strict=True):
        if goal_key(goal) in exclude:
            raise sos.Reject("a goal kept for scoring")
        state = tokens.encode_state(library, goal, arity, diagnostic)
        spelled = tokens.encode_action(action, arity)
        examples.append(Example(family, (*state, *spelled), len(state)))
        goal, diagnostic = outcome.rest, diagnose(outcome)
    return examples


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
