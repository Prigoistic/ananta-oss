"""Round-0 training data: a stream of imitation examples whose every label the kernel proved."""

import hashlib
import itertools
import json
import random
from dataclasses import dataclass

from ananta.domains import sos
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


def problem_key(problem: dict) -> str:
    """The key of the problem a record states. Records of one problem share it: however they
    write the polynomial, whatever they call its variables and in whatever order, and whether
    or not they list variables the polynomial does not use."""
    target = statement(problem).target
    used = [place for place in range(len(problem["variables"]))
            if any(power[place] for power in target)]
    terms = min(sorted((tuple(power[place] for place in order), value.numerator, value.denominator)
                       for power, value in target.items())
                for order in itertools.permutations(used))
    return hashlib.sha256(json.dumps(terms).encode()).hexdigest()


def chunk(seed: int, index: int, items: int,
          exclude: frozenset[str] = frozenset()) -> list[Example]:
    """The examples of `items` training items, one example per action of an item's path. A pure
    function of its arguments that touches no shared state, so threads may call it at once. No
    item states a problem whose key is in `exclude`."""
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
    if problem_key(problem) in exclude:
        raise sos.Reject("a problem kept for scoring")
    library = _library(rng, bases.values())
    claim = statement(problem)
    arity = len(claim.variables)
    actions = imitation.path(evidence["tree"], arity, library)
    outcomes = replay(claim, actions, library)
    if not (isinstance(outcomes[-1], Step) and outcomes[-1].closed):
        raise sos.Reject(f"a path that ends {diagnose(outcomes[-1]).code}")
    examples, goal, diagnostic = [], claim.target, None
    for action, outcome in zip(actions, outcomes, strict=True):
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
