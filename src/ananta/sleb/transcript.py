"""The transcript of a lemma application in small steps. Training and search both spell it here."""

from collections.abc import Sequence

from .steps import Fill, Open, Walk
from .tokens import (
    ACTION_ROOM,
    CONTEXT,
    Overflow,
    encode_action,
    encode_obligation,
    encode_problem,
)


def state(walk: Walk, steps: Sequence[Open | Fill], visible: bool) -> list[str]:
    """What a policy reads before it writes the step after the accepted `steps`: the problem,
    each accepted step behind the obligation it answered, and the obligation that the next step
    must meet. So a state starts with the one before it and the step taken there. `visible` says
    whether obligations show their polynomials or only name their variables.

    Raises Overflow for a state that leaves fewer than ACTION_ROOM tokens of the context, and
    for a step that has no spelling."""
    arity = len(walk.order)
    tokens = encode_problem(walk.library, walk.claim.target, arity)
    for filled, step in enumerate(steps):
        tokens += encode_obligation(walk.shown(filled), arity, visible)
        tokens += encode_action(step, arity)
    tokens += encode_obligation(walk.shown(len(steps)), arity, visible)
    if len(tokens) > CONTEXT - ACTION_ROOM:
        raise Overflow(f"the state takes {len(tokens)} tokens")
    return tokens
