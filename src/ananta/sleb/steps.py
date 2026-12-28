"""One lemma application, filled in one variable at a time and judged after every step.

The variables are taken in the order of the goal's obligations. The first step opens a `Use` or a
`UseCancel` with the part of every map that needs only the first variable, and each later step
fills the part that the next variable brings in. A filled part is judged on its axis and on its
face, and a dead one ends the path. The last step is judged by `extend`, so the kernel's verdict
on the whole proof is the only one that closes a goal.
"""

from dataclasses import dataclass, replace

from ananta.rls.polynomial import Budget, LimitExceeded, Polynomial, add, compose
from ananta.rls.rules import APPLY_LEMMA, APPLY_MULTIPLIED_LEMMA, Obligation, judge, obligations
from ananta.rls.statement import Statement

from .actions import Invalid, Step, Use, UseCancel, extend
from .library import Library

RULES = {Use: APPLY_LEMMA, UseCancel: APPLY_MULTIPLIED_LEMMA}


@dataclass(frozen=True)
class Open:
    """Start applying a lemma. The maps hold only constants and terms in the first variable."""

    use: Use | UseCancel


@dataclass(frozen=True)
class Fill:
    """For every map, the terms that hold the next variable and none after it."""

    parts: tuple[Polynomial, ...]


@dataclass(frozen=True)
class Partial:
    """A lemma application with its maps filled for the first `filled` variables of the order."""

    use: Use | UseCancel
    filled: int
    code: str


class Walk:
    """The judge of one goal's steps. It holds the obligations and no search state."""

    def __init__(self, claim: Statement, library: Library):
        self.claim = claim
        self.library = library
        self._set = {kind: obligations(rule, claim) for kind, rule in RULES.items()}
        self.order = tuple(axis.free[0] for axis, _ in self._set[Use])

    def shown(self, filled: int) -> Obligation:
        """What the step after `filled` variables must meet on its axis. Both rules set the same
        polynomial there."""
        return self._set[Use][filled][0]

    def take(self, partial: Partial | None, step: Open | Fill) -> Partial | Step | Invalid:
        """The outcome of `step` after `partial`, which is None at the start. A Partial whose
        code is "dead" has no completion, and a Step is the verdict on a finished application."""
        if isinstance(step, Open) != (partial is None):
            return Invalid("syntax")
        filled = partial.filled if partial else 0
        parts = step.use.maps if isinstance(step, Open) else step.parts
        if not all(_brought(power, self.order[:filled + 1]) for part in parts for power in part):
            return Invalid("bad_map")
        if partial is None:
            use = step.use
        elif len(parts) != len(partial.use.maps):
            return Invalid("bad_map")
        else:
            use = replace(partial.use, maps=tuple(map(add, partial.use.maps, parts)))
        if filled + 1 == len(self.claim.variables):
            return extend(self.claim, (), use, self.library)
        return self._judge(use, filled)

    def _judge(self, use: Use | UseCancel, filled: int) -> Partial | Invalid:
        if not 0 <= use.slot < len(self.library.entries):
            return Invalid("unknown_lemma")
        lemma = self.library.entries[use.slot]
        if len(use.maps) != len(lemma.variables):
            return Invalid("bad_map")
        form = lemma.target if isinstance(use, Use) else lemma.base
        if form is None:
            return Invalid("not_multiplied")
        try:
            image = compose(form, list(use.maps), len(self.claim.variables), Budget())
            codes = [judge(obligation, image).code for obligation in self._set[type(use)][filled]]
        except LimitExceeded:
            return Invalid("limit")
        code = next(code for code in ("dead", "open", "met") if code in codes)
        return Partial(use, filled + 1, code)


def _brought(power: tuple[int, ...], filled: tuple[int, ...]) -> bool:
    """Whether the step that fills the last variable of `filled` may add this term: one that
    holds that variable and otherwise only earlier ones, or, on the first step, a constant."""
    held = {place for place, exponent in enumerate(power) if exponent}
    return held <= set(filled) and (filled[-1] in held or len(filled) == 1)


def split(use: Use | UseCancel, order: tuple[int, ...]) -> list[Open | Fill]:
    """The steps that add up to `use` when the variables are filled in `order`."""
    parts = [tuple({power: value for power, value in poly.items()
                    if _brought(power, order[:count])} for poly in use.maps)
             for count in range(1, len(order) + 1)]
    return [Open(replace(use, maps=parts[0])), *map(Fill, parts[1:])]
