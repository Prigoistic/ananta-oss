"""A fixed vocabulary for SLEB states and actions, with a structured channel per token.

A polynomial is its terms in graded order, highest first. A sign separates terms, and the first
term carries a sign only when it is negative: `1 x0 ^ 2 - 2 x0 + 1`. Numbers are written least
significant digit first, so a digit's offset in its number is its place value. That lets the
channel be computed left to right, for generated tokens as for given ones. An action has one
spelling, and the decoder refuses any other.
"""

from fractions import Fraction

from ananta.rls.polynomial import Polynomial
from ananta.rls.rules import Obligation

from .actions import INVALID, Action, Diagnostic, Divide, Use, UseCancel
from .library import MAX_SLOTS, Library, graded
from .steps import Fill, Open

CONTEXT = 2048
ACTION_ROOM = 64
DIAGNOSTIC_ROOM = 512
MAX_DIGITS = 77
MAX_EXPONENT = 64
MAX_TERM = 255
MAX_PLACE = 31

DIGITS = tuple("0123456789")
SECTIONS = ("[LIB]", "[GOAL]", "[DIAG]", "[ACT]", "[OBL]")
STRUCTURE = ("[PAD]", *SECTIONS, "[END]", "[TRUNC]")
GOAL_VARIABLES = tuple(f"x{i}" for i in range(8))
LEMMA_VARIABLES = ("u", "v", "w", "a", "b")
SLOTS = tuple(f"L{i}" for i in range(MAX_SLOTS))
ACTIONS = ("use", "use_cancel", "divide")
STEPS = ("open", "fill")
DIAGNOSTICS = ("none", "closed", "residual", "dead", *INVALID)
VOCAB = (*STRUCTURE, *DIGITS, "+", "-", "/", "^", ":", ",", *GOAL_VARIABLES, *LEMMA_VARIABLES,
         *SLOTS, *ACTIONS, *STEPS, *DIAGNOSTICS)
INDEX = {token: i for i, token in enumerate(VOCAB)}
KINDS = ("structure", "slot", "declared", "action", "diagnostic", "separator", "numerator",
         "denominator", "exponent", "variable", "mark")
KIND = {kind: i for i, kind in enumerate(KINDS)}


class Malformed(ValueError):
    """Tokens that do not spell an action."""


class Overflow(ValueError):
    """A state or an action that the tokens cannot hold: past its room in the context, or past
    the limits the decoder reads."""


def _digits(value: int) -> list[str]:
    return list(str(value)[::-1])


def _width(value: Fraction) -> int:
    return max(len(str(abs(value.numerator))), len(str(value.denominator)))


def encode_poly(poly: Polynomial, names) -> list[str]:
    if not poly:
        return ["0"]
    tokens: list[str] = []
    for index, power in enumerate(sorted(poly, key=graded, reverse=True)):
        coefficient = poly[power]
        if coefficient < 0:
            tokens.append("-")
        elif index:
            tokens.append("+")
        tokens += _digits(abs(coefficient.numerator))
        if coefficient.denominator != 1:
            tokens += ["/", *_digits(coefficient.denominator)]
        for name, exponent in zip(names, power, strict=True):
            if exponent:
                tokens.append(name)
                if exponent > 1:
                    tokens += ["^", *_digits(exponent)]
    return tokens


class _Reader:
    def __init__(self, tokens: list[str]):
        self.tokens, self.at = tokens, 0

    def peek(self) -> str | None:
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise Malformed("tokens end before [END]")
        self.at += 1
        return token

    def number(self) -> int:
        digits = []
        while self.peek() in DIGITS:
            digits.append(self.take())
        if not digits or len(digits) > MAX_DIGITS:
            raise Malformed(f"expected a number of 1 to {MAX_DIGITS} digits")
        return int("".join(reversed(digits)))

    def poly(self, names) -> Polynomial:
        """One polynomial over `names`. Like terms add up, and zero terms drop out."""
        position = {name: i for i, name in enumerate(names)}
        result: Polynomial = {}
        first = True
        while True:
            sign = 1
            if self.peek() in ("+", "-"):
                sign = -1 if self.take() == "-" else 1
            elif not first:
                return result
            first = False
            value = Fraction(sign * self.number())
            if self.peek() == "/":
                self.take()
                denominator = self.number()
                if not denominator:
                    raise Malformed("zero denominator")
                value /= denominator
            power = [0] * len(names)
            while self.peek() in position:
                index = position[self.take()]
                exponent = 1
                if self.peek() == "^":
                    self.take()
                    exponent = self.number()
                power[index] += exponent
            if sum(power) > MAX_EXPONENT:
                raise Malformed(f"a term of degree over {MAX_EXPONENT}")
            key = tuple(power)
            total = result.get(key, Fraction(0)) + value
            if _width(total) > MAX_DIGITS:
                raise Malformed(f"like terms add up to a number over {MAX_DIGITS} digits")
            if total:
                result[key] = total
            else:
                result.pop(key, None)


def decode_poly(tokens: list[str], names) -> Polynomial:
    reader = _Reader(tokens)
    poly = reader.poly(names)
    if reader.peek() is not None:
        raise Malformed(f"unexpected {reader.peek()} after the polynomial")
    return poly


def encode_action(action: Action | Open | Fill, arity: int) -> list[str]:
    """The one spelling of an action or a step, through [END]. Raises Overflow past ACTION_ROOM
    tokens, and for an action that its decoder would not read back as itself."""
    tokens = _spell(action, arity)
    if len(tokens) > ACTION_ROOM:
        raise Overflow(f"the action takes {len(tokens)} tokens and {ACTION_ROOM} fit")
    try:
        same = _read(tokens, arity) == action
    except Malformed as exc:
        raise Overflow(f"the tokens cannot hold the action: {exc}") from None
    if not same:
        raise Overflow("the tokens cannot hold the action: its spelling reads as another")
    return tokens


def decode_action(tokens: list[str], arity: int) -> Action:
    """Parse generated tokens that end at [END], ACTION_ROOM at most, spelled as
    `encode_action` spells the action. Raises Malformed for anything else."""
    return _decode(tokens, arity, ACTIONS)


def decode_step(tokens: list[str], arity: int) -> Open | Fill:
    """`decode_action` for the steps that fill one application."""
    return _decode(tokens, arity, STEPS)


def _decode(tokens, arity, heads):
    if tokens and tokens[0] not in heads:
        raise Malformed(f"expected one of {', '.join(heads)}, got {tokens[0]}")
    if len(tokens) > ACTION_ROOM:
        raise Malformed(f"an action takes at most {ACTION_ROOM} tokens")
    action = _read(tokens, arity)
    spelling = _spell(action, arity)
    if spelling != list(tokens):
        raise Malformed(f"this action is spelled {' '.join(spelling)}")
    return action


def _spell(action: Action | Open | Fill, arity: int) -> list[str]:
    if isinstance(action, Open):
        return ["open", *_spell(action.use, arity)]
    names = GOAL_VARIABLES[:arity]
    if isinstance(action, Divide):
        head, polys = ["divide"], action.squares
    elif isinstance(action, Fill):
        head, polys = ["fill"], action.parts
    else:
        name = "use" if isinstance(action, Use) else "use_cancel"
        head, polys = [name, f"L{action.slot}"], action.maps
    body: list[str] = []
    for index, poly in enumerate(polys):
        if index:
            body.append(",")
        body += encode_poly(poly, names)
    return [*head, *body, "[END]"]


def _read(tokens: list[str], arity: int) -> Action | Open | Fill:
    if tokens[:1] == ["open"]:
        use = _read(tokens[1:], arity)
        if not isinstance(use, Use | UseCancel):
            raise Malformed("only a use or a use_cancel can be opened")
        return Open(use)
    reader = _Reader(tokens)
    names = GOAL_VARIABLES[:arity]
    name = reader.take()
    if name not in (*ACTIONS, "fill"):
        raise Malformed(f"expected an action name, got {name}")
    slot = None
    if name not in ("divide", "fill"):
        token = reader.take()
        if token not in SLOTS:
            raise Malformed(f"expected a lemma slot, got {token}")
        slot = SLOTS.index(token)
    polys = [reader.poly(names)]
    while reader.peek() == ",":
        reader.take()
        polys.append(reader.poly(names))
    if reader.take() != "[END]" or reader.peek() is not None:
        raise Malformed("an action ends with [END] and nothing after it")
    if name in ("divide", "fill"):
        return (Divide if name == "divide" else Fill)(tuple(polys))
    return (Use if name == "use" else UseCancel)(slot, tuple(polys))


def _cut(tokens: list[str], room: int) -> list[str]:
    """The highest-degree terms that fit in `room` tokens with a [TRUNC] marker."""
    if len(tokens) <= room:
        return tokens
    end = max((i for i in range(1, min(room, len(tokens))) if tokens[i] in ("+", "-")),
              default=0)
    return [*tokens[:end], "[TRUNC]"]


def encode_problem(library: Library, goal: Polynomial, arity: int) -> list[str]:
    """`[LIB] lemmas [GOAL] goal`, which every state and transcript starts with. Raises Overflow
    for a goal of more variables than the vocabulary names."""
    if arity > len(GOAL_VARIABLES):
        raise Overflow(f"the goal has {arity} variables and {len(GOAL_VARIABLES)} have names")
    tokens = ["[LIB]"]
    for slot, lemma in enumerate(library.entries):
        tokens += [SLOTS[slot], *lemma.variables, ":",
                   *encode_poly(lemma.target, lemma.variables)]
    names = GOAL_VARIABLES[:arity]
    return [*tokens, "[GOAL]", *names, ":", *encode_poly(goal, names)]


def encode_obligation(obligation: Obligation, arity: int, visible: bool) -> list[str]:
    """`[OBL] variable : goal on its axis [ACT]`, which asks for one step. An obligation that is
    not `visible` names its variable and nothing else."""
    (variable,) = obligation.free
    names = GOAL_VARIABLES[:arity]
    shown = [":", *encode_poly(obligation.shown, names)] if visible else []
    return ["[OBL]", names[variable], *shown, "[ACT]"]


def encode_state(library: Library, goal: Polynomial, arity: int,
                 diagnostic: Diagnostic | None = None) -> list[str]:
    """`[LIB] lemmas [GOAL] goal [DIAG] diagnostic [ACT]`, leaving ACTION_ROOM tokens free."""
    names = GOAL_VARIABLES[:arity]
    tokens = [*encode_problem(library, goal, arity), "[DIAG]"]
    tokens.append(diagnostic.code if diagnostic else "none")
    if diagnostic is not None and diagnostic.poly is not None:
        room = min(DIAGNOSTIC_ROOM, CONTEXT - ACTION_ROOM - len(tokens) - 1)
        if room < 1:
            raise Overflow(f"no room for the diagnostic after {len(tokens)} tokens")
        tokens += _cut(encode_poly(diagnostic.poly, names), room)
    tokens.append("[ACT]")
    if len(tokens) > CONTEXT - ACTION_ROOM:
        raise Overflow(f"the state takes {len(tokens)} tokens")
    return tokens


class Channel:
    """Reads tokens left to right and gives each one (kind, term index, digit place).

    The term index counts terms within the current polynomial. The place is a digit's power of
    ten. Both are 0 where they do not apply, and are capped at MAX_TERM and MAX_PLACE.
    """

    def __init__(self):
        self.section = None
        self.inside = False
        self.started = False
        self.term = 0
        self.number = None
        self.place = 0
        self.previous = None

    def push(self, token: str) -> tuple[int, int, int]:
        if token in DIGITS:
            if self.number is None:
                self.number = {"/": "denominator", "^": "exponent"}.get(self.previous, "numerator")
                self.place = 0
            else:
                self.place += 1
            self.started = True
            kind = self.number
        else:
            self.number = None
            kind = self._kind(token)
        self.previous = token
        term = min(self.term, MAX_TERM) if self.inside else 0
        place = min(self.place, MAX_PLACE) if token in DIGITS else 0
        return KIND[kind], term, place

    def _open(self) -> None:
        self.inside, self.started, self.term = True, False, 0

    def _kind(self, token: str) -> str:
        if token in STRUCTURE:
            self.section = token if token in SECTIONS else self.section
            self.inside = False
            return "structure"
        if token in (":", ","):
            self._open()
            return "structure"
        if token in SLOTS:
            if self.section == "[ACT]":
                self._open()
            else:
                self.inside = False
            return "slot"
        if token in ACTIONS or token in STEPS:
            if token in ("divide", "fill"):
                self._open()
            return "action"
        if token in DIAGNOSTICS:
            self._open()
            return "diagnostic"
        if token in ("+", "-"):
            if self.inside and self.started:
                self.term += 1
            self.started = True
            return "separator"
        if token in ("/", "^"):
            return "mark"
        if token in GOAL_VARIABLES or token in LEMMA_VARIABLES:
            if self.inside:
                self.started = True
                return "variable"
            return "declared"
        raise ValueError(f"{token!r} is not in the vocabulary")


def channel(tokens: list[str]) -> list[tuple[int, int, int]]:
    reader = Channel()
    return [reader.push(token) for token in tokens]
