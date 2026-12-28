"""The frozen lemma library a SLEB state shows, read into the shapes the action language uses."""

from dataclasses import dataclass
from fractions import Fraction
from heapq import heapify, heappop, heappush

from ananta.rls import standing
from ananta.rls.ontology import View
from ananta.rls.polynomial import (
    MAX_RESULT_TERMS,
    Budget,
    LimitExceeded,
    Polynomial,
    accumulate,
)
from ananta.rls.statement import Statement, statement

MAX_SLOTS = 12


def graded(power: tuple[int, ...]) -> tuple:
    """Graded lexicographic order on exponent vectors: total degree, then exponents."""
    return sum(power), power


def _rank(power: tuple[int, ...]) -> tuple:
    """A heap key that puts the graded-largest exponent vector first."""
    return -sum(power), tuple(-e for e in power)


def divide(dividend: Polynomial, divisor: Polynomial, budget: Budget) -> Polynomial | None:
    """The q with dividend = divisor * q exactly, or None when the divisor leaves a remainder.

    Each step cancels the remainder's leading term against the divisor's. A heap finds that
    term, so a step costs about the divisor's length in work, which is what it spends.
    """
    if not divisor:
        return None
    lead = max(divisor, key=graded)
    quotient: Polynomial = {}
    rest = dict(dividend)
    queue = [(_rank(power), power) for power in rest]
    heapify(queue)
    while rest:
        _, top = heappop(queue)
        if top not in rest:
            continue
        shift = tuple(a - b for a, b in zip(top, lead, strict=True))
        if min(shift) < 0:
            return None
        factor = rest[top] / divisor[lead]
        quotient[shift] = factor
        budget.spend(len(divisor))
        for power, coefficient in divisor.items():
            product = tuple(a + b for a, b in zip(shift, power, strict=True))
            if product not in rest:
                heappush(queue, (_rank(product), product))
            accumulate(rest, product, -factor * coefficient)
        if len(rest) > MAX_RESULT_TERMS:
            raise LimitExceeded(f"division remainder exceeds {MAX_RESULT_TERMS} terms")
    return quotient


def _cited(node) -> set[str]:
    if isinstance(node, dict):
        found = {node["id"]} if node.get("rule") == "lemma" else set()
        return found.union(*map(_cited, node.values()))
    if isinstance(node, list):
        return set().union(*map(_cited, node))
    return set()


@dataclass(frozen=True)
class Entry:
    """One lemma record with its statement parsed.

    `base` is set for a multiplied lemma (sum of its variables' squares) * f, and is f: the
    polynomial `use_cancel` subtracts. `cites` holds the lemma ids its own proof uses.
    """

    record: dict
    variables: tuple[str, ...]
    target: Polynomial
    base: Polynomial | None
    cites: frozenset[str]

    @property
    def id(self) -> str:
        return self.record["id"]

    @property
    def claim(self) -> Statement:
        return Statement(self.variables, self.target)


def entry(record: dict) -> Entry:
    claim = statement(record["statement"])
    arity = len(claim.variables)
    sphere = {tuple(2 * (j == i) for j in range(arity)): Fraction(1) for i in range(arity)}
    return Entry(record, claim.variables, claim.target, divide(claim.target, sphere, Budget()),
                 frozenset(_cited(record["proof"])))


@dataclass(frozen=True)
class Library:
    """Lemmas in slot order. A lemma may cite only lemmas in earlier slots."""

    entries: tuple[Entry, ...]

    def __post_init__(self):
        if len(self.entries) > MAX_SLOTS:
            raise ValueError(f"a library holds at most {MAX_SLOTS} lemmas")
        earlier: set[str] = set()
        for lemma in self.entries:
            if lemma.id in earlier or not lemma.cites <= earlier:
                raise ValueError(f"lemma {lemma.id[:12]} repeats or cites a later lemma")
            earlier.add(lemma.id)

    @classmethod
    def from_bases(cls, bases) -> "Library":
        """The lemma pairs of `bases` in order, each multiplied then affine."""
        return cls(tuple(entry(lemma.record()) for base in bases
                         for lemma in (base.multiplied, base.affine)))

    @classmethod
    def from_view(cls, view: View) -> "Library":
        """The active lemmas of an ontology view, in log order."""
        return cls(tuple(map(entry, view.lemmas())))

    @property
    def claims(self) -> dict[str, Statement]:
        """Each lemma's statement by id, as the kernel's rules take lemmas."""
        return {lemma.id: lemma.claim for lemma in self.entries}

    def slot(self, identifier: str) -> int:
        for index, lemma in enumerate(self.entries):
            if lemma.id == identifier:
                return index
        raise KeyError(identifier)

    def records(self, slots) -> list[dict]:
        """Records for the given slots and every lemma they cite, in slot order."""
        needed = {self.entries[s].id for s in slots}
        for lemma in reversed(self.entries):
            if lemma.id in needed:
                needed |= lemma.cites
        return [lemma.record for lemma in self.entries if lemma.id in needed]


def standard() -> Library:
    """The evaluation library: the standing lemmas of the ontology, which are Motzkin, Choi-Lam
    and Robinson, each multiplied then affine."""
    return Library.from_view(standing.view())
