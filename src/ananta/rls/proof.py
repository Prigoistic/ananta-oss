"""Recursive positivity proofs: a typed rule language checked with exact arithmetic.

Each node concludes `poly >= 0` (or `poly > 0` when `strict`) for every real assignment.
Lemmas are content-addressed statements whose proofs are replayed in the same request,
so a conclusion never rests on an unchecked fact.
"""

import re
from dataclasses import dataclass, field
from fractions import Fraction

from . import gram
from .polynomial import (
    Budget,
    LimitExceeded,
    Polynomial,
    add,
    compose,
    constant,
    encode,
    multiply,
    polynomial,
    rational,
    residual_terms,
    scale,
    square,
)
from .statement import Statement, fields, statement

MAX_DEPTH = 32
MAX_NODES = 2048
MAX_LEMMAS = 64
LEMMA_ID = re.compile(r"[0-9a-f]{64}")


class Rejected(Exception):
    """A well-formed proof whose reasoning fails at `path`."""

    def __init__(self, rule: str, path: str, **details):
        super().__init__(rule)
        self.rule, self.path, self.details = rule, path, details


@dataclass(frozen=True)
class Fact:
    poly: Polynomial
    strict: bool


@dataclass
class Scope:
    arity: int
    lemmas: dict[str, Statement]
    budget: Budget
    used: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Sq:
    factor: Polynomial

    def conclude(self, scope: Scope, path: str) -> Fact:
        return Fact(square(self.factor, scope.budget), False)


@dataclass(frozen=True)
class Const:
    value: Fraction

    def conclude(self, scope: Scope, path: str) -> Fact:
        if self.value < 0:
            raise Rejected("proof.negative_constant", path, value=encode(self.value))
        return Fact(constant(self.value, scope.arity), self.value > 0)


@dataclass(frozen=True)
class Scale:
    weight: Fraction
    of: "Node"

    def conclude(self, scope: Scope, path: str) -> Fact:
        if self.weight < 0:
            raise Rejected("proof.negative_weight", path, weight=encode(self.weight))
        inner = self.of.conclude(scope, f"{path}.of")
        return Fact(scale(inner.poly, self.weight), inner.strict and self.weight > 0)


@dataclass(frozen=True)
class Add:
    of: tuple["Node", ...]

    def conclude(self, scope: Scope, path: str) -> Fact:
        facts = [node.conclude(scope, f"{path}.of[{i}]") for i, node in enumerate(self.of)]
        total = {}
        for fact in facts:
            total = add(total, fact.poly)
        return Fact(total, any(fact.strict for fact in facts))


@dataclass(frozen=True)
class Mul:
    of: tuple["Node", ...]

    def conclude(self, scope: Scope, path: str) -> Fact:
        facts = [node.conclude(scope, f"{path}.of[{i}]") for i, node in enumerate(self.of)]
        product = constant(Fraction(1), scope.arity)
        for fact in facts:
            product = multiply(product, fact.poly, scope.budget)
        return Fact(product, all(fact.strict for fact in facts))


@dataclass(frozen=True)
class Lemma:
    identifier: str
    mapping: dict[str, Polynomial]

    def conclude(self, scope: Scope, path: str) -> Fact:
        lemma = scope.lemmas.get(self.identifier)
        if lemma is None:
            raise Rejected("proof.unknown_lemma", path, id=self.identifier)
        if set(self.mapping) != set(lemma.variables):
            raise Rejected("proof.bad_substitution", path, expected=list(lemma.variables))
        scope.used.add(self.identifier)
        substitution = [self.mapping[name] for name in lemma.variables]
        return Fact(compose(lemma.target, substitution, scope.arity, scope.budget), False)


@dataclass(frozen=True)
class Cancel:
    multiplier: "Node"
    of: "Node"
    quotient: Polynomial

    def conclude(self, scope: Scope, path: str) -> Fact:
        positive = self.multiplier.conclude(scope, f"{path}.multiplier")
        if not positive.strict:
            raise Rejected("proof.multiplier_not_strict", f"{path}.multiplier")
        inner = self.of.conclude(scope, f"{path}.of")
        product = multiply(positive.poly, self.quotient, scope.budget)
        difference = add(inner.poly, scale(product, Fraction(-1)))
        if difference:
            raise Rejected("proof.quotient_mismatch", path, residual=residual_terms(difference))
        return Fact(self.quotient, inner.strict)


@dataclass(frozen=True)
class GramForm:
    certificate: gram.Gram

    def conclude(self, scope: Scope, path: str) -> Fact:
        factored = self.certificate.decompose(scope.budget)
        if isinstance(factored, gram.Indefinite):
            raise Rejected("gram.not_psd", path, **factored.details())
        return Fact(self.certificate.form(scope.budget), False)


Node = Sq | Const | Scale | Add | Mul | Lemma | Cancel | GramForm


class _Parser:
    def __init__(self):
        self.nodes = 0

    def node(self, record, arity: int, path: str, depth: int = 0) -> Node:
        if depth > MAX_DEPTH:
            raise LimitExceeded(f"proof deeper than {MAX_DEPTH}")
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise LimitExceeded(f"more than {MAX_NODES} proof nodes")
        rule = record.get("rule") if type(record) is dict else None
        parse = self.RULES.get(rule) if type(rule) is str else None
        if parse is None:
            raise ValueError(f"{path} must be an object with rule {', '.join(self.RULES)}")
        return parse(self, record, arity, path, depth + 1)

    def _children(self, record, key, arity, path, depth):
        children = record[key]
        if type(children) is not list or not children:
            raise ValueError(f"{path}.{key} must be a nonempty list")
        return tuple(self.node(child, arity, f"{path}.{key}[{i}]", depth)
                     for i, child in enumerate(children))

    def _sq(self, record, arity, path, depth):
        fields(record, ("rule", "factor"), path)
        return Sq(polynomial(record["factor"], arity))

    def _const(self, record, arity, path, depth):
        fields(record, ("rule", "value"), path)
        return Const(rational(record["value"]))

    def _scale(self, record, arity, path, depth):
        fields(record, ("rule", "weight", "of"), path)
        inner = self.node(record["of"], arity, f"{path}.of", depth)
        return Scale(rational(record["weight"]), inner)

    def _add(self, record, arity, path, depth):
        fields(record, ("rule", "of"), path)
        return Add(self._children(record, "of", arity, path, depth))

    def _mul(self, record, arity, path, depth):
        fields(record, ("rule", "of"), path)
        return Mul(self._children(record, "of", arity, path, depth))

    def _lemma(self, record, arity, path, depth):
        fields(record, ("rule", "id", "map"), path)
        identifier, mapping = record["id"], record["map"]
        if type(identifier) is not str or not LEMMA_ID.fullmatch(identifier):
            raise ValueError(f"{path}.id must be a lemma's 64-digit lowercase SHA-256")
        if type(mapping) is not dict or any(type(name) is not str for name in mapping):
            raise ValueError(f"{path}.map must send lemma variable names to polynomials")
        return Lemma(identifier, {name: polynomial(terms, arity)
                                  for name, terms in mapping.items()})

    def _cancel(self, record, arity, path, depth):
        fields(record, ("rule", "multiplier", "of", "quotient"), path)
        return Cancel(self.node(record["multiplier"], arity, f"{path}.multiplier", depth),
                      self.node(record["of"], arity, f"{path}.of", depth),
                      polynomial(record["quotient"], arity))

    def _gram(self, record, arity, path, depth):
        fields(record, ("rule", "basis", "matrix"), path)
        return GramForm(gram.parse(record["basis"], record["matrix"], arity))

    RULES = {"sq": _sq, "const": _const, "scale": _scale, "add": _add, "mul": _mul,
             "lemma": _lemma, "cancel": _cancel, "gram": _gram}


RULE_NAMES = tuple(_Parser.RULES)


def _prove(claim: Statement, proof: Node, lemmas: dict[str, Statement], budget: Budget,
           path: str) -> set[str]:
    scope = Scope(len(claim.variables), lemmas, budget)
    fact = proof.conclude(scope, path)
    difference = add(claim.target, scale(fact.poly, Fraction(-1)))
    if difference:
        raise Rejected("proof.identity_mismatch", path, residual=residual_terms(difference))
    return scope.used


def parse(goal: Statement, lemma_records,
          tree_record) -> tuple[list[tuple[str, Statement, Node]], Node]:
    """Parse the lemma bundle and the goal's tree without checking any reasoning."""
    if type(lemma_records) is not list:
        raise ValueError("lemmas must be a list")
    if len(lemma_records) > MAX_LEMMAS:
        raise LimitExceeded(f"more than {MAX_LEMMAS} lemmas")
    parser = _Parser()
    parsed = []
    for index, record in enumerate(lemma_records):
        path = f"lemmas[{index}]"
        fields(record, ("id", "statement", "proof"), path)
        claim = statement(record["statement"])
        identifier = claim.identifier()
        if record["id"] != identifier:
            raise ValueError(f"{path}.id does not match its statement")
        if any(identifier == earlier for earlier, _, _ in parsed):
            raise ValueError(f"{path}.id repeats an earlier lemma")
        parsed.append((identifier, claim, parser.node(record["proof"], len(claim.variables),
                                                      f"{path}.proof")))
    return parsed, parser.node(tree_record, len(goal.variables), "tree")


def check(goal: Statement, lemma_records, tree_record) -> list[str]:
    """Return the sorted lemma ids the goal transitively depends on, or raise."""
    parsed, tree = parse(goal, lemma_records, tree_record)
    budget = Budget()
    available: dict[str, Statement] = {}
    closure: dict[str, set[str]] = {}
    for index, (identifier, claim, proof) in enumerate(parsed):
        used = _prove(claim, proof, available, budget, f"lemmas[{index}].proof")
        closure[identifier] = used.union(*(closure[u] for u in used))
        available[identifier] = claim
    used = _prove(goal, tree, available, budget, "tree")
    return sorted(used.union(*(closure[u] for u in used)))
