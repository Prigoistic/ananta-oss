"""Lean 4 statements of RLS v2 requests, read from the raw request JSON.

The Lean replay proves these statements with proofs rendered from the Python kernel's parse
of the evidence. This module shares no code with the kernel (its imports are checked by
tests/test_rls_lean_statement.py), so a kernel bug in reading a statement or computing a
content address cannot change what Lean is asked to prove.

A request becomes one theorem per lemma, named `L_` + the SHA-256 of the lemma's canonical
statement, then `goal`, each `∀ v0 … v(n-1) : ℝ, 0 ≤ p` with exact rational coefficients.
"""

import hashlib
import json
from dataclasses import dataclass
from math import gcd

VERSION = "ananta.rls.v2"
RELATION = {"forall_real_nonnegative": "≤"}

Term = tuple[tuple[int, ...], tuple[int, int]]


class Malformed(ValueError):
    """The request has no Lean statement."""


def _exactly(record, keys: tuple[str, ...], label: str) -> None:
    if type(record) is not dict or set(record) != set(keys):
        raise Malformed(f"{label} must have exactly the keys {', '.join(keys)}")


def _integer(value, label: str) -> int:
    if type(value) is not int:
        raise Malformed(f"{label} must be an integer")
    return value


def _coefficient(pair) -> tuple[int, int]:
    if type(pair) is not list or len(pair) != 2:
        raise Malformed("write each coefficient as [numerator, denominator]")
    numerator, denominator = _integer(pair[0], "numerator"), _integer(pair[1], "denominator")
    if denominator <= 0:
        raise Malformed("denominator must be positive")
    common = gcd(numerator, denominator)
    return numerator // common, denominator // common


def _monomial(term: Term) -> str:
    powers, (numerator, denominator) = term
    factors = [f"({numerator} : ℝ)" if denominator == 1
               else f"({numerator} / {denominator} : ℝ)"]
    factors += [f"v{i}" if power == 1 else f"v{i} ^ {power}"
                for i, power in enumerate(powers) if power]
    return " * ".join(factors)


@dataclass(frozen=True)
class _Problem:
    kind: str
    variables: tuple[str, ...]
    terms: tuple[Term, ...]

    def address(self) -> str:
        record = {"kind": self.kind, "variables": list(self.variables),
                  "terms": [[list(powers), list(c)] for powers, c in self.terms]}
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def theorem(self, name: str) -> str:
        binders = " ".join(f"v{i}" for i in range(len(self.variables)))
        polynomial = " + ".join(map(_monomial, self.terms)) or "(0 : ℝ)"
        return f"theorem {name} ({binders} : ℝ) : 0 {RELATION[self.kind]} {polynomial}"


def _problem(record) -> _Problem:
    _exactly(record, ("kind", "variables", "terms"), "problem")
    kind, names, terms = record["kind"], record["variables"], record["terms"]
    if type(kind) is not str or kind not in RELATION:
        raise Malformed(f"problem kind must be one of {', '.join(RELATION)}")
    if (type(names) is not list or not names
            or any(type(name) is not str or len(name) > 64 or not name.isascii()
                   or not name.isidentifier() for name in names)
            or len(set(names)) != len(names)):
        raise Malformed("variables must be distinct ASCII identifiers of length 1 to 64")
    if type(terms) is not list:
        raise Malformed("terms must be a list of [exponents, coefficient]")
    parsed = {}
    for term in terms:
        if type(term) is not list or len(term) != 2:
            raise Malformed("write each term as [exponents, coefficient]")
        powers, coefficient = term
        if (type(powers) is not list or len(powers) != len(names)
                or any(_integer(power, "exponent") < 0 for power in powers)):
            raise Malformed("give one nonnegative integer exponent per variable")
        if tuple(powers) in parsed:
            raise Malformed("repeated exponent vector")
        parsed[tuple(powers)] = _coefficient(coefficient)
    return _Problem(kind, tuple(names), tuple(sorted(t for t in parsed.items() if t[1][0])))


def statements(request) -> list[tuple[str, str]]:
    """(name, Lean statement) of each lemma theorem in bundle order, then of the goal."""
    _exactly(request, ("version", "problem", "evidence"), "request")
    if request["version"] != VERSION:
        raise Malformed(f"version must be {VERSION}")
    evidence = request["evidence"]
    if type(evidence) is not dict or evidence.get("kind") not in ("proof", "gram"):
        raise Malformed("only proof and gram evidence has a Lean replay")
    if evidence["kind"] == "gram":
        _exactly(evidence, ("kind", "basis", "matrix"), "gram evidence")
        lemmas = []
    else:
        _exactly(evidence, ("kind", "lemmas", "tree"), "proof evidence")
        lemmas = evidence["lemmas"]
        if type(lemmas) is not list:
            raise Malformed("lemmas must be a list")
    theorems = []
    for index, record in enumerate(lemmas):
        _exactly(record, ("id", "statement", "proof"), f"lemmas[{index}]")
        lemma = _problem(record["statement"])
        address = lemma.address()
        if record["id"] != address:
            raise Malformed(f"lemmas[{index}].id is not the SHA-256 of its statement")
        name = f"L_{address}"
        if any(name == earlier for earlier, _ in theorems):
            raise Malformed(f"lemmas[{index}] repeats an earlier lemma")
        theorems.append((name, lemma.theorem(name)))
    return [*theorems, ("goal", _problem(request["problem"]).theorem("goal"))]
