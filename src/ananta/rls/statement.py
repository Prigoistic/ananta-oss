"""Frozen statements: universally quantified nonnegativity of a rational polynomial."""

import hashlib
import json
from dataclasses import dataclass

from .polynomial import LimitExceeded, Polynomial, polynomial, terms_of

KIND = "forall_real_nonnegative"
MAX_VARIABLES = 16


def canonical(value) -> str:
    """The one JSON text of a value, which every content address hashes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def fields(record, names, label):
    if type(record) is not dict or len(record) != len(names) or record.keys() != set(names):
        raise ValueError(f"{label} must contain exactly {', '.join(names)}")


@dataclass(frozen=True)
class Statement:
    variables: tuple[str, ...]
    target: Polynomial

    def record(self) -> dict:
        return {"kind": KIND, "variables": list(self.variables), "terms": terms_of(self.target)}

    def identifier(self) -> str:
        return digest(self.record())


def statement(problem) -> Statement:
    fields(problem, ("kind", "variables", "terms"), "problem")
    if problem["kind"] != KIND:
        raise ValueError(f"only {KIND} is supported")
    names = problem["variables"]
    if type(names) is not list or not names:
        raise ValueError("supply a nonempty ordered list of variables")
    if len(names) > MAX_VARIABLES:
        raise LimitExceeded(f"more than {MAX_VARIABLES} variables")
    if any(type(name) is not str or len(name) > 64 or not name.isascii()
           or not name.isidentifier() for name in names):
        raise ValueError("use ASCII variable identifiers of length 1 to 64")
    if len(names) != len(set(names)):
        raise ValueError("duplicate variable name")
    return Statement(tuple(names), polynomial(problem["terms"], len(names)))
