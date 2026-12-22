"""Version 2 of the exact RLS protocol: certificates, counterexamples and proof trees."""

from fractions import Fraction

from . import gram, proof
from .polynomial import (
    Budget,
    LimitExceeded,
    add,
    encode,
    evaluate,
    integer,
    polynomial,
    rational,
    residual,
    residual_terms,
    scale,
)
from .statement import fields, statement

VERSION = "ananta.rls.v2"
MAX_SQUARES = 64
MAX_PROBES = 8


def _point(record, names):
    fields(record, names, "point")
    return tuple(rational(record[name]) for name in names)


def _squares(records, arity):
    if type(records) is not list:
        raise ValueError("squares must be a list")
    if len(records) > MAX_SQUARES:
        raise LimitExceeded(f"more than {MAX_SQUARES} squares")
    squares = []
    for record in records:
        fields(record, ("weight", "terms"), "square")
        squares.append((rational(record["weight"]), polynomial(record["terms"], arity)))
    return squares


def _result(status, rule, verdict="UNKNOWN", **details):
    return {"version": VERSION, "verdict": verdict, "status": status, "rule": rule, **details}


def _counterexample(target, point):
    value = evaluate(target, point)
    if value < 0:
        return _result("CHECKED", "target.negative_at_point", "REFUTED", value=encode(value))
    return _result("INVALID", "target.nonnegative_at_point", value=encode(value))


def _certificate(names, target, evidence):
    partial = evidence["kind"] == "partial"
    if partial:
        fields(evidence, ("kind", "squares", "remaining", "probes"), "partial evidence")
        remaining = integer(evidence["remaining"], "remaining")
        if remaining < 0:
            raise ValueError("remaining must be nonnegative")
        probes = evidence["probes"]
        if type(probes) is not list:
            raise ValueError("probes must be a list of points")
        if len(probes) > MAX_PROBES:
            raise LimitExceeded(f"more than {MAX_PROBES} probes")
        points = [_point(p, names) for p in probes]
    else:
        fields(evidence, ("kind", "squares"), "SOS evidence")

    squares = _squares(evidence["squares"], len(names))
    for index, (weight, _) in enumerate(squares):
        if weight < 0:
            return _result("INVALID", "sos.negative_weight", index=index, weight=encode(weight))
    difference = residual(target, squares, Budget())
    if not difference:
        return _result("CHECKED", "sos.exact_identity", "PROVED", residual=[])
    terms = residual_terms(difference)
    if not partial:
        return _result("INVALID", "sos.identity_mismatch", residual=terms)
    if remaining == 0:
        return _result("INCOMPLETE", "partial.no_slots", residual=terms, blocked=True)
    for index, point in enumerate(points):
        value = evaluate(difference, point)
        if value < 0:
            return _result("INCOMPLETE", "partial.negative_residual", residual=terms,
                           blocked=True, probe=index, value=encode(value))
    return _result("INCOMPLETE", "partial.open", residual=terms, blocked=False)


def _gram(names, target, evidence):
    fields(evidence, ("kind", "basis", "matrix"), "gram evidence")
    certificate = gram.parse(evidence["basis"], evidence["matrix"], len(names))
    budget = Budget()
    difference = add(target, scale(certificate.form(budget), Fraction(-1)))
    if difference:
        return _result("INVALID", "gram.identity_mismatch", residual=residual_terms(difference))
    factored = certificate.decompose(budget)
    if isinstance(factored, gram.Indefinite):
        return _result("INVALID", "gram.not_psd", **factored.details())
    return _result("CHECKED", "gram.exact_identity", "PROVED", residual=[])


def _proof(goal, evidence):
    fields(evidence, ("kind", "lemmas", "tree"), "proof evidence")
    try:
        dependencies = proof.check(goal, evidence["lemmas"], evidence["tree"])
    except proof.Rejected as exc:
        return _result("INVALID", exc.rule, path=exc.path, **exc.details)
    return _result("CHECKED", "proof.exact_identity", "PROVED", dependencies=dependencies)


def check_request(request: dict) -> dict:
    """Check one versioned record. Only checked evidence can decide a goal."""
    try:
        fields(request, ("version", "problem", "evidence"), "request")
        if request["version"] != VERSION:
            raise ValueError(f"expected version {VERSION}")
        goal = statement(request["problem"])
        evidence = request["evidence"]
        if type(evidence) is not dict:
            raise ValueError("evidence must be an object")
        kind = evidence.get("kind")
        if kind == "counterexample":
            fields(evidence, ("kind", "point"), "counterexample")
            return _counterexample(goal.target, _point(evidence["point"], goal.variables))
        if kind in ("sos", "partial"):
            return _certificate(goal.variables, goal.target, evidence)
        if kind == "gram":
            return _gram(goal.variables, goal.target, evidence)
        if kind == "proof":
            return _proof(goal, evidence)
        raise ValueError("expected evidence kind sos, partial, gram, counterexample or proof")
    except LimitExceeded as exc:
        return _result("RESOURCE_LIMIT", "request.limit", reason=str(exc))
    except ValueError as exc:
        return _result("MALFORMED", "request.format", reason=str(exc))


def check_candidate(problem: dict, squares: list) -> dict:
    """Check an entire proposed weighted sum of squares."""
    return check_request({"version": VERSION, "problem": problem,
                          "evidence": {"kind": "sos", "squares": squares}})


def check_counterexample(problem: dict, point: dict) -> dict:
    """Check whether a rational point makes the original polynomial negative."""
    return check_request({"version": VERSION, "problem": problem,
                          "evidence": {"kind": "counterexample", "point": point}})


def inspect_partial(problem: dict, squares: list, *, remaining: int, probes=None) -> dict:
    """Check an append-only branch. An open branch has no guarantee of completion."""
    evidence = {"kind": "partial", "squares": squares, "remaining": remaining,
                "probes": [] if probes is None else probes}
    return check_request({"version": VERSION, "problem": problem, "evidence": evidence})


def check_gram(problem: dict, basis: list, matrix: list) -> dict:
    """Check p = zᵀQz for the monomial basis z and a symmetric rational PSD matrix Q."""
    return check_request({"version": VERSION, "problem": problem,
                          "evidence": {"kind": "gram", "basis": basis, "matrix": matrix}})


def check_proof(problem: dict, tree: dict, lemmas=()) -> dict:
    """Check a recursive proof tree; `lemmas` are replayed in order before the goal."""
    return check_request({"version": VERSION, "problem": problem,
                          "evidence": {"kind": "proof", "lemmas": list(lemmas), "tree": tree}})


def lemma_id(problem: dict) -> str:
    """Content address of a statement, used to cite it as a lemma."""
    return statement(problem).identifier()
