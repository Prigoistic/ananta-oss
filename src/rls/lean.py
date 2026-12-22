"""Replay RLS v2 proof trees as structural Lean 4 + Mathlib proofs and audit their axioms.

Each lemma becomes a theorem over ℝ quantified over its variables, and each proof node
becomes one `have` whose term mirrors the rule: `sq_nonneg`, `mul_nonneg`, `add_nonneg`,
lemma instantiation, and `nonneg_of_mul_nonneg_right` for cancel. A `gram` node, and a
request with gram evidence, becomes the weighted squares of its exact LDLᵀ factorization,
whose positive pivots carry the PSD argument. `ring` only closes the exact identities the
Python kernel checks by expansion.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from . import gram
from .checker import VERSION, check_request, lemma_id
from .polynomial import Budget, encode, terms_of

PROJECT = Path(__file__).resolve().parents[2] / "formal" / "AnantaFormal"
MATHLIB_BUILD = Path(".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean")
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
HEADER = ("import Mathlib\n\nset_option maxHeartbeats 4000000\nset_option maxRecDepth 16384\n"
          "set_option linter.unusedVariables false\n")
AXIOMS = re.compile(r"'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)")


class LeanUnavailable(RuntimeError):
    """`lake` or the AnantaFormal project is missing."""


@dataclass(frozen=True)
class Block:
    label: str
    text: str
    theorems: tuple[str, ...]


@dataclass(frozen=True)
class Verdict:
    label: str
    accepted: bool
    errors: tuple[str, ...]
    axioms: frozenset[str]

    def record(self) -> dict:
        return {"label": self.label, "accepted": self.accepted, "errors": list(self.errors),
                "axioms": sorted(self.axioms)}


def _real(pair) -> str:
    numerator, denominator = pair
    return f"({numerator} : ℝ)" if denominator == 1 else f"({numerator}/{denominator} : ℝ)"


def _poly(terms, names) -> str:
    if not terms:
        return "(0 : ℝ)"
    rendered = []
    for powers, coefficient in terms:
        factors = [_real(coefficient)]
        for name, power in zip(names, powers, strict=True):
            if power:
                factors.append(name if power == 1 else f"{name}^{power}")
        rendered.append(" * ".join(factors))
    return "(" + " + ".join(rendered) + ")"


def _variables(arity: int) -> list[str]:
    return [f"v{i}" for i in range(arity)]


def _lemma_name(identifier: str) -> str:
    return f"L_{identifier}"


class _Tactics:
    def __init__(self, names: list[str], lemmas: dict[str, dict]):
        self.names, self.lemmas, self.lines = names, lemmas, []

    def _have(self, expr: str, strict: bool, proof: str) -> tuple[str, str, bool]:
        hypothesis = f"h{len(self.lines)}"
        relation = "<" if strict else "≤"
        self.lines.append(f"  have {hypothesis} : 0 {relation} {expr} := {proof}")
        return hypothesis, expr, strict

    @staticmethod
    def _le(hypothesis: str, strict: bool) -> str:
        return f"{hypothesis}.le" if strict else hypothesis

    def node(self, record) -> tuple[str, str, bool]:
        return getattr(self, "_" + record["rule"])(record)

    def _sq(self, record):
        return self._have(f"{_poly(record['factor'], self.names)}^2", False, "sq_nonneg _")

    def _const(self, record):
        numerator, _ = record["value"]
        return self._have(_real(record["value"]), numerator > 0, "by norm_num")

    def _scale(self, record):
        hypothesis, expr, strict = self.node(record["of"])
        weight = _real(record["weight"])
        product = f"({weight} * {expr})"
        if strict and record["weight"][0] > 0:
            return self._have(product, True, f"mul_pos (by norm_num) {hypothesis}")
        return self._have(product, False,
                          f"mul_nonneg (by norm_num) {self._le(hypothesis, strict)}")

    def _add(self, record):
        hypothesis, expr, strict = self.node(record["of"][0])
        for child in record["of"][1:]:
            other, other_expr, other_strict = self.node(child)
            if strict and other_strict:
                proof = f"add_pos {hypothesis} {other}"
            elif strict:
                proof = f"add_pos_of_pos_of_nonneg {hypothesis} {other}"
            elif other_strict:
                proof = f"add_pos_of_nonneg_of_pos {hypothesis} {other}"
            else:
                proof = f"add_nonneg {hypothesis} {other}"
            hypothesis, expr, strict = self._have(f"({expr} + {other_expr})",
                                                  strict or other_strict, proof)
        return hypothesis, expr, strict

    def _mul(self, record):
        hypothesis, expr, strict = self.node(record["of"][0])
        for child in record["of"][1:]:
            other, other_expr, other_strict = self.node(child)
            if strict and other_strict:
                proof = f"mul_pos {hypothesis} {other}"
            else:
                proof = (f"mul_nonneg {self._le(hypothesis, strict)} "
                         f"{self._le(other, other_strict)}")
            hypothesis, expr, strict = self._have(f"({expr} * {other_expr})",
                                                  strict and other_strict, proof)
        return hypothesis, expr, strict

    def _lemma(self, record):
        statement = self.lemmas[record["id"]]
        arguments = [_poly(record["map"][name], self.names) for name in statement["variables"]]
        expr = _poly(statement["terms"], arguments)
        return self._have(expr, False, " ".join([_lemma_name(record["id"]), *arguments]))

    def _gram(self, record):
        factored = gram.parse(record["basis"], record["matrix"], len(self.names)).decompose(
            Budget())
        if isinstance(factored, gram.Indefinite):
            raise ValueError("an indefinite Gram matrix has no Lean replay")
        if not factored:
            return self.node({"rule": "const", "value": [0, 1]})
        return self.node({"rule": "add", "of": [
            {"rule": "scale", "weight": encode(weight),
             "of": {"rule": "sq", "factor": terms_of(factor)}}
            for weight, factor in factored]})

    def _cancel(self, record):
        positive, multiplier, _ = self.node(record["multiplier"])
        inner, inner_expr, inner_strict = self.node(record["of"])
        quotient = _poly(record["quotient"], self.names)
        product, _, _ = self._have(f"({multiplier} * {quotient})", inner_strict,
                                   f"{inner}.trans_eq (by ring)")
        if inner_strict:
            return self._have(quotient, True, f"pos_of_mul_pos_right {product} {positive}.le")
        return self._have(quotient, False, f"nonneg_of_mul_nonneg_right {product} {positive}")


def _theorem(name: str, problem: dict, tree: dict, lemmas: dict[str, dict]) -> str:
    names = _variables(len(problem["variables"]))
    tactics = _Tactics(names, lemmas)
    hypothesis, _, strict = tactics.node(tree)
    statement = _poly(problem["terms"], names)
    return "\n".join([f"theorem {name} ({' '.join(names)} : ℝ) : 0 ≤ {statement} := by",
                      *tactics.lines,
                      f"  exact {_Tactics._le(hypothesis, strict)}.trans_eq (by ring)", ""])


def lean_block(label: str, request: dict) -> Block:
    """Render a request as a namespaced Lean block without consulting the Python kernel."""
    namespace = f"R{re.sub(r'[^0-9A-Za-z]', '_', label)}"
    evidence = request["evidence"]
    if evidence["kind"] == "gram":
        evidence = {"lemmas": [], "tree": {"rule": "gram", "basis": evidence["basis"],
                                           "matrix": evidence["matrix"]}}
    lemmas: dict[str, dict] = {}
    parts, theorems = [f"namespace {namespace}\n"], []
    for lemma in evidence["lemmas"]:
        name = _lemma_name(lemma["id"])
        parts.append(_theorem(name, lemma["statement"], lemma["proof"], lemmas))
        lemmas[lemma["id"]] = lemma["statement"]
        theorems.append(name)
    parts.append(_theorem("goal", request["problem"], evidence["tree"], lemmas))
    theorems.append("goal")
    qualified = tuple(f"{namespace}.{name}" for name in theorems)
    parts.extend(f"#print axioms {name}" for name in qualified)
    parts.append(f"\nend {namespace}\n")
    return Block(label, "\n".join(parts), qualified)


def lake_path() -> str:
    lake = shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake")
    if not Path(lake).exists() or not (PROJECT / "lakefile.toml").exists():
        raise LeanUnavailable(f"need `lake` on PATH and a Lean project at {PROJECT}")
    if not (PROJECT / MATHLIB_BUILD).exists():
        raise LeanUnavailable(f"Mathlib is not built: run `lake exe cache get` in {PROJECT}")
    return lake


def _run_file(blocks: list[Block], timeout: float) -> list[Verdict]:
    lake = lake_path()
    text, spans, line = [HEADER], [], HEADER.count("\n") + 1
    for block in blocks:
        start = line
        text.append(block.text)
        line += block.text.count("\n")
        spans.append((start, line))
    scratch = PROJECT / ".lake" / "rls-replay"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        path = Path(directory) / "Replay.lean"
        path.write_text("".join(text), encoding="utf-8")
        proc = subprocess.run([lake, "env", "lean", "--json", str(path)], cwd=PROJECT,
                              capture_output=True, text=True, timeout=timeout)
    errors: list[list[str]] = [[] for _ in blocks]
    axioms: dict[str, frozenset[str]] = {}
    stray = []
    for raw in proc.stdout.splitlines():
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            stray.append(raw)
            continue
        found = AXIOMS.search(message["data"]) if message["severity"] == "information" else None
        if found:
            axioms[found.group(1)] = frozenset(
                a.strip() for a in (found.group(2) or "").split(",") if a.strip())
        if message["severity"] != "error":
            continue
        row = message["pos"]["line"]
        owners = [i for i, (start, end) in enumerate(spans) if start <= row < end]
        if owners:
            errors[owners[0]].append(f"line {row}: {message['data']}")
        else:
            stray.append(message["data"])
    if stray or (proc.returncode != 0 and not any(errors)):
        detail = "; ".join(stray) or proc.stderr.strip() or f"lean exited {proc.returncode}"
        errors = [[*e, f"file: {detail}"] for e in errors]
    verdicts = []
    for block, block_errors in zip(blocks, errors, strict=True):
        used = frozenset().union(*(axioms.get(name, frozenset()) for name in block.theorems))
        missing = [name for name in block.theorems if name not in axioms]
        problems = [*block_errors, *(f"no axiom report for {name}" for name in missing)]
        if used - ALLOWED_AXIOMS:
            problems.append(f"disallowed axioms: {sorted(used - ALLOWED_AXIOMS)}")
        verdicts.append(Verdict(block.label, not problems, tuple(problems), used))
    return verdicts


def run_blocks(blocks: list[Block], *, batch: int = 50, jobs: int = 4,
               timeout: float = 1800) -> list[Verdict]:
    """Check blocks in Lean, `batch` per file and `jobs` files at a time."""
    chunks = [blocks[i:i + batch] for i in range(0, len(blocks), batch)]
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = pool.map(lambda chunk: _run_file(chunk, timeout), chunks)
        return [verdict for chunk in results for verdict in chunk]


def replay(requests: dict[str, dict], **options) -> dict[str, tuple[dict, Verdict | None]]:
    """Check each request in Python, then replay the proved ones in Lean."""
    python = {label: check_request(request) for label, request in requests.items()}
    proved = [label for label, result in python.items()
              if result["verdict"] == "PROVED"
              and requests[label]["evidence"]["kind"] in ("proof", "gram")]
    verdicts = run_blocks([lean_block(label, requests[label]) for label in proved], **options)
    lean = {verdict.label: verdict for verdict in verdicts}
    return {label: (python[label], lean.get(label)) for label in requests}


def tamper(request: dict) -> dict:
    """Add one to the goal's first coefficient, or a constant term to a zero goal."""
    problem = request["problem"]
    terms = [list(term) for term in problem["terms"]]
    if terms:
        powers, (numerator, denominator) = terms[0]
        terms[0] = [powers, [numerator + denominator, denominator]]
    else:
        terms = [[[0] * len(problem["variables"]), [1, 1]]]
    return dict(request, problem=dict(problem, terms=terms))


def _proof_request(variables, terms, tree, lemmas=()) -> dict:
    return {"version": VERSION,
            "problem": {"kind": "forall_real_nonnegative", "variables": variables,
                        "terms": terms},
            "evidence": {"kind": "proof", "lemmas": list(lemmas), "tree": tree}}


def _gram_node(squares) -> dict:
    """The Gram matrix Σ w uuᵀ of weighted squares, over the monomials they use."""
    vectors = [(Fraction(*w), {tuple(p): Fraction(*c) for p, c in factor})
               for w, factor in squares]
    basis = sorted({b for _, u in vectors for b in u})
    matrix = [[encode(sum((w * u.get(a, 0) * u.get(b, 0) for w, u in vectors), Fraction(0)))
               for b in basis] for a in basis]
    return {"rule": "gram", "basis": [list(b) for b in basis], "matrix": matrix}


def examples() -> dict[str, dict]:
    """The README identity, an AM-GM lemma instance, and Motzkin by a positive multiplier
    with its certificate given as squares and as a Gram matrix."""
    def sq(*terms):
        return {"rule": "sq", "factor": list(terms)}

    def scale(weight, of):
        return {"rule": "scale", "weight": weight, "of": of}

    amgm = {"kind": "forall_real_nonnegative", "variables": ["a", "b"],
            "terms": [[[2, 0], [1, 1]], [[1, 1], [-2, 1]], [[0, 2], [1, 1]]]}
    amgm_id = lemma_id(amgm)
    bundle = [{"id": amgm_id, "statement": amgm,
               "proof": sq([[1, 0], [1, 1]], [[0, 1], [-1, 1]])}]
    motzkin = [[[4, 2], [1, 1]], [[2, 4], [1, 1]], [[2, 2], [-3, 1]], [[0, 0], [1, 1]]]
    radius = {"rule": "add", "of": [{"rule": "const", "value": [1, 1]},
                                    sq([[1, 0], [1, 1]]), sq([[0, 1], [1, 1]])]}
    times_radius = [
        ([1, 1], [[[2, 1], [1, 1]], [[0, 1], [-1, 1]]]),
        ([1, 1], [[[1, 2], [1, 1]], [[1, 0], [-1, 1]]]),
        ([1, 1], [[[2, 2], [1, 1]], [[0, 0], [-1, 1]]]),
        ([1, 4], [[[1, 3], [1, 1]], [[3, 1], [-1, 1]]]),
        ([3, 4], [[[1, 3], [1, 1]], [[3, 1], [1, 1]], [[1, 1], [-2, 1]]]),
    ]
    squares = {"rule": "add", "of": [scale(w, sq(*factor)) for w, factor in times_radius]}
    return {
        "readme": _proof_request(["x"], [[[2], [1, 2]], [[1], [-1, 1]], [[0], [1, 2]]],
                                 scale([1, 2], sq([[1], [1, 1]], [[0], [-1, 1]]))),
        "amgm_instance": _proof_request(
            ["x", "y"], [[[4, 0], [1, 1]], [[2, 2], [-2, 1]], [[0, 4], [1, 1]]],
            {"rule": "lemma", "id": amgm_id,
             "map": {"a": [[[2, 0], [1, 1]]], "b": [[[0, 2], [1, 1]]]}}, bundle),
        "motzkin_cancel": _proof_request(
            ["x", "y"], motzkin,
            {"rule": "cancel", "multiplier": radius, "of": squares, "quotient": motzkin}),
        "motzkin_gram": _proof_request(
            ["x", "y"], motzkin,
            {"rule": "cancel", "multiplier": radius, "of": _gram_node(times_radius),
             "quotient": motzkin}),
    }


def selfcheck(**options) -> list[str]:
    """Return failures: each example must pass both checkers and fail Lean once tampered."""
    cases = examples()
    blocks = [lean_block(label, request) for label, request in cases.items()]
    blocks += [lean_block(f"{label}_tampered", tamper(request))
               for label, request in cases.items()]
    expected = {**dict.fromkeys(cases, True), **{f"{k}_tampered": False for k in cases}}
    failures = [f"python rejects {label}" for label, request in cases.items()
                if check_request(request)["verdict"] != "PROVED"]
    for verdict in run_blocks(blocks, **options):
        if verdict.accepted != expected[verdict.label]:
            failures.append(f"lean {'accepts' if verdict.accepted else 'rejects'} "
                            f"{verdict.label}: {verdict.errors[:1]}")
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.rls.lean", description=__doc__)
    parser.add_argument("request", nargs="?", type=Path, help="RLS v2 proof request (JSON)")
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args(argv)
    if args.selfcheck == (args.request is not None):
        parser.error("give a request file or --selfcheck")
    started = time.monotonic()
    if args.selfcheck:
        failures = selfcheck(timeout=args.timeout)
        print(json.dumps({"selfcheck": "FAILED" if failures else "PASSED",
                          "failures": failures,
                          "seconds": round(time.monotonic() - started, 1)}, indent=2))
        return 1 if failures else 0
    request = json.loads(args.request.read_text(encoding="utf-8"))
    python, lean = replay({"request": request}, timeout=args.timeout)["request"]
    print(json.dumps({"python": python, "lean": lean and lean.record(),
                      "seconds": round(time.monotonic() - started, 1)}, indent=2))
    return 0 if lean is not None and lean.accepted else 1


if __name__ == "__main__":
    sys.exit(main())
