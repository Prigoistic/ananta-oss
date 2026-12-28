"""Replay RLS v2 proof trees as structural Lean 4 + Mathlib proofs and audit their axioms.

Every theorem statement comes from `lean_statement`, which reads the raw request without
kernel code; every proof is rendered from the kernel's parse of the evidence, so Lean checks
the one against the other. Each proof node becomes one `have` whose term mirrors the rule:
`sq_nonneg`, `mul_nonneg`, `add_nonneg`, lemma instantiation, and
`nonneg_of_mul_nonneg_right` for cancel. A `gram` node, and a request with gram evidence,
becomes the weighted squares of its exact LDLᵀ factorization, whose positive pivots carry the
PSD argument. `ring` only closes exact identities the Python kernel checks by expansion.
"""

import argparse
import functools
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
from .lean_statement import Malformed, statements
from .polynomial import Budget, LimitExceeded, Polynomial, encode, terms_of
from .proof import Add, Cancel, Const, GramForm, Lemma, Mul, Node, Scale, Sq, parse
from .statement import Statement, statement

PROJECT = Path(__file__).resolve().parents[3] / "formal" / "AnantaFormal"
MATHLIB_BUILD = Path(".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean")
# Lean's limit is on resident memory. Linux counts all of Mathlib's 6.3 GB of mapped files in it,
# and macOS only the pages in use.
MEMORY_MB = 6_144 if sys.platform == "darwin" else 13_312
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
HEADER = ("import Mathlib\n\nset_option maxHeartbeats 4000000\nset_option maxRecDepth 16384\n"
          "set_option linter.unusedVariables false\n")
AXIOMS = re.compile(r"'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)")


class LeanUnavailable(RuntimeError):
    """`lake` or the AnantaFormal project is missing."""


class NoProof(ValueError):
    """The evidence has no Lean proof: the kernel cannot parse it, or it cites a lemma outside
    the bundle, maps other variables than the lemma's, or holds an indefinite Gram matrix."""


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
    def __init__(self, arity: int, lemmas: dict[str, Statement]):
        self.names, self.lemmas, self.lines = _variables(arity), lemmas, []

    def _have(self, expr: str, strict: bool, proof: str) -> tuple[str, str, bool]:
        hypothesis = f"h{len(self.lines)}"
        relation = "<" if strict else "≤"
        self.lines.append(f"  have {hypothesis} : 0 {relation} {expr} := {proof}")
        return hypothesis, expr, strict

    @staticmethod
    def _le(hypothesis: str, strict: bool) -> str:
        return f"{hypothesis}.le" if strict else hypothesis

    def _poly(self, poly: Polynomial) -> str:
        return _poly(terms_of(poly), self.names)

    def node(self, node: Node) -> tuple[str, str, bool]:
        return self.RULES[type(node)](self, node)

    def _sq(self, node: Sq):
        return self._have(f"{self._poly(node.factor)}^2", False, "sq_nonneg _")

    def _const(self, node: Const):
        return self._have(_real(encode(node.value)), node.value > 0, "by norm_num")

    def _scale(self, node: Scale):
        hypothesis, expr, strict = self.node(node.of)
        product = f"({_real(encode(node.weight))} * {expr})"
        if strict and node.weight > 0:
            return self._have(product, True, f"mul_pos (by norm_num) {hypothesis}")
        return self._have(product, False,
                          f"mul_nonneg (by norm_num) {self._le(hypothesis, strict)}")

    def _add(self, node: Add):
        hypothesis, expr, strict = self.node(node.of[0])
        for child in node.of[1:]:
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

    def _mul(self, node: Mul):
        hypothesis, expr, strict = self.node(node.of[0])
        for child in node.of[1:]:
            other, other_expr, other_strict = self.node(child)
            if strict and other_strict:
                proof = f"mul_pos {hypothesis} {other}"
            else:
                proof = (f"mul_nonneg {self._le(hypothesis, strict)} "
                         f"{self._le(other, other_strict)}")
            hypothesis, expr, strict = self._have(f"({expr} * {other_expr})",
                                                  strict and other_strict, proof)
        return hypothesis, expr, strict

    def _lemma(self, node: Lemma):
        claim = self.lemmas.get(node.identifier)
        if claim is None:
            raise NoProof(f"lemma {node.identifier} is not in the bundle")
        if set(node.mapping) != set(claim.variables):
            raise NoProof(f"lemma {node.identifier} maps {sorted(node.mapping)}, "
                          f"not its variables {sorted(claim.variables)}")
        arguments = [self._poly(node.mapping[name]) for name in claim.variables]
        instance = " ".join([_lemma_name(node.identifier), *arguments])
        return self._have(_poly(terms_of(claim.target), arguments), False,
                          f"({instance}).trans_eq (by ring)")

    def _gram(self, node: GramForm):
        factored = node.certificate.decompose(Budget())
        if isinstance(factored, gram.Indefinite):
            raise NoProof("an indefinite Gram matrix has no Lean replay")
        if not factored:
            return self.node(Const(Fraction(0)))
        return self.node(Add(tuple(Scale(weight, Sq(factor)) for weight, factor in factored)))

    def _cancel(self, node: Cancel):
        positive, multiplier, _ = self.node(node.multiplier)
        inner, _, inner_strict = self.node(node.of)
        quotient = self._poly(node.quotient)
        product, _, _ = self._have(f"({multiplier} * {quotient})", inner_strict,
                                   f"{inner}.trans_eq (by ring)")
        if inner_strict:
            return self._have(quotient, True, f"pos_of_mul_pos_right {product} {positive}.le")
        return self._have(quotient, False, f"nonneg_of_mul_nonneg_right {product} {positive}")

    RULES = {Sq: _sq, Const: _const, Scale: _scale, Add: _add, Mul: _mul, Lemma: _lemma,
             Cancel: _cancel, GramForm: _gram}


def _theorem(header: str, tactics: _Tactics, tree: Node) -> str:
    hypothesis, _, strict = tactics.node(tree)
    return "\n".join([f"{header} := by", *tactics.lines,
                      f"  exact {_Tactics._le(hypothesis, strict)}.trans_eq (by ring)", ""])


def lean_block(label: str, request: dict) -> Block:
    """A namespaced Lean block: `lean_statement`'s theorems, proved from the kernel's parse.

    Raises `Malformed` when the request has no Lean statement and `NoProof` when its evidence
    has no Lean proof.
    """
    theorems = statements(request)
    evidence = request["evidence"]
    try:
        goal = statement(request["problem"])
        if evidence["kind"] == "gram":
            arity = len(goal.variables)
            lemmas, tree = [], GramForm(gram.parse(evidence["basis"], evidence["matrix"], arity))
        else:
            lemmas, tree = parse(goal, evidence["lemmas"], evidence["tree"])
    except (ValueError, LimitExceeded) as exc:
        raise NoProof(str(exc)) from exc
    claims = {identifier: claim for identifier, claim, _ in lemmas}
    proofs = [*((claim, proof) for _, claim, proof in lemmas), (goal, tree)]
    namespace = f"R{re.sub(r'[^0-9A-Za-z]', '_', label)}"
    parts = [f"namespace {namespace}\n"]
    for (_, header), (claim, proof) in zip(theorems, proofs, strict=True):
        parts.append(_theorem(header, _Tactics(len(claim.variables), claims), proof))
    qualified = tuple(f"{namespace}.{name}" for name, _ in theorems)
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


@functools.cache
def _environment() -> dict[str, str]:
    """The environment `lake env` gives Lean. Lean then runs as a child of this process, not
    of lake, so the timeout that kills it leaves no Lean process running."""
    dump = "import json, os; print(json.dumps(dict(os.environ)))"
    proc = subprocess.run([lake_path(), "env", sys.executable, "-c", dump], cwd=PROJECT,
                          capture_output=True, text=True)
    if proc.returncode:
        raise LeanUnavailable(f"`lake env` failed in {PROJECT}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _run_file(blocks: list[Block], timeout: float) -> list[Verdict]:
    environment = _environment()
    lean = str(Path(environment["LEAN_SYSROOT"]) / "bin" / "lean")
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
        try:
            proc = subprocess.run([lean, "--json", f"--memory={MEMORY_MB}", str(path)],
                                  cwd=PROJECT, env=environment, capture_output=True, text=True,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            return [Verdict(block.label, False, (f"timeout: Lean ran past {timeout:g} s",),
                            frozenset()) for block in blocks]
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
        detail = "; ".join([f"lean exited {proc.returncode}", *filter(None, [proc.stderr.strip()]),
                            *stray])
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


def run_blocks(blocks: list[Block], *, batch: int = 50, jobs: int = 2,
               timeout: float = 1800) -> list[Verdict]:
    """Check blocks in Lean, `batch` per file and `jobs` files at a time."""
    chunks = [blocks[i:i + batch] for i in range(0, len(blocks), batch)]
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = pool.map(lambda chunk: _run_file(chunk, timeout), chunks)
        return [verdict for chunk in results for verdict in chunk]


def run_requests(requests: dict[str, dict], **options) -> dict[str, Verdict]:
    """Lean's verdict on each request.

    A request with no Lean statement or no Lean proof is rejected unrun, with an error that
    starts `statement:` or `proof:`. Every request in a file that runs past the timeout is
    rejected with an error that starts `timeout:`.
    """
    blocks, verdicts = [], {}
    for label, request in requests.items():
        try:
            blocks.append(lean_block(label, request))
        except Malformed as exc:
            verdicts[label] = Verdict(label, False, (f"statement: {exc}",), frozenset())
        except NoProof as exc:
            verdicts[label] = Verdict(label, False, (f"proof: {exc}",), frozenset())
    verdicts.update((verdict.label, verdict) for verdict in run_blocks(blocks, **options))
    return verdicts


def replay(requests: dict[str, dict], **options) -> dict[str, tuple[dict, Verdict | None]]:
    """Check each request in Python, then replay the proved ones in Lean."""
    python = {label: check_request(request) for label, request in requests.items()}
    lean = run_requests({label: requests[label] for label, result in python.items()
                         if result["verdict"] == "PROVED"
                         and requests[label]["evidence"]["kind"] in ("proof", "gram")},
                        **options)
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
    requests = {**cases, **{f"{label}_tampered": tamper(request)
                            for label, request in cases.items()}}
    expected = {**dict.fromkeys(cases, True), **{f"{k}_tampered": False for k in cases}}
    failures = [f"python rejects {label}" for label, request in cases.items()
                if check_request(request)["verdict"] != "PROVED"]
    for verdict in run_requests(requests, **options).values():
        if verdict.accepted != expected[verdict.label]:
            failures.append(f"lean {'accepts' if verdict.accepted else 'rejects'} "
                            f"{verdict.label}: {verdict.errors[:1]}")
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ananta.rls.lean", description=__doc__)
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
