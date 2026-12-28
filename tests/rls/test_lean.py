"""Lean replay of RLS proof trees: Lean must agree with the Python kernel on every request."""

import json
import random
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from unittest import mock

from ananta.rls import VERSION, check_proof, check_request, lean, lemma_id
from ananta.rls.lean import (
    Block,
    LeanUnavailable,
    examples,
    lake_path,
    lean_block,
    replay,
    run_blocks,
    run_requests,
    tamper,
)
from ananta.rls.lean_statement import RELATION, Malformed
from ananta.rls.polynomial import encode, terms_of
from ananta.rls.statement import statement

try:
    lake_path()
    LEAN = None
except LeanUnavailable as exc:
    LEAN = f"Lean replay skipped: {exc}"

RANDOM_TREES = 250
PILOT_WITNESSES = 250
RANDOM_GRAMS = 40
TAMPERED = 60
FIXTURES = Path(__file__).parent / "fixtures" / "gram"
PILOT = Path(__file__).parent / "fixtures" / "pilot" / "witnesses.json"


def problem(variables, terms):
    return {"kind": "forall_real_nonnegative", "variables": variables, "terms": terms}


def request(goal, tree, lemmas=()):
    return {"version": VERSION, "problem": goal,
            "evidence": {"kind": "proof", "lemmas": list(lemmas), "tree": tree}}


def sq(terms):
    return {"rule": "sq", "factor": terms}


AMGM = problem(["a", "b"], [[[2, 0], [1, 1]], [[1, 1], [-2, 1]], [[0, 2], [1, 1]]])
AMGM_ID = lemma_id(AMGM)
BUNDLE = [{"id": AMGM_ID, "statement": AMGM, "proof": sq([[[1, 0], [1, 1]], [[0, 1], [-1, 1]]])}]


def random_requests(count, seed=2718):
    """The ProofAlgebra generator from test_rls_proof; odd trees are wrapped in a cancel."""
    rng = random.Random(seed)
    names = ["x", "y", "z"]
    monomials = [[i, j, k] for i in range(3) for j in range(3) for k in range(3)]

    def factor():
        return [[powers, [rng.randint(-3, 3) or 1, rng.randint(1, 3)]]
                for powers in rng.sample(monomials, rng.randint(1, 3))]

    def leaf():
        kind = rng.choice(["sq", "const", "lemma"])
        if kind == "sq":
            return sq(factor())
        if kind == "const":
            return {"rule": "const", "value": [rng.randint(0, 5), rng.randint(1, 4)]}
        return {"rule": "lemma", "id": AMGM_ID, "map": {"a": factor(), "b": factor()}}

    def tree(depth):
        kind = rng.choice(["leaf", "scale", "add", "mul"]) if depth else "leaf"
        if kind == "leaf":
            return leaf()
        if kind == "scale":
            return {"rule": "scale", "weight": [rng.randint(0, 5), rng.randint(1, 4)],
                    "of": tree(depth - 1)}
        if kind == "add":
            return {"rule": "add", "of": [tree(depth - 1) for _ in range(rng.randint(2, 3))]}
        return {"rule": "mul", "of": [leaf(), leaf()]}

    def concluded(node):
        mismatch = check_proof(problem(names, []), node, BUNDLE)
        return [[powers, [-num, den]] for powers, (num, den) in mismatch.get("residual", [])]

    requests = {}
    for index in range(count):
        node = tree(3)
        terms = concluded(node)
        if index % 2:
            multiplier = {"rule": "add", "of": [
                {"rule": "const", "value": [rng.randint(1, 5), rng.randint(1, 4)]},
                sq(factor())]}
            node = {"rule": "cancel", "multiplier": multiplier,
                    "of": {"rule": "mul", "of": [multiplier, node]}, "quotient": terms}
        requests[f"random_{index}"] = request(problem(names, terms), node, BUNDLE)
    return requests


def pilot_requests(count):
    record = json.loads(PILOT.read_text(encoding="utf-8"))
    if len(record["witnesses"]) != count:
        raise AssertionError(f"{PILOT} holds {len(record['witnesses'])} witnesses, not {count}")
    quadratic, quartic = record["quadratic_basis"], record["quartic_basis"]

    def terms(basis, coefficients):
        return [[powers, [c, 1]] for powers, c in zip(basis, coefficients, strict=True) if c]

    requests = {}
    for index, item in enumerate(record["witnesses"]):
        tree = {"rule": "add", "of": [sq(terms(quadratic, row)) for row in item["certificate"]]}
        requests[f"pilot_{index}"] = request(
            problem(["x", "y", "z"], terms(quartic, item["target"])), tree)
    return requests


def gram_requests(count, seed=161):
    """Rounded-SDP fixtures and random rank-deficient Q = Σ w uuᵀ over sparse bases."""
    rng = random.Random(seed)
    names = ["x", "y"]
    requests = {path.stem: json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(FIXTURES.glob("*.json"))}
    for index in range(count):
        basis = rng.sample([(i, j) for i in range(4) for j in range(4)], rng.randint(1, 6))
        rows = [[Fraction(rng.randint(-4, 4), rng.randint(1, 5)) for _ in basis]
                for _ in range(rng.randint(1, len(basis)))]
        weights = [Fraction(rng.randint(0, 6), rng.randint(1, 6)) for _ in rows]
        matrix = [[sum((w * row[i] * row[j] for w, row in zip(weights, rows, strict=True)),
                       Fraction(0)) for j in range(len(basis))] for i in range(len(basis))]
        form = {}
        for i, left in enumerate(basis):
            for j, right in enumerate(basis):
                power = (left[0] + right[0], left[1] + right[1])
                form[power] = form.get(power, 0) + matrix[i][j]
        requests[f"gram_{index}"] = {
            "version": VERSION,
            "problem": problem(names, [[list(p), [c.numerator, c.denominator]]
                                       for p, c in sorted(form.items()) if c]),
            "evidence": {"kind": "gram", "basis": [list(b) for b in basis],
                         "matrix": [[[q.numerator, q.denominator] for q in row]
                                    for row in matrix]}}
    return requests


def accepted_sets():
    return {"examples": examples(), "random": random_requests(RANDOM_TREES),
            "pilot": pilot_requests(PILOT_WITNESSES), "gram": gram_requests(RANDOM_GRAMS)}


def tampered_requests(sets):
    rng = random.Random(31415)
    chosen = dict(sets["examples"])
    for name in ("random", "pilot"):
        labels = sorted(sets[name])
        chosen.update((label, sets[name][label]) for label in rng.sample(labels, TAMPERED // 2))
    chosen.update(sets["gram"])
    return {f"{label}_tampered": tamper(item) for label, item in chosen.items()}


@unittest.skipIf(LEAN, LEAN)
class LeanAgreesWithPython(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = accepted_sets()
        cls.tampered = tampered_requests(cls.sets)
        requests = {label: item for group in cls.sets.values() for label, item in group.items()}
        requests.update(cls.tampered)
        cls.python = {label: check_request(item)["verdict"] for label, item in requests.items()}
        cls.lean = run_requests(requests)

    def test_python_accepts_every_evidence_request(self):
        for group in self.sets.values():
            for label in group:
                self.assertEqual(self.python[label], "PROVED", label)
        self.assertGreaterEqual(len(self.sets["random"]), 200)
        self.assertGreaterEqual(len(self.sets["pilot"]), 200)
        self.assertGreaterEqual(len(self.sets["gram"]), RANDOM_GRAMS + 2)

    def test_lean_accepts_what_python_accepts_with_standard_axioms(self):
        for group in self.sets.values():
            for label in group:
                verdict = self.lean[label]
                self.assertTrue(verdict.accepted, (label, verdict.errors[:1]))
                self.assertLessEqual(verdict.axioms, {"propext", "Classical.choice", "Quot.sound"})

    def test_tampered_statements_fail_in_both_checkers(self):
        self.assertGreaterEqual(len(self.tampered), 50)
        for label in self.tampered:
            self.assertNotEqual(self.python[label], "PROVED", label)
            self.assertFalse(self.lean[label].accepted, label)


@unittest.skipIf(LEAN, LEAN)
class AxiomAudit(unittest.TestCase):
    def test_sorry_and_custom_axioms_are_rejected(self):
        blocks = [
            Block("sorry", "theorem cheat : (1 : ℝ) ≤ 0 := by sorry\n#print axioms cheat\n",
                  ("cheat",)),
            Block("axiom", "axiom bogus : (1 : ℝ) ≤ 0\ntheorem uses : (1 : ℝ) ≤ 0 := bogus\n"
                  "#print axioms uses\n", ("uses",)),
            Block("missing", "theorem quiet : (0 : ℝ) ≤ 1 := by norm_num\n", ("quiet",)),
            Block("honest", "theorem fine : (0 : ℝ) ≤ 1 := by norm_num\n#print axioms fine\n",
                  ("fine",)),
        ]
        accepted = {v.label: v.accepted for v in run_blocks(blocks)}
        self.assertEqual(accepted, {"sorry": False, "axiom": False, "missing": False,
                                    "honest": True})


def replay_processes():
    """Command lines of running processes that check a replay file of this checkout."""
    scratch = str(lean.PROJECT / ".lake" / "rls-replay")
    listing = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True,
                             check=True).stdout
    return [line for line in listing.splitlines() if scratch in line]


@unittest.skipIf(LEAN, LEAN)
class Timeout(unittest.TestCase):
    def test_a_file_past_its_timeout_is_killed_and_each_block_reported(self):
        blocks = [
            Block("slow", "theorem slow (x y z : ℝ) : (x + y + z + 1) ^ 24 = (1 + z + y + x) ^ 24"
                  " := by ring\n#print axioms slow\n", ("slow",)),
            Block("honest", "theorem fine : (0 : ℝ) ≤ 1 := by norm_num\n#print axioms fine\n",
                  ("fine",)),
        ]
        started = time.monotonic()
        verdicts = run_blocks(blocks, batch=2, jobs=1, timeout=30)
        self.assertLess(time.monotonic() - started, 60)
        self.assertEqual([v.label for v in verdicts], ["slow", "honest"])
        for verdict in verdicts:
            self.assertFalse(verdict.accepted, verdict.label)
            self.assertRegex(verdict.errors[0], r"^timeout: ", verdict.label)
        self.assertEqual(replay_processes(), [])


class EvidenceWithoutLeanProof(unittest.TestCase):
    """The kernel's reasons to reject that no Lean term carries; Lean is never run."""

    def test_each_request_is_rejected_unrun_with_its_reason(self):
        amgm = examples()["amgm_instance"]
        tree = amgm["evidence"]["tree"]

        def proof(**changes):
            return dict(amgm, evidence=dict(amgm["evidence"], **changes))

        cases = {
            "unknown lemma": proof(lemmas=[]),
            "map lacks a variable": proof(tree=dict(tree, map={"a": tree["map"]["a"]})),
            "map adds a variable": proof(tree=dict(tree, map={**tree["map"],
                                                              "c": [[[1, 0], [1, 1]]]})),
            "unknown rule": proof(tree={"rule": "guess"}),
            "indefinite Gram matrix": {
                "version": VERSION, "problem": problem(["x"], [[[2], [-1, 1]]]),
                "evidence": {"kind": "gram", "basis": [[1]], "matrix": [[[-1, 1]]]}},
        }
        verdicts = run_requests(cases)
        for label, request in cases.items():
            self.assertNotEqual(check_request(request)["verdict"], "PROVED", label)
            self.assertFalse(verdicts[label].accepted, label)
            self.assertRegex(verdicts[label].errors[0], r"^proof: ", label)


BUGS = {
    "terms_of drops the last term": (terms_of, lambda poly: terms_of(poly)[:-1]),
    "encode flips the sign": (encode, lambda value: [-value.numerator, value.denominator]),
}


@contextmanager
def kernel_bug(function, broken):
    """Replace a kernel function in every ananta.rls module that bound it, as a bug in it would."""
    with ExitStack() as stack:
        for name, module in list(sys.modules.items()):
            bound = getattr(module, function.__name__, None)
            if name.startswith("ananta.rls") and bound is function:
                stack.enter_context(mock.patch.object(module, function.__name__, broken))
        yield


def theorem_lines(block):
    return [line for line in block.text.splitlines() if line.startswith("theorem ")]


class Independence(unittest.TestCase):
    """Lean statements come from lean_statement, so kernel encoding bugs cannot reach them."""

    def test_a_kernel_content_address_bug_leaves_no_lean_statement(self):
        for bug, (function, broken) in BUGS.items():
            with self.subTest(bug):
                with kernel_bug(function, broken):
                    forged = examples()["amgm_instance"]
                    self.assertEqual(check_request(forged)["verdict"], "PROVED")
                self.assertEqual(check_request(forged)["status"], "MALFORMED")
                with self.assertRaisesRegex(Malformed, r"lemmas\[0\]\.id is not the SHA-256"):
                    lean_block("forged", forged)

    def test_theorem_statements_ignore_kernel_encoding_bugs(self):
        requests = {**examples(), **gram_requests(0)}
        honest = {label: theorem_lines(lean_block(label, item)) for label, item in requests.items()}
        for bug, (function, broken) in BUGS.items():
            with self.subTest(bug), kernel_bug(function, broken):
                replayed = [label for label, item in requests.items()
                            if check_request(item)["verdict"] == "PROVED"]
                self.assertGreaterEqual(len(replayed), 5)
                for label in replayed:
                    self.assertEqual(theorem_lines(lean_block(label, requests[label])),
                                     honest[label], label)


@unittest.skipIf(LEAN, LEAN)
class KernelEncodingBug(unittest.TestCase):
    def test_no_request_passes_both_checkers(self):
        honest = examples()
        for bug, (function, broken) in BUGS.items():
            with self.subTest(bug), kernel_bug(function, broken):
                outcome = replay({**honest, "forged": examples()["amgm_instance"]}, jobs=1)
                proved = {label for label, (python, _) in outcome.items()
                          if python["verdict"] == "PROVED"}
                self.assertEqual(proved, {"readme", "motzkin_cancel", "motzkin_gram", "forged"})
                for label in proved:
                    verdict = outcome[label][1]
                    self.assertFalse(verdict.accepted, label)
                    self.assertRegex(verdict.errors[0], r"^(line \d+|statement): ", label)
                self.assertTrue(outcome["readme"][1].errors[0].startswith("line "))


def retargeted(request, terms):
    return dict(request, problem=dict(request["problem"], terms=terms))


def dropped(request):
    return retargeted(request, request["problem"]["terms"][:-1])


def added(request):
    terms = request["problem"]["terms"]
    top = 1 + max((powers[0] for powers, _ in terms), default=0)
    fresh = [top, *[0] * (len(request["problem"]["variables"]) - 1)]
    return retargeted(request, [*terms, [fresh, [1, 1]]])


def raised(request):
    terms = request["problem"]["terms"]
    if not terms:
        return request
    index = max(range(len(terms)), key=lambda i: terms[i][0][0])
    powers, coefficient = terms[index]
    return retargeted(request, [*terms[:index], [[powers[0] + 1, *powers[1:]], coefficient],
                                *terms[index + 1:]])


def exchanged(powers, i, j):
    powers = list(powers)
    powers[i], powers[j] = powers[j], powers[i]
    return powers


def swapped(request):
    """Exchange the first pair of variables whose exchange changes the target."""
    problem = request["problem"]
    for i, j in combinations(range(len(problem["variables"])), 2):
        candidate = retargeted(request, [[exchanged(powers, i, j), coefficient]
                                         for powers, coefficient in problem["terms"]])
        if target(candidate) != target(request):
            return candidate
    return request


def scaled(request):
    return retargeted(request, [[powers, [-3 * numerator, 2 * denominator]]
                                for powers, (numerator, denominator)
                                in request["problem"]["terms"]])


def target(request):
    return statement(request["problem"]).target


TAMPERS = {"drop a term": dropped, "add a term": added, "change an exponent": raised,
           "swap two variables": swapped, "scale by -3/2": scaled}
STRICT = "claim 0 < P"
SAMPLED = 6


def tamper_sample(sets):
    """The examples, the Motzkin Gram fixture and a seeded sample of each generated set."""
    rng = random.Random(1729)
    sample = {**sets["examples"], "motzkin_s2": sets["gram"]["motzkin_s2"]}
    for name in ("random", "pilot", "gram"):
        labels = sorted(label for label in sets[name] if label.startswith(f"{name}_"))
        sample.update((label, sets[name][label]) for label in rng.sample(labels, SAMPLED))
    return sample


@unittest.skipIf(LEAN, LEAN)
class StatementTampers(unittest.TestCase):
    """Every change to a statement, with its proof left as it was, is rejected by Lean."""

    @classmethod
    def setUpClass(cls):
        cls.sample = tamper_sample(accepted_sets())
        cls.tampered = {(kind, label): tampered for kind, change in TAMPERS.items()
                        for label, item in cls.sample.items()
                        if target(tampered := change(item)) != target(item)}
        blocks = [lean_block(label, item) for label, item in cls.sample.items()]
        blocks += [lean_block(f"{kind} {label}", item)
                   for (kind, label), item in cls.tampered.items()]
        with mock.patch.dict(RELATION, {"forall_real_nonnegative": "<"}):
            blocks += [lean_block(f"{STRICT} {label}", item)
                       for label, item in cls.sample.items()]
        cls.cases = [*cls.tampered, *((STRICT, label) for label in cls.sample)]
        cls.lean = {verdict.label: verdict for verdict in run_blocks(blocks)}

    def test_the_untampered_sample_is_accepted(self):
        for label in self.sample:
            self.assertTrue(self.lean[label].accepted, (label, self.lean[label].errors[:1]))

    def test_every_tamper_is_rejected_inside_lean(self):
        for kind, label in self.cases:
            verdict = self.lean[f"{kind} {label}"]
            self.assertFalse(verdict.accepted, (kind, label))
            self.assertTrue(verdict.errors[0].startswith("line "), (kind, label, verdict.errors))

    def test_python_rejects_every_tampered_request(self):
        for (kind, label), item in self.tampered.items():
            self.assertNotEqual(check_request(item)["verdict"], "PROVED", (kind, label))

    def test_each_class_covers_the_examples_and_a_random_sample(self):
        named = {*examples(), "motzkin_s2"}
        univariate_or_symmetric = {"readme", "amgm_instance", "motzkin_cancel", "motzkin_gram"}
        for kind in [*TAMPERS, STRICT]:
            labels = {label for k, label in self.cases if k == kind}
            swap = kind == "swap two variables"
            self.assertLessEqual(named - univariate_or_symmetric if swap else named, labels, kind)
            self.assertGreaterEqual(len(labels - named), 2 * SAMPLED, kind)


class Setup(unittest.TestCase):
    def test_missing_mathlib_build_is_reported_not_built(self):
        with tempfile.TemporaryDirectory() as root:
            project, fake = Path(root) / "project", Path(root) / "lake"
            project.mkdir()
            (project / "lakefile.toml").write_text('name = "P"\n', encoding="utf-8")
            fake.write_text("", encoding="utf-8")
            with mock.patch.object(lean, "PROJECT", project), \
                    mock.patch("shutil.which", return_value=str(fake)):
                with self.assertRaisesRegex(LeanUnavailable, "lake exe cache get"):
                    lake_path()


if __name__ == "__main__":
    unittest.main()
