"""Lean statements read from raw request JSON, with no code shared with the Python kernel."""

import ast
import json
import random
import sys
import unittest
from itertools import product
from pathlib import Path

from ananta.rls import VERSION, check_request, lean_statement, lemma_id
from ananta.rls.lean import examples
from ananta.rls.lean_statement import Malformed, statements

FIXTURES = Path(__file__).parent / "fixtures" / "gram"


def problem(variables, terms):
    return {"kind": "forall_real_nonnegative", "variables": variables, "terms": terms}


def with_lemma(statement):
    """A request whose bundle holds `statement` under the kernel's content address."""
    return {"version": VERSION, "problem": problem(["x"], []),
            "evidence": {"kind": "proof", "tree": {"rule": "const", "value": [0, 1]},
                         "lemmas": [{"id": lemma_id(statement), "statement": statement,
                                     "proof": {"rule": "const", "value": [0, 1]}}]}}


def random_statements(count, seed=4242):
    """Unreduced fractions, zero coefficients and empty polynomials included."""
    rng = random.Random(seed)
    for _ in range(count):
        names = rng.sample(["x", "y", "z", "w", "a", "b", "t", "u"], rng.randint(1, 4))
        powers = rng.sample(list(product(range(4), repeat=len(names))),
                            rng.randint(0, min(6, 4 ** len(names))))
        yield problem(names, [[list(p), [rng.randint(-6, 6), rng.randint(1, 6)]]
                              for p in powers])


AMGM_HALF = problem(["a", "b"], [[[2, 0], [1, 1]], [[1, 1], [-2, 1]]])


def malformed_requests():
    readme, amgm = examples()["readme"], examples()["amgm_instance"]

    def retold(**changes):
        return dict(readme, problem=dict(readme["problem"], **changes))

    def bundle(lemmas):
        return dict(amgm, evidence=dict(amgm["evidence"], lemmas=lemmas))

    lemma = amgm["evidence"]["lemmas"][0]
    yield "old version", dict(readme, version="ananta.rls.v1")
    yield "extra request key", dict(readme, note="")
    yield "unknown kind", retold(kind="forall_real_positive")
    yield "no variables", retold(variables=[], terms=[])
    yield "repeated variable", retold(variables=["x", "x"], terms=[])
    yield "variable that is not an identifier", retold(variables=["x y"])
    yield "float numerator", retold(terms=[[[2], [0.5, 1]]])
    yield "boolean numerator", retold(terms=[[[2], [True, 1]]])
    yield "zero denominator", retold(terms=[[[2], [1, 0]]])
    yield "negative exponent", retold(terms=[[[-1], [1, 1]]])
    yield "exponent vector of the wrong length", retold(terms=[[[2, 0], [1, 1]]])
    yield "repeated exponent vector", retold(terms=[[[2], [1, 1]], [[2], [1, 1]]])
    yield "lemma id of another statement", bundle([dict(lemma, id=lemma_id(AMGM_HALF))])
    yield "repeated lemma", bundle([lemma, lemma])


class Boundary(unittest.TestCase):
    def test_imports_only_the_standard_library(self):
        allowed = sys.stdlib_module_names - {"importlib"}
        source = Path(lean_statement.__file__).read_text(encoding="utf-8")
        imported = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported += [(node.lineno, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported.append((node.lineno, "." * node.level + (node.module or "")))
            elif isinstance(node, ast.Name) and node.id == "__import__":
                imported.append((node.lineno, "__import__"))
        self.assertEqual([f"line {line}: {name}" for line, name in imported
                          if name.split(".")[0] not in allowed], [],
                         f"{lean_statement.__file__} may import only the standard library: build "
                         "Lean statements from the raw request, never from kernel code")


class Statements(unittest.TestCase):
    def test_hand_written_statements(self):
        cases = examples()
        amgm = cases["amgm_instance"]["evidence"]["lemmas"][0]["id"]
        self.assertEqual(statements(cases["readme"]), [
            ("goal", "theorem goal (v0 : ℝ) : 0 ≤ "
                     "(1 / 2 : ℝ) + (-1 : ℝ) * v0 + (1 / 2 : ℝ) * v0 ^ 2")])
        self.assertEqual(statements(cases["amgm_instance"]), [
            (f"L_{amgm}", f"theorem L_{amgm} (v0 v1 : ℝ) : 0 ≤ "
                          "(1 : ℝ) * v1 ^ 2 + (-2 : ℝ) * v0 * v1 + (1 : ℝ) * v0 ^ 2"),
            ("goal", "theorem goal (v0 v1 : ℝ) : 0 ≤ "
                     "(1 : ℝ) * v1 ^ 4 + (-2 : ℝ) * v0 ^ 2 * v1 ^ 2 + (1 : ℝ) * v0 ^ 4")])
        reduced = dict(cases["readme"], problem=problem(["x"], [[[1], [2, 4]], [[0], [0, 3]]]))
        self.assertEqual(statements(reduced),
                         [("goal", "theorem goal (v0 : ℝ) : 0 ≤ (1 / 2 : ℝ) * v0")])
        zero = dict(cases["readme"], problem=problem(["x"], []))
        self.assertEqual(statements(zero), [("goal", "theorem goal (v0 : ℝ) : 0 ≤ (0 : ℝ)")])

    def test_lemma_names_are_the_kernel_content_addresses(self):
        fixtures = [json.loads(path.read_text(encoding="utf-8"))
                    for path in sorted(FIXTURES.glob("*.json"))]
        self.assertEqual(len(fixtures), 2)
        known = [request["problem"] for request in [*examples().values(), *fixtures]]
        for statement in [*known, *random_statements(300)]:
            self.assertEqual(statements(with_lemma(statement))[0][0],
                             f"L_{lemma_id(statement)}", statement)

    def test_gram_requests_have_only_a_goal(self):
        self.assertEqual([name for name, _ in statements(examples()["motzkin_gram"])], ["goal"])

    def test_malformed_requests_are_refused_like_the_kernel(self):
        cases = list(malformed_requests())
        self.assertGreaterEqual(len(cases), 14)
        for name, request in cases:
            with self.subTest(name):
                self.assertEqual(check_request(request)["status"], "MALFORMED")
                with self.assertRaises(Malformed):
                    statements(request)

    def test_evidence_without_a_lean_replay_is_refused(self):
        readme = examples()["readme"]
        sos = dict(readme, evidence={"kind": "sos", "squares": []})
        with self.assertRaisesRegex(Malformed, "proof and gram"):
            statements(sos)


if __name__ == "__main__":
    unittest.main()
