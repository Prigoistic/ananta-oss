"""Classical baselines: every answer passes through the RLS kernel, with budget accounting."""

import time
import unittest
from fractions import Fraction

from ananta.baselines import BASELINES, Budget, OutOfBudget, attempt
from ananta.baselines.sdp import newton_basis
from ananta.domains import sos
from ananta.domains.algebra import add, compose, const, linear, mul, problem, scale, var


def poly(*terms):
    return {tuple(p): Fraction(c) for p, c in terms}


MOTZKIN = sos.dehomogenized(sos.FORMS["motzkin"])
X, Y = var(0, 2), var(1, 2)
SKEW = [linear([2, 0, -4, 3], 3), linear([0, Fraction(1, 2), 1, -1], 3)]
PLANE = [linear([1, 1, -1], 2), linear([2, -1, 0], 2)]


def image(form, substitution, arity):
    return compose(sos.dehomogenized(sos.FORMS[form]), substitution, arity)


def cited(evidence):
    return {record["id"] for record in evidence["lemmas"]}


def records(form):
    return {sos.BASES[form].multiplied.id, sos.BASES[form].affine.id}


def planted():
    first = add(X, scale(Y, Fraction(-1, 3)))
    second = add(mul(X, Y), scale(X, -2))
    interior = add(const(1, 2), mul(Y, Y))
    return add(scale(mul(first, first), Fraction(2, 7)), mul(second, second),
               scale(interior, Fraction(1, 5)))


def rules(node):
    if isinstance(node, dict):
        own = {node["rule"]} if isinstance(node.get("rule"), str) else set()
        return own.union(*map(rules, node.values()))
    if isinstance(node, list):
        return set().union(*map(rules, node))
    return set()


class Sdp(unittest.TestCase):
    def test_newton_basis_keeps_only_half_newton_polytope(self):
        self.assertEqual(set(newton_basis(MOTZKIN)), {(0, 0), (1, 1), (2, 1), (1, 2)})

    def test_plain_sos_with_rational_weights(self):
        result = attempt(BASELINES["sdp_newton"], problem(["x", "y"], planted()), Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)

    def test_full_basis_fails_where_newton_pruning_removes_forced_zeros(self):
        boundary = attempt(BASELINES["sdp_full"], problem(["x", "y"], planted()), Budget(30))
        self.assertEqual(boundary.verdict, "UNKNOWN")
        quartic = add(planted(), scale(add(mul(X, X, X, X), mul(Y, Y, Y, Y)), Fraction(1, 5)))
        result = attempt(BASELINES["sdp_full"], problem(["x", "y"], quartic), Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)

    def test_motzkin_needs_and_gets_a_multiplier(self):
        result = attempt(BASELINES["sdp_newton"], problem(["x", "y"], MOTZKIN), Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)
        self.assertIn("cancel", rules(result.evidence["tree"]))


class Enumeration(unittest.TestCase):
    def test_finds_planted_squares(self):
        result = attempt(BASELINES["enumerate"], problem(["x", "y"], planted()), Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)

    def test_gives_up_on_a_false_statement(self):
        false = add(MOTZKIN, const(Fraction(-1, 1000), 2))
        result = attempt(BASELINES["enumerate"], problem(["x", "y"], false), Budget(5))
        self.assertEqual(result.verdict, "UNKNOWN")


class Refutation(unittest.TestCase):
    def test_finds_a_narrow_negative_region(self):
        bump = add(const(1, 2), mul(X, X), mul(Y, Y))
        false = add(MOTZKIN, scale(bump, Fraction(-1, 1000)))
        result = attempt(BASELINES["refute"], problem(["x", "y"], false), Budget(30))
        self.assertEqual(result.verdict, "REFUTED", result)

    def test_never_refutes_a_true_statement(self):
        result = attempt(BASELINES["refute"], problem(["x", "y"], MOTZKIN), Budget(3))
        self.assertEqual(result.verdict, "UNKNOWN")


class Lemma(unittest.TestCase):
    def test_reads_scales_and_offsets_of_an_affine_image(self):
        goal = problem(["x", "y", "z"], image("choilam", SKEW, 3))
        result = attempt(BASELINES["lemma"], goal, Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)
        self.assertEqual(result.evidence["tree"]["rule"], "lemma")
        self.assertEqual(cited(result.evidence), records("choilam"))

    def test_proves_a_product_through_its_quadratic_cofactor(self):
        line = linear([1, -2, 1], 2)
        target = mul(image("motzkin", PLANE, 2), add(const(1, 2), mul(line, line)))
        result = attempt(BASELINES["lemma"], problem(["x", "y"], target), Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)
        self.assertEqual(result.evidence["tree"]["rule"], "mul")
        self.assertEqual(cited(result.evidence), records("motzkin"))

    def test_robinson_images_need_robinson_in_the_library(self):
        goal = problem(["x", "y", "z"], image("robinson", SKEW, 3))
        self.assertIsNone(BASELINES["lemma"](goal, Budget(30)))
        result = attempt(BASELINES["lemma_all"], goal, Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)
        self.assertEqual(cited(result.evidence), records("robinson"))

    def test_a_returned_proof_does_not_alias_the_library(self):
        goal = problem(["x", "y"], image("motzkin", PLANE, 2))
        first = BASELINES["lemma"](goal, Budget(30))
        first["lemmas"][0]["proof"] = {"rule": "const", "value": [0, 1]}
        self.assertEqual(attempt(BASELINES["lemma"], goal, Budget(30)).verdict, "PROVED")

    def test_gives_up_when_no_library_form_matches(self):
        bump = add(const(1, 2), mul(X, X), mul(Y, Y))
        on_planes = mul(var(0, 3), var(1, 3), var(2, 3))
        controls = [
            problem(["x", "y"], add(image("motzkin", PLANE, 2), mul(X, X))),
            problem(["x", "y"], add(image("motzkin", PLANE, 2), scale(bump, Fraction(-1, 1000)))),
            problem(["x", "y", "z"], add(image("motzkin", SKEW, 3), on_planes)),
        ]
        for goal in controls:
            for name in ("lemma", "lemma_all"):
                budget = Budget(30)
                self.assertIsNone(BASELINES[name](goal, budget))
                self.assertEqual(budget.calls, 0)


class KernelGate(unittest.TestCase):
    def test_wrong_baseline_answers_are_rejected(self):
        goal = problem(["x", "y"], MOTZKIN)
        forged = [
            {"kind": "sos", "squares": [{"weight": [1, 1], "terms": [[[2, 1], [1, 1]]]}]},
            {"kind": "counterexample", "point": {"x": [1, 1], "y": [1, 1]}},
            {"kind": "proof", "lemmas": [], "tree": {"rule": "const", "value": [1, 1]}},
            {"kind": "verdict", "value": "PROVED"},
        ]
        for evidence in forged:
            result = attempt(lambda problem, budget, e=evidence: e, goal, Budget(5))
            self.assertEqual(result.verdict, "UNKNOWN", evidence)
            self.assertFalse(result.solved)

    def test_a_baseline_cannot_turn_a_false_statement_true(self):
        false = problem(["x"], poly(((2,), 1), ((0,), -1)))
        claimed = {"kind": "sos", "squares": [{"weight": [1, 1], "terms": [[[1], [1, 1]]]}]}
        result = attempt(lambda problem, budget: claimed, false, Budget(5))
        self.assertEqual((result.verdict, result.status), ("UNKNOWN", "INVALID"))

    def test_checker_calls_and_wall_clock_are_counted(self):
        goal = problem(["x"], poly(((2,), 1)))
        evidence = {"kind": "sos", "squares": [{"weight": [1, 1], "terms": [[[1], [1, 1]]]}]}

        def probing(problem, budget):
            for _ in range(3):
                budget.check(problem, evidence)
            return evidence

        result = attempt(probing, goal, Budget(5))
        self.assertEqual((result.verdict, result.checker_calls), ("PROVED", 4))

        def stalling(problem, budget):
            while True:
                budget.tick()
                time.sleep(0.01)

        result = attempt(stalling, goal, Budget(0.2))
        self.assertEqual((result.verdict, result.note), ("UNKNOWN", "budget"))
        self.assertGreaterEqual(result.seconds, 0.2)

    def test_checker_call_cap_is_enforced(self):
        budget = Budget(5, checker_calls=1)
        goal = problem(["x"], poly(((2,), 1)))
        evidence = {"kind": "counterexample", "point": {"x": [0, 1]}}
        budget.check(goal, evidence)
        with self.assertRaises(OutOfBudget):
            budget.check(goal, evidence)


class Soundness(unittest.TestCase):
    def test_baselines_agree_with_ground_truth_whenever_they_answer(self):
        items = sos.generate(seed=0, per_family=1, families=["A.proj", "E.false_shift",
                                                             "D.rational_weights"])
        for item in items:
            for name, solve in BASELINES.items():
                result = attempt(solve, item.problem, Budget(5))
                if result.verdict != "UNKNOWN":
                    self.assertEqual(result.verdict, item.expect["verdict"], (name, item.family))


if __name__ == "__main__":
    unittest.main()
