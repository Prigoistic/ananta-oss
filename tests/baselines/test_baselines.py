"""Classical baselines: every answer passes through the RLS kernel, with budget accounting."""

import time
import unittest
from fractions import Fraction

from ananta.baselines import BASELINES, Budget, OutOfBudget, attempt
from ananta.baselines.core import attempt_part
from ananta.baselines.sdp import newton_basis
from ananta.domains import sos
from ananta.domains.algebra import (
    add,
    compose,
    const,
    evaluate,
    linear,
    mul,
    power,
    problem,
    scale,
    var,
)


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

    def test_looks_at_the_clock_between_guesses_at_one_square(self):
        """This benchmark item has so many of them that it once ran 98 s on a budget of 3."""
        [item] = [i for i in sos.generate(0, 8) if i.id.startswith("3e2741ee1478d5c81cc6")]
        result = attempt(BASELINES["enumerate"], item.problem, Budget(1))
        self.assertEqual(result.note, "budget")
        self.assertLess(result.seconds, 2)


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


class Slices(unittest.TestCase):
    def test_proves_an_item_of_every_family_that_only_applies_lemmas(self):
        for item in sos.generate(7, 1, ["A.proj", "A.affine", "B.sum", "B.substitution",
                                        "C.robinson_proj", "C.robinson_affine"]):
            with self.subTest(item.family, **item.knobs):
                result = attempt(BASELINES["slices_all"], item.problem, Budget(30))
                self.assertEqual(result.verdict, "PROVED", result)

    def test_robinson_images_need_robinson_in_the_library(self):
        goal = problem(["x", "y"], image("robinson", PLANE, 2))
        self.assertIsNone(BASELINES["slices"](goal, Budget(30)))
        result = attempt(BASELINES["slices_all"], goal, Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)
        self.assertEqual(cited(result.evidence), records("robinson"))

    def test_a_proof_applies_one_lemma_for_each_image(self):
        images = [image("motzkin", PLANE, 2), image("choilam", [Y, X], 2)]
        for count in (1, 2):
            goal = problem(["x", "y"], add(*images[:count]))
            tree = BASELINES["slices"](goal, Budget(30))["tree"]
            parts = tree["of"] if tree["rule"] == "add" else [tree]
            self.assertEqual([part["rule"] for part in parts], ["lemma"] * count)

    def test_proves_goals_at_the_edges_of_its_reach(self):
        def line(arity, i, slope, offset=0):
            return add(scale(var(i, arity), slope), const(offset, arity))

        goals = {
            "one variable": (1, image("motzkin", [line(1, 0, 1, 1), line(1, 0, 2)], 1)),
            "the kernel's sixteen": (16, image("motzkin", [line(16, 0, 1), line(16, 15, 2)], 16)),
            "a coefficient of 3": (2, image("motzkin", [line(2, 0, 3), line(2, 1, 1, -3)], 2)),
            "the zero goal": (2, {}),
        }
        for label, (arity, goal) in goals.items():
            with self.subTest(label):
                named = problem("abcdefghijklmnop"[:arity], goal)
                result = attempt(BASELINES["slices"], named, Budget(30))
                self.assertEqual(result.verdict, "PROVED", result)

    def test_every_shape_reaches_beyond_the_sizes_the_benchmark_draws(self):
        """The benchmark's sums and quadratic maps stop at height 2 and have 2 to 4 variables, and
        its projective images have 2."""
        ends = [linear([1, 1], 1), linear([1, -1], 1), linear([2, 1], 1)]
        products = [scale(mul(var(0, 4), var(1, 4)), 3), mul(var(2, 4), var(3, 4))]
        offsets = [linear([3, 0, 0, 0, 0, 1], 5), linear([0, 1, 0, 0, 0, -3], 5)]
        plane = [var(2, 5), linear([0, 0, 0, 2, 3, 0], 5)]
        goals = {
            "a projective image in one variable": compose(sos.FORMS["motzkin"], ends, 1),
            "a sum in one variable": add(image("motzkin", [ends[0], scale(var(0, 1), 2)], 1),
                                         image("choilam", [var(0, 1), ends[1]], 1)),
            "quadratic maps at height 3 in four variables": image("choilam", products, 4),
            "a sum at height 3 in five variables": add(image("motzkin", offsets, 5),
                                                       image("choilam", plane, 5)),
        }
        for label, goal in goals.items():
            with self.subTest(label):
                named = problem("abcde"[:len(next(iter(goal)))], goal)
                result = attempt(BASELINES["slices"], named, Budget(30))
                self.assertEqual(result.verdict, "PROVED", result)

    def test_a_sum_is_found_past_partial_fits_that_lead_nowhere(self):
        """Motzkin's form is 1 at every (a, 0), so many maps fit the goal where only x is free, and
        most of them fit nothing once another variable is filled."""
        x, y, z, t = (var(i, 4) for i in range(4))
        goal = problem("xyzt", add(image("motzkin", [x, y], 4), image("motzkin", [z, t], 4)))
        result = attempt(BASELINES["slices"], goal, Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)

    def test_never_proves_a_false_goal(self):
        """Motzkin's form reaches zero, so an image less 1 is negative somewhere. The second goal
        equals the form wherever |x| <= 4, which is every point the search looks at."""
        vanishing = mul(*(add(mul(X, X), const(-k * k, 2)) for k in range(5)))
        fooled = add(MOTZKIN, scale(vanishing, -1))
        self.assertLess(evaluate(fooled, (5, 0)), 0)
        for goal in (add(image("motzkin", PLANE, 2), const(-1, 2)), fooled):
            for name in ("slices", "slices_all"):
                self.assertIsNone(BASELINES[name](problem(["x", "y"], goal), Budget(30)))

    def test_a_match_the_kernel_refuses_does_not_end_the_search(self):
        """The sixth power of a line l is motzkin(1, 0, l), and also motzkin(0, 0, l), which the
        kernel refuses because its maps vanish together."""
        for line in ([2, 1, 0, 1], [3, 0, 0, 0], [1, 0, 0, 2]):
            goal = problem("abc", power(linear(line, 3), 6, 3))
            result = attempt(BASELINES["slices"], goal, Budget(30))
            self.assertEqual(result.verdict, "PROVED", result)

    def test_a_returned_proof_does_not_alias_the_library(self):
        goal = problem(["x", "y"], image("motzkin", PLANE, 2))
        for record in BASELINES["slices"](goal, Budget(30))["lemmas"]:
            record["statement"]["terms"].clear()
            record["proof"].clear()
        self.assertEqual(attempt(BASELINES["slices"], goal, Budget(30)).verdict, "PROVED")

    def test_variables_that_show_nothing_are_filled_last(self):
        """Each goal is 1 until d and e are filled, and Motzkin's form is 1 at every (a, 0). Filled
        first, a, b and c alone outlast this budget. In the second goal they are in more terms than
        e, and only the face of d and e shows that e comes before them."""
        a, b, c, d, e = (var(i, 5) for i in range(5))
        pair = add(const(1, 5), power(mul(d, e), 2, 5))
        rest = mul(power(mul(a, b, c, d), 2, 5), add(const(1, 5), mul(d, d), mul(a, a)))
        for goal in (pair, add(pair, rest)):
            result = attempt(BASELINES["slices"], problem("abcde", goal), Budget(15))
            self.assertEqual(result.note, "gave up")

    def test_stops_within_its_budget(self):
        """The goal is 1 until all three variables are filled, so no order helps. The whole search
        takes about 15 s, so one that ignores the clock fails here and does not hang."""
        product = mul(*(var(i, 3) for i in range(3)))
        goal = problem("abc", add(const(1, 3), mul(product, product)))
        result = attempt(BASELINES["slices"], goal, Budget(0.5))
        self.assertEqual((result.verdict, result.note), ("UNKNOWN", "budget"))
        self.assertLess(result.seconds, 2)

    def test_gives_up_on_targets_without_small_integer_maps(self):
        square = mul(X, X)
        targets = {
            "a rational coefficient": add(MOTZKIN, scale(square, Fraction(1, 3))),
            "a coefficient past 64 bits": add(MOTZKIN, scale(square, 2**63)),
            "a negative one past 64 bits": add(MOTZKIN, scale(square, -2**64)),
            "maps with a coefficient of 4": image("motzkin", [scale(X, 4), Y], 2),
            "a cofactor": mul(image("motzkin", PLANE, 2), add(const(1, 2), square)),
        }
        for label, target in targets.items():
            for name in ("slices", "slices_all"):
                with self.subTest(label, baseline=name):
                    budget = Budget(30)
                    self.assertIsNone(BASELINES[name](problem(["x", "y"], target), budget))
                    self.assertEqual(budget.calls, 0)

    def test_the_forms_are_even_in_every_variable(self):
        """The search leaves out maps with a negative lead. Only for even forms is none lost."""
        self.assertTrue(all(e % 2 == 0 for form in sos.FORMS.values() for p in form for e in p))

    def test_a_near_miss_never_reaches_the_kernel(self):
        """x^3 - x is zero at -1, 0 and 1, and its values at opposite points cancel. The other
        term is zero wherever a, b or c is."""
        line = [linear([1, 1], 1), linear([2, 0], 1)]
        a, b, c = (var(i, 3) for i in range(3))
        goals = {
            "an odd term": add(image("motzkin", line, 1), power(var(0, 1), 3, 1),
                               scale(var(0, 1), -1)),
            "a term in all three variables": add(image("choilam", [mul(b, c), mul(a, a)], 3),
                                                 power(mul(a, b, c), 2, 3)),
        }
        for label, goal in goals.items():
            with self.subTest(label):
                budget = Budget(30)
                named = problem("abc"[:len(next(iter(goal)))], goal)
                self.assertIsNone(BASELINES["slices_all"](named, budget))
                self.assertEqual(budget.calls, 0)

    def test_its_kernel_calls_count_against_the_cap(self):
        goal = problem(["x", "y"], image("motzkin", PLANE, 2))
        result = attempt(BASELINES["slices"], goal, Budget(30, checker_calls=0))
        self.assertEqual((result.verdict, result.note), ("UNKNOWN", "checker calls"))

    def test_the_trace_names_the_forms_and_the_smallest_height(self):
        """The baseline's record reads each proof's lemmas from this line."""
        goal = add(image("motzkin", PLANE, 2), image("choilam", [Y, X], 2))
        found = attempt(BASELINES["slices"], problem(["x", "y"], goal), Budget(30)).trace[0]
        self.assertIn("height 2", found)
        self.assertIn("motzkin + choilam", found)
        fraction = problem(["x", "y"], scale(goal, Fraction(1, 2)))
        self.assertIn("coefficient", attempt(BASELINES["slices"], fraction, Budget(30)).trace[0])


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
        for whole, own in ((0.2, 30), (30, 0.2)):
            part = attempt_part(stalling, goal, Budget(whole), own)
            self.assertEqual(part.note, "budget")
            self.assertLess(part.seconds, 5)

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
