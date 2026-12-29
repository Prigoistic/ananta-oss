"""The five searches for lemma images: what each proves, what it refuses, and when it stops."""

import copy
import functools
import itertools
import time
import unittest
from fractions import Fraction

from ananta.baselines import BASELINES, Budget, OutOfBudget, attempt
from ananta.baselines.cone import Cone
from ananta.baselines.sdp import solve_gram, target
from ananta.domains import sos
from ananta.domains.algebra import (
    add,
    compose,
    const,
    degree,
    evaluate,
    linear,
    monomials,
    mul,
    power,
    problem,
    scale,
    var,
)

SEARCHES = ("columns", "below", "descent", "plane", "outliers")
ONE, X, Y = const(1, 2), var(0, 2), var(1, 2)
MOTZKIN = sos.dehomogenized(sos.FORMS["motzkin"])


def line(*row):
    """An affine form in x and y, by its slopes and its constant."""
    return linear([Fraction(c) for c in row], 2)


def square(*terms):
    return power({(i, j): Fraction(c) for i, j, c in terms}, 2, 2)


def image(form, one, two):
    return compose(sos.dehomogenized(sos.FORMS[form]), [line(*one), line(*two)], 2)


def tilted(slope, factor):
    """(f(m) - slope * l) * factor^2 + s^2. The image, l and s are all zero at (4/5, -3/5), so any
    slope but 0 makes the goal false, and a small one only next to that point."""
    bare = add(image("motzkin", (2, 1, 0), (1, -2, -1)), scale(line(3, 4, 0), -slope))
    return add(mul(bare, factor, factor), square((1, 0, 1), (0, 1, -2), (0, 0, -2)))


FRACTIONS = add(mul(image("motzkin", ("-1/2", 4, 1), ("5/2", 3, "1/3")),
                    power(line(1, -1, 1), 2, 2)),
                square((2, 1, 2), (0, 3, -1), (1, 3, 2)))
GOALS = {
    "columns": tilted(0, line(0, -1, 1)),
    "below": add(scale(image("motzkin", (2, 1, 0), (1, -2, -1)), 2),
                 square((1, 3, 1), (0, 1, -2), (2, 0, -2))),
    "descent": FRACTIONS,
    "plane": FRACTIONS,
    "outliers": add(mul(image("choilam", (0, "5/2", 0), ("5/2", "4/3", 0)),
                        power(line(-1, 1, 1), 2, 2)),
                    square((2, 1, -1), (0, 4, -1), (3, 0, -1)),
                    square((1, 3, 2), (1, 1, -1), (2, 1, 2)),
                    square((3, 1, 2), (1, 1, -2), (0, 2, -1))),
}


def busy(arity, k):
    """(1 + |x|^2)^k, which lies above most images. For k = 4 it is a square on every plane."""
    return problem("xyztuv"[:arity], power(
        add(const(1, arity), *(power(var(i, arity), 2, arity) for i in range(arity))), k, arity))


def barely_false(name):
    """A goal of the search's own kind: only `below` takes none with a factor."""
    return tilted(Fraction(1, 10**9), ONE if name == "below" else line(0, -1, 1))


@functools.cache
def refused(name):
    return attempt(BASELINES[name], problem("xy", barely_false(name)), Budget(30))


class ImageSearches(unittest.TestCase):
    def test_each_proves_a_goal_of_its_kind_from_the_training_lemmas(self):
        """The goals differ in what makes them hard: an unknown factor, an image taken twice under
        a square of higher degree, maps with fractions, three squares that hide the image where
        only x is free. None is a sum of squares, so each proof needs a lemma."""
        library = {lemma.id for form in sos.TRAIN_FORMS
                   for lemma in (sos.BASES[form].multiplied, sos.BASES[form].affine)}
        for name, goal in GOALS.items():
            with self.subTest(name):
                small = scale(goal, 1 / max(map(abs, goal.values())))
                self.assertLess(solve_gram(small, monomials(2, degree(goal) // 2), Budget(30))[1],
                                -1e-5)
                result = attempt(BASELINES[name], problem("xy", goal), Budget(30))
                self.assertEqual(result.verdict, "PROVED", result)
                self.assertLessEqual({record["id"] for record in result.evidence["lemmas"]},
                                     library)

    def test_the_right_image_does_not_prove_a_goal_that_is_barely_false(self):
        point = (Fraction(4, 5) + Fraction(3, 10**12), Fraction(-3, 5))
        for name in SEARCHES:
            with self.subTest(name):
                self.assertLess(evaluate(barely_false(name), point), 0)
                self.assertEqual((refused(name).evidence, refused(name).note), (None, "gave up"))
                self.assertNotIn("out of reach", " ".join(refused(name).trace))
                true = tilted(0, ONE if name == "below" else line(0, -1, 1))
                result = attempt(BASELINES[name], problem("xy", true), Budget(30))
                self.assertEqual(result.verdict, "PROVED", result)

    def test_every_goal_gets_the_short_lists_of_coefficients_first(self):
        """A search cannot know which coefficients a goal was made with."""
        for name in ("below", "outliers"):
            with self.subTest(name):
                lists = [entry.split()[0] for entry in refused(name).trace
                         if "coefficients" in entry]
                self.assertEqual(lists, ["5", "27", "93"])

    def test_goals_out_of_reach_are_declined_at_once_with_the_reason(self):
        seven = [var(i, 7) for i in range(7)]
        many = add(compose(MOTZKIN, seven[:2], 7), *(mul(v, v) for v in seven[2:]))
        below_zero = "a point below zero"
        goals = {
            "another kind": ("only forall_real_nonnegative is supported",
                             {**problem("xy", MOTZKIN), "kind": "forall_real_positive"}),
            "a constraint": ("problem must contain exactly",
                             {**problem("xy", MOTZKIN), "constraints": []}),
            "one variable": ("1 variables",
                             problem("x", compose(MOTZKIN, [var(0, 1), const(2, 1)], 1))),
            "seven variables": ("7 variables", problem("abcdefg", many)),
            "an odd degree": ("degree 7", problem("xy", add(MOTZKIN, power(X, 7, 2)))),
            "a quartic": ("degree 4", problem("xy", add(power(X, 4, 2), power(Y, 4, 2)))),
            "zero": ("degree 0", problem("xy", {})),
            "a constant": ("degree 0", problem("xy", ONE)),
            "325 terms": ("more than 256 terms", problem("xy", power(add(ONE, X, Y), 24, 2))),
            "false on the grid": (below_zero,
                                  problem("xy", mul(X, X, add(MOTZKIN, const(-1, 2))))),
            "false off the grid": (below_zero,
                                   problem("xy", tilted(Fraction(1, 100), line(0, -1, 1)))),
        }
        for name in SEARCHES:
            for label, (reason, goal) in goals.items():
                with self.subTest(label, baseline=name):
                    budget = Budget(30)
                    self.assertIsNone(BASELINES[name](goal, budget))
                    self.assertIn(f"out of reach: {reason}", budget.trace[-1])
                    self.assertEqual(budget.calls, 0)
                    self.assertGreater(budget.left(), 28)

    def test_a_goal_too_large_for_the_sdp_is_declined_at_once(self):
        for name in ("columns", "descent"):
            budget = Budget(30)
            self.assertIsNone(BASELINES[name](problem("xy", add(MOTZKIN, power(X, 64, 2))), budget))
            self.assertIn("out of reach", budget.trace[-1])
            self.assertGreater(budget.left(), 28)

    def test_each_stops_soon_after_its_budget(self):
        """Unstopped, each spends several seconds on its goal. Three seconds take `columns` past its
        first SDP and into the pricing, and a small SDP leaves `descent` in the middle of its
        descents. One attempt in three is enough, for the sake of a busy machine."""
        for name in SEARCHES:
            with self.subTest(name):
                goal = busy(4, 3 if name == "descent" else 4)
                seconds = 3 if name == "columns" else 1
                tries = (attempt(BASELINES[name], goal, Budget(seconds)) for _ in range(3))
                self.assertTrue(any(found.note == "budget" and found.seconds < seconds + 1.5
                                    for found in tries))

    def test_an_sdp_ends_early_when_the_budget_does(self):
        cone = Cone(target(busy(4, 4))[1])
        whole = Budget(60)
        self.assertIsNotNone(cone.solve([], whole))
        needed = whole.seconds - whole.left()
        short = Budget(needed / 10)
        with self.assertRaises(OutOfBudget):
            cone.solve([], short)
        self.assertLess(short.seconds - short.left(), 0.8 * needed)

    def test_below_looks_at_the_clock_while_it_adds_images_up(self):
        """The test above may stop it before it comes to that. Nothing stops it here."""
        looks = []

        class Watched(Budget):
            def tick(self):
                looks.append(time.perf_counter())
                super().tick()

        result = attempt(BASELINES["below"], busy(4, 4), Watched(60))
        self.assertIn("too many sums of 3 images", result.trace)
        self.assertLess(max(after - before for before, after in itertools.pairwise(looks)), 1)

    def test_a_large_remainder_costs_neither_time_nor_memory(self):
        """The image leaves two terms of degree 40, and 211 monomials for a Gram matrix. An SDP that
        large takes over 3 GB, and nothing can stop it."""
        goal = add(MOTZKIN, power(X, 40, 2), power(Y, 40, 2), power(X, 2, 2))
        self.assertLess(attempt(BASELINES["below"], problem("xy", goal), Budget(1)).seconds, 2)

    def test_below_gives_up_on_a_list_with_too_many_maps(self):
        budget = Budget(30)
        self.assertIsNone(BASELINES["below"](busy(6, 3), budget))
        self.assertIn("too many choilam", budget.trace[-1])

    def test_columns_finds_an_image_of_any_simple_weight(self):
        goal = scale(tilted(0, line(0, -1, 1)), Fraction(1, 7))
        result = attempt(BASELINES["columns"], problem("xy", goal), Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)

    def test_descent_finds_maps_from_the_longest_list(self):
        goal = add(mul(image("motzkin", ("-1/2", 4, 1), ("5/4", 3, "1/3")),
                       power(line(1, -1, 1), 2, 2)),
                   square((2, 1, 2), (0, 3, -1), (1, 3, 2)))
        result = attempt(BASELINES["descent"], problem("xy", goal), Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)

    def test_a_goal_that_is_zero_at_a_point_is_not_taken_for_a_false_one(self):
        """At (2, 2) both parts are zero, and floating point says -1.5e-8."""
        goal = add(image("motzkin", (1, 0, -1), (0, 1, -1)),
                   square((2, 12, "1/3"), (1, 13, "1/5"), (1, 12, "-16/15")))
        result = attempt(BASELINES["below"], problem("xy", goal), Budget(30))
        self.assertEqual(result.verdict, "PROVED", result)

    def test_kernel_calls_count_against_the_cap(self):
        """Every proof here takes more than one call: its parts are checked before the whole."""
        for name, goal in GOALS.items():
            for cap in (0, 1):
                with self.subTest(name, cap=cap):
                    result = attempt(BASELINES[name], problem("xy", goal),
                                     Budget(30, checker_calls=cap))
                    self.assertEqual((result.verdict, result.note), ("UNKNOWN", "checker calls"))

    def test_the_answer_is_the_same_each_time_and_under_a_larger_budget(self):
        for name, goal in GOALS.items():
            with self.subTest(name):
                first = BASELINES[name](problem("xy", goal), Budget(30))
                kept = copy.deepcopy(first)
                for record in first["lemmas"]:
                    record["statement"].clear()
                    record["proof"].clear()
                self.assertEqual(BASELINES[name](problem("xy", goal), Budget(60)), kept)


if __name__ == "__main__":
    unittest.main()
