"""The collection says what its sources say, and the zero-aware multiplier SDP proves its goals."""

import itertools
import json
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import sympy

from ananta.domains.algebra import evaluate
from ananta.rls.polynomial import MAX_INPUT_BITS, MAX_TERMS
from experiments.rls_hard import faces, multiplier_sdp, published

RECORD = Path(__file__).parents[2] / "experiments" / "rls_hard" / "published.json"
X, Y, Z = sympy.symbols("x y z")


class Collection(unittest.TestCase):
    def test_no_form_is_negative_at_a_small_integer_point(self):
        for name, entry in published.PUBLISHED.items():
            n = multiplier_sdp.arity(entry.form)
            for z in itertools.product(range(-2, 3) if n < 5 else (-1, 0, 1), repeat=n):
                self.assertGreaterEqual(evaluate(entry.form, z), 0, (name, z))

    def test_published_identities_hold(self):
        def cyclic(term):
            turns = ({X: X, Y: Y, Z: Z}, {X: Y, Y: Z, Z: X}, {X: Z, Y: X, Z: Y})
            return sum(term.subs(turn, simultaneous=True) for turn in turns)

        quadratic = 2 * (X**2 + Y**2 + Z**2 - X * Y - X * Z - Y * Z)
        squares = cyclic((X - Y)**4 * (X * Y + 3 * X * Z + 3 * Y * Z + Z**2)**2)
        self.assertEqual(sympy.expand(
            quadratic * published.PUBLISHED["reznick T"].formula - squares), 0)
        t = sympy.Rational(1, 3)
        squares = ((1 - 2 * t) * (X * Y * (X**2 + Y**2 - 2 * Z**2))**2
                   + (Y * Z * (t * (X**2 - Y**2) - (X**2 - Z**2)))**2
                   + (X * Z * (t * (Y**2 - X**2) - (Y**2 - Z**2)))**2)
        self.assertEqual(sympy.expand(
            (X**2 + Y**2) * published.PUBLISHED["reznick M"].formula - squares), 0)

    def test_the_corrected_coefficient_restores_the_published_zero(self):
        form = published.PUBLISHED["kunert-scheiderer"].form
        self.assertEqual(evaluate(form, (1, 1, 1)), 0)

    def test_goals_fit_the_kernel(self):
        for name, index in itertools.product(published.PUBLISHED, range(published.CHANGES + 1)):
            goal = published.goal(name, index)
            self.assertLessEqual(len(goal), MAX_TERMS)
            self.assertLess(max(max(c.numerator.bit_length(), c.denominator.bit_length())
                                for c in goal.values()), MAX_INPUT_BITS)

    def test_tuning_and_reserved_seeds_are_disjoint(self):
        seeds = {split: {published.seed(name, i, split) for name in published.PUBLISHED
                         for i in range(3)} for split in published.SPLITS}
        self.assertFalse(seeds["tuning"] & seeds["confirmation"])
        with self.assertRaises(ValueError):
            published.goal("motzkin", 1, "reserved")


class Attacks(unittest.TestCase):
    def test_squares_that_the_zeros_allow_prove_what_all_squares_cannot(self):
        for name, others in (("motzkin", 0), ("reznick M", 4)):
            goal = published.goal(name, 1)
            plain = published.tried(goal, lambda g=goal: published.by_multiplier(
                multiplier_sdp.plain(g), 2))
            found = faces.zeros(goal)
            self.assertEqual(len(found.others), others)
            for zero in found.rational:
                self.assertEqual(faces.at(faces.homogeneous(goal), zero), 0)
            aware = published.tried(goal, lambda g=goal, z=found: faces.prove(g, z, (2,)))
            self.assertEqual((plain["proved"], aware["proved"]), (False, True), name)

    def test_an_exact_functional_tells_a_goal_from_a_sum_of_squares(self):
        goal = published.goal("choi-lam Q", 1)
        self.assertTrue(multiplier_sdp.separated(
            multiplier_sdp.search(multiplier_sdp.plain(goal), 0), goal))

    def test_no_equation_is_missing_where_zeros_fill_a_plane(self):
        goal = published.goal("choi-lam biform", 1)
        half = multiplier_sdp.plain(goal).half(2)
        self.assertEqual(len(multiplier_sdp.Fit(faces.scattered(goal, 1500), half).nodes), 462)

    def test_an_attack_that_runs_out_of_time_proves_nothing(self):
        with mock.patch.object(published, "ATTACK_CAP", 1):
            row = published.tried({(0,): Fraction(1)},
                                  lambda: next(n for n in itertools.count() if n < 0))
        self.assertEqual((row["verdict"], row["proved"]), ("out of time", False))


class Record(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(RECORD.read_text())
        cls.goals = {name: entry["rows"] for name, entry in cls.record["goals"].items()}

    def test_the_summary_follows_from_the_rows(self):
        self.assertEqual(json.loads(json.dumps(published.summary(self.goals))),
                         self.record["summary"])

    def test_the_rows_belong_to_the_goals(self):
        for name, rows in self.goals.items():
            for row in rows:
                goal = published.goal(name, row["index"])
                self.assertEqual(published.digest(goal), row["digest"])


if __name__ == "__main__":
    unittest.main()
