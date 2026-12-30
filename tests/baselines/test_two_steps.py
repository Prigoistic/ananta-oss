"""Two-step goals are what they claim to be, and the attacks that break the designs prove them."""

import itertools
import json
import random
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from ananta.baselines import BASELINES, Budget
from ananta.domains.algebra import add, const, evaluate, mul, scale
from ananta.rls.polynomial import MAX_INPUT_BITS, MAX_TERMS
from experiments.rls_hard import multiplier_sdp as sdp
from experiments.rls_hard import two_steps as steps

RECORD = Path(__file__).parents[2] / "experiments" / "rls_hard" / "two_steps.json"
ELLIPSE = {(2, 0): Fraction(1), (0, 2): Fraction(1, 10**8), (0, 0): Fraction(-1)}
PARABOLA = {(0, 2): Fraction(1), (1, 0): Fraction(1), (0, 0): Fraction(-2)}
ON_BOTH = mul({(0, 0): Fraction(1), (2, 0): Fraction(1), (0, 2): Fraction(1)},
              add(mul(ELLIPSE, ELLIPSE), mul(PARABOLA, PARABOLA)))


class TwoSteps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positive = steps.goal("sum, 0.5", 0)
        cls.zeros = steps.goal("sum with zeros, 0.5", 0)
        cls.means = steps.goal("am-gm with zeros, 0.01", 0)
        cls.goals = [cls.positive, cls.zeros, cls.means]

    def test_every_core_is_proved_from_the_training_lemmas(self):
        for name, make in steps.CORES.items():
            core = next(filter(None, (make(random.Random(i)) for i in itertools.count())))
            self.assertTrue(steps.accepted(core.poly, core.node, Budget(60), steps.LEMMAS), name)

    def test_told_proves_that_a_goal_is_its_core_under_squares(self):
        for goal in self.goals:
            self.assertTrue(steps.told(goal, Budget(60)))
            self.assertLessEqual(len(goal.poly), MAX_TERMS)
            self.assertLess(max(max(c.numerator.bit_length(), c.denominator.bit_length())
                                for c in goal.poly.values()), MAX_INPUT_BITS)

    def test_tuning_and_reserved_seeds_are_disjoint(self):
        seeds = {split: {steps.seed(name, i, split) for name in steps.SETTINGS for i in range(144)}
                 for split in steps.SPLITS}
        self.assertEqual({len(steps.SETTINGS) * 144}, {len(s) for s in seeds.values()})
        self.assertFalse(seeds["tuning"] & seeds["confirmation"])
        with self.assertRaises(ValueError):
            steps.goal("sum, 0.5", 0, "reserved")

    def test_an_exact_functional_tells_a_goal_from_a_sum_of_squares(self):
        self.assertTrue(self.positive.separated)
        squares = add(self.positive.poly, scale(self.positive.core.poly, -1))
        self.assertFalse(sdp.separated(sdp.search(sdp.plain(squares), 0), squares))

    def test_one_multiplier_proves_a_goal_without_a_lemma_unless_it_has_zeros(self):
        for goal, proved in ((self.positive, True), (self.zeros, False), (self.means, False)):
            self.assertEqual(steps.by_multiplier(sdp.plain(goal.poly), 2, Budget(60)), proved)

    def test_a_proof_survives_rounding_where_the_fitted_basis_is_far_from_the_monomials(self):
        goal = steps.goal("sum, 4 variables, 0.01", 4)
        self.assertTrue(steps.by_multiplier(sdp.plain(goal.poly), 2, Budget(60)))

    def test_a_correction_is_exactly_symmetric(self):
        fit = sdp.search(sdp.plain(self.positive.poly), 2).fit
        gram = fit.smallest(np.random.default_rng(0).normal(size=len(fit.nodes)))
        self.assertTrue((gram == gram.T).all())

    def test_rational_zeros_are_found_and_repair_the_multiplier(self):
        found = steps.rational(self.zeros.poly, steps.singular(self.zeros.poly))
        self.assertTrue(found)
        for zero in found:
            self.assertEqual(evaluate(self.zeros.poly, zero[1:]), 0)
        self.assertTrue(steps.by_zeros(self.zeros.poly, Budget(60)))

    def test_other_zeros_give_the_images_of_am_gm_away(self):
        self.assertFalse(steps.by_zeros(self.means.poly, Budget(60)))
        self.assertTrue(steps.by_ideal(self.means.poly, Budget(60)))

    def test_a_view_leads_back_to_its_goal(self):
        for goal in self.goals:
            view = goal.core.face(goal.poly)
            self.assertEqual(view.back(view.poly, view.degree), goal.poly)
            self.assertFalse(any(view.back(poly, view.degree) for poly in view.free(2)))

    def test_the_ideal_view_works_in_either_order_where_the_lift_is_far_from_unique(self):
        for u, v in itertools.permutations((ELLIPSE, PARABOLA)):
            self.assertTrue(steps.by_multiplier(sdp.in_ideal(ON_BOTH, u, v), 0, Budget(60)))

    def test_a_solver_that_stops_early_does_not_claim_that_there_is_no_room(self):
        found = sdp.search(sdp.in_ideal(ON_BOTH, ELLIPSE, PARABOLA), 2)
        self.assertGreater(found.bound, 0)

    def test_a_goal_off_the_ideal_has_no_view(self):
        self.assertIsNone(self.means.core.face(add(self.means.poly, const(1, 2))))

    def test_the_record_covers_every_shape_and_its_counts_follow_from_its_rows(self):
        record = json.loads(RECORD.read_text())
        cells = [(row["variables"], row["degree"], row["multiplier"]) for row in record["table"]]
        self.assertEqual(cells, [(n, d, extra) for n, d in steps.shapes()
                                 for extra in steps.multipliers(n, d)])
        for row, cell in zip(record["table"], cells, strict=True):
            self.assertEqual(steps.checkable(*cell),
                             row.get("proof", {}).get("outcome") == "proved")
        self.assertEqual(list(record["settings"]), list(steps.SETTINGS))
        for setting in record["settings"].values():
            self.assertEqual(setting["summary"], steps.summary(setting["goals"]))
            for goal in setting["goals"]:
                self.assertLessEqual({"baseline_machine", *BASELINES}, set(goal))


if __name__ == "__main__":
    unittest.main()
