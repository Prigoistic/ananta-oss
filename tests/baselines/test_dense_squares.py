"""Dense-square goals are what they claim to be, and the attacks that break the kind prove them."""

import dataclasses
import itertools
import json
import random
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from ananta.baselines import BASELINES, Budget
from ananta.baselines.images import FORMS, independent
from ananta.domains.algebra import add, compose, ldl, linear, mul, problem
from ananta.rls import VERSION, check_request
from ananta.rls.polynomial import MAX_INPUT_BITS, MAX_TERMS
from ananta.rls.rules import APPLY_LEMMA, judge, obligations, order
from ananta.rls.statement import statement
from experiments.rls_hard import choice_probe as probe
from experiments.rls_hard import dense_look as look
from experiments.rls_hard import dense_squares as dense

RECORD = Path(__file__).parents[2] / "experiments" / "rls_hard" / "dense_look.json"
PLAIN = ("motzkin", (linear([1, 0, 0, 0], 3), linear([0, 1, 0, 0], 3)))


def verdict(goal: dense.Goal, evidence: dict) -> str:
    return check_request({"version": VERSION, "evidence": evidence, "problem": problem(
        probe.names(goal.arity), goal.poly)})["verdict"]


class DenseSquares(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bare = dense.goal("no factor", 0)
        cls.goals = [cls.bare, dense.goal("base", 0)]

    def test_a_seed_gives_the_same_goal_twice(self):
        self.assertEqual(dense.goal("no factor", 0), self.bare)
        self.assertNotEqual(dense.goal("no factor", 1).poly, self.bare.poly)

    def test_tuning_and_reserved_seeds_are_disjoint(self):
        seeds = {split: {dense.seed(name, i, split) for name in dense.SETTINGS for i in range(144)}
                 for split in dense.SPLITS}
        self.assertEqual({len(dense.SETTINGS) * 144}, {len(s) for s in seeds.values()})
        self.assertFalse(seeds["tuning"] & seeds["confirmation"])
        with self.assertRaises(ValueError):
            dense.goal("base", 0, "reserved")

    def test_a_goal_is_exactly_its_image_and_its_squares_within_the_kernels_limits(self):
        for goal in self.goals:
            planted = probe.expanded((goal.lemma, goal.maps, goal.factor), goal.arity)
            self.assertEqual(goal.poly, add(planted, *(mul(s, s) for s in goal.squares)))
            self.assertLessEqual(len(goal.poly), MAX_TERMS)
            for c in goal.poly.values():
                self.assertLess(max(c.numerator.bit_length(), c.denominator.bit_length()),
                                MAX_INPUT_BITS)

    def test_an_exact_functional_shows_that_a_goal_is_no_sum_of_squares(self):
        for goal in self.goals:
            cone = dense.Cone(goal.poly, goal.arity)
            solved = cone.solve(goal.poly)
            self.assertLess(solved.margin, 0)
            y = dense.separation(cone, goal.poly, solved)
            self.assertLess(sum(c * y[m] for m, c in goal.poly.items()), 0)
            self.assertIsNotNone(ldl([[y[dense.times(a, b)] for b in cone.half]
                                      for a in cone.half]))

    def test_the_squares_alone_are_a_sum_of_squares(self):
        squares = add(*(mul(s, s) for s in self.bare.squares))
        cone = dense.Cone(squares, 3)
        solved = cone.solve(squares)
        self.assertGreater(solved.margin, 0)
        self.assertIsNone(dense.separation(cone, squares, solved))

    def test_told_the_maps_the_kernel_accepts_a_proof_and_other_maps_give_none(self):
        for goal in self.goals:
            self.assertEqual(verdict(goal, dense.told(goal, Budget(60))), "PROVED")
            other = dataclasses.replace(goal, lemma=PLAIN[0], maps=PLAIN[1])
            self.assertIsNone(dense.told(other, Budget(60)))

    def test_the_images_weights_are_exactly_symmetric_as_the_kernel_demands(self):
        goal = self.goals[1]
        solved = dense.Cone(goal.poly, 3).solve(goal.poly, [
            dense.image((goal.lemma, goal.maps), 3), dense.image(PLAIN, 3)])
        for weight in solved.weights:
            np.testing.assert_array_equal(weight, weight.T)

    def test_a_quadratic_multiplier_proves_goals_without_a_lemma(self):
        far = dense.drawn(dense.Setting(factor=False, share=0.01), "a test")
        for attack, goal in ((look.multiplier, self.goals[1]), (look.multiplier, far),
                             (look.ball, self.bare)):
            evidence = attack(goal.poly, goal.arity, Budget(60))
            self.assertEqual(evidence["lemmas"], [])
            self.assertEqual(verdict(goal, evidence), "PROVED")

    def test_the_dual_finds_the_planted_choice_in_a_long_list(self):
        goal = self.bare
        picks = look.listed(goal, [], dense.SETTINGS["no factor"].values, random.Random(0))
        self.assertEqual(len(picks), look.LIST)
        evidence = look.columns(goal.poly, 3, look.from_list(picks), Budget(60), [])
        self.assertEqual(verdict(goal, evidence), "PROVED")
        self.assertIsNone(look.columns(goal.poly, 3, look.from_list([PLAIN]), Budget(60), []))

    def test_the_dual_gives_maps_that_no_list_holds(self):
        price = look.from_dual(np.random.default_rng(0))
        evidence = look.columns(self.bare.poly, 3, price, Budget(60), [])
        self.assertEqual(verdict(self.bare, evidence), "PROVED")

    def test_the_rules_list_holds_the_choices_that_the_rule_leaves(self):
        family = (Fraction(-1), Fraction(0), Fraction(2))
        for factor in (False, True):
            setting = dense.Setting(arity=2, factor=factor, values=family, squares=10)
            poly = dense.drawn(setting, "a test").poly
            steps = obligations(APPLY_LEMMA, statement(problem(probe.names(2), poly)))
            turn, left = order(poly, 2), set()
            for name, one, two in itertools.product(
                    FORMS, *[tuple(itertools.product(family, repeat=3))] * 2):
                shown = [compose(FORMS[name], [linear([
                    *(r[1 + i] if i in turn[:place + 1] else 0 for i in range(2)), r[0]], 2)
                    for r in (one, two)], 2) for place in range(2)]
                if independent((one, two)) and all(
                        judge(o, image).code != "dead"
                        for step, image in zip(steps, shown, strict=True) for o in step):
                    left.add((name, one, two))
            length, picks = look.rule_list(poly, 2, family, np.random.default_rng(0))
            self.assertEqual({(name, *(tuple(probe.row(m, 2)) for m in maps))
                              for name, maps in picks}, left)
            self.assertAlmostEqual(4 * length, len(left))

    def test_a_family_without_a_fitting_map_gives_an_empty_list(self):
        low = {(0, 0): Fraction(1, 100), (2, 0): Fraction(1), (0, 2): Fraction(1)}
        for family in ((Fraction(0), Fraction(2)), (Fraction(-1), Fraction(1))):
            self.assertEqual(look.rule_list(low, 2, family, np.random.default_rng(0)), (0, []))

    def test_every_registered_baseline_is_tried_and_judged_by_the_kernel(self):
        square = {(2, 0): Fraction(1), (1, 1): Fraction(-2), (0, 2): Fraction(1)}
        row = look.registered(square)
        self.assertEqual(row["digest"], look.digest(square))
        self.assertLessEqual(set(BASELINES), set(row))
        self.assertEqual([row[name]["outcome"] for name in ("sdp_newton", "columns")],
                         ["proved", "gave up"])

    def test_the_rows_of_another_machine_replace_finished_units(self):
        rows = [{"plane": {"outcome": outcome}} for outcome in ("proved", "gave up")]
        with tempfile.TemporaryDirectory() as folder:
            units, measured = Path(folder), Path(folder) / "measured.json"
            measured.write_text(json.dumps({"machine": "another", "try 1": {"even squares": rows}}))
            finished = [look.unit(units, "even squares", index, "baselines") for index in (0, 1)]
            finished[0].write_text("{}")
            look.take_baselines(measured, "try 1", units)
            self.assertEqual([look.kept(path, self.fail) for path in finished],
                             [{"baseline_machine": "another", **row} for row in rows])

    def test_parts_are_joined_only_where_they_agree(self):
        part = {"digest": "one", "told": 1}
        self.assertEqual(look.joined([part, {"digest": "one", "plane": 2}]), {**part, "plane": 2})
        for other in ({"digest": "two"}, {"digest": "one", "told": 2}):
            with self.assertRaises(ValueError):
                look.joined([part, other])

    def test_the_record_covers_every_setting_and_its_summary_recomputes(self):
        record = json.loads(RECORD.read_text())["settings"]
        self.assertEqual(list(record), list(dense.SETTINGS))
        for row in record.values():
            self.assertEqual(row["summary"], look.summary(row["goals"]))
            self.assertGreaterEqual(len(row["goals"]), 8)
            self.assertLessEqual({goal["planted_lemma"] for goal in row["goals"]}, set(FORMS))
            self.assertTrue(all(goal["baseline_machine"] for goal in row["goals"]))


if __name__ == "__main__":
    unittest.main()
