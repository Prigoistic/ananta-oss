"""Rules and the obligations they set: what a partly filled lemma application must satisfy."""

import random
import unittest
from fractions import Fraction

from ananta.rls.polynomial import (
    Budget,
    LimitExceeded,
    add,
    compose,
    evaluate,
    multiply,
    scale,
)
from ananta.rls.rules import (
    APPLY_LEMMA,
    APPLY_MULTIPLIED_LEMMA,
    RULES,
    Rule,
    judge,
    obligations,
    order,
    probes,
)
from ananta.rls.statement import Statement

MOTZKIN = {(4, 2): Fraction(1), (2, 4): Fraction(1), (2, 2): Fraction(-3), (0, 0): Fraction(1)}
NAMES = ("x0", "x1", "x2")


def line(*coefficients):
    """c0 * x0 + ... + the last coefficient as the constant."""
    *slopes, offset = coefficients
    arity = len(slopes)
    terms = {tuple(int(i == j) for j in range(arity)): Fraction(c) for i, c in enumerate(slopes)}
    return {power: c for power, c in {**terms, (0,) * arity: Fraction(offset)}.items() if c}


def image(maps, arity):
    return compose(MOTZKIN, maps, arity, Budget())


def goal(maps, arity):
    return Statement(NAMES[:arity], image(maps, arity))


def codes(step, maps, arity):
    return {o.kind: judge(o, image(maps, arity)).code for o in step}


class WorkedExample(unittest.TestCase):
    """The example of docs/design/2026-12-27-phase3-redesign.md §3: a = x0 + 1, b = 2 x0 - x1."""

    def setUp(self):
        self.goal = goal([line(1, 0, 1), line(2, -1, 0)], 2)
        self.first, self.second = obligations(APPLY_LEMMA, self.goal)

    def test_the_axis_obligation_shows_the_goals_own_terms_there(self):
        axis, face = self.first
        self.assertEqual((axis.kind, axis.free, face.kind, face.free), ("axis", (0,), "face", (0,)))
        self.assertEqual(axis.shown, {(6, 0): 20, (5, 0): 48, (4, 0): 28, (3, 0): -8, (2, 0): -8,
                                      (0, 0): 1})
        axis, face = self.second
        self.assertEqual((axis.free, face.free), ((1,), (0, 1)))
        self.assertEqual(axis.shown, {(0, 4): 1, (0, 2): -2, (0, 0): 1})
        self.assertEqual(face.shown, self.goal.target)

    def test_the_right_fills_meet_every_obligation(self):
        self.assertEqual(codes(self.first, [line(1, 0, 1), line(2, 0, 0)], 2),
                         {"axis": "met", "face": "met"})
        self.assertEqual(codes(self.second, [line(1, 0, 1), line(2, -1, 0)], 2),
                         {"axis": "met", "face": "met"})

    def test_a_wrong_sign_passes_on_the_axis_and_dies_on_the_face(self):
        wrong = [line(1, 0, 1), line(2, 1, 0)]
        self.assertEqual(codes(self.second, wrong, 2), {"axis": "met", "face": "dead"})
        dead = judge(self.second[1], image(wrong, 2))
        self.assertEqual(evaluate(dead.residual, dead.witness), -512)


class MultipliedLemma(unittest.TestCase):
    def test_its_image_is_the_base_form_and_not_the_lemma(self):
        """The step cancels the multiplier, so it subtracts f(m) and not (a^2 + b^2 + 1) f(m)."""
        maps = [line(1, 0, 1), line(2, -1, 0)]
        multiplier = {(2, 0): Fraction(1), (0, 2): Fraction(1), (0, 0): Fraction(1)}
        lemma = multiply(multiplier, MOTZKIN, Budget())
        for step in obligations(APPLY_MULTIPLIED_LEMMA, goal(maps, 2)):
            self.assertEqual(codes(step, maps, 2), {"axis": "met", "face": "met"})
            multiplied = compose(lemma, maps, 2, Budget())
            self.assertNotIn("met", [judge(o, multiplied).code for o in step])


class Order(unittest.TestCase):
    def test_the_variable_whose_axis_keeps_most_terms_comes_first(self):
        target = {(9, 0, 0): Fraction(1), (0, 0, 1): Fraction(1), (0, 0, 2): Fraction(1),
                  (3, 3, 0): Fraction(1), (0, 0, 0): Fraction(1)}
        self.assertEqual(order(target, 3), (2, 0, 1))

    def test_equal_axes_keep_the_statements_order(self):
        self.assertEqual(order({(2, 0, 0): Fraction(1), (0, 0, 2): Fraction(1)}, 3), (0, 2, 1))

    def test_each_step_frees_one_more_variable_in_that_order(self):
        statement = goal([line(0, 1, 2, 1), line(0, 0, 1, 0)], 3)
        self.assertEqual(order(statement.target, 3), (2, 0, 1))
        steps = obligations(APPLY_LEMMA, statement)
        self.assertEqual([[o.free for o in step] for step in steps],
                         [[(2,), (2,)], [(0,), (0, 2)], [(1,), (0, 1, 2)]])


class Judging(unittest.TestCase):
    def test_the_first_probes_are_the_eight_points_s1_used(self):
        thirds = ((-2, 3, 0), (-1, 2, -5), (-6, 4, 4), (-2, -3, -5), (1, 0, 4), (-3, 6, -6),
                  (0, 5, 0), (-6, -3, -6))
        self.assertEqual(probes(3, 8), tuple(tuple(Fraction(x, 3) for x in point)
                                          for point in thirds))

    def test_a_residual_that_no_probe_makes_negative_stays_open(self):
        statement = Statement(("x0",), add(image([line(1, 0), line(0, 1)], 1), {(2,): Fraction(1)}))
        (step,) = obligations(APPLY_LEMMA, statement)
        found = judge(step[0], image([line(1, 0), line(0, 1)], 1))
        self.assertEqual((found.code, found.residual, found.witness),
                         ("open", {(2,): Fraction(1)}, None))

    def test_a_fill_is_tried_at_sixty_four_points(self):
        """More or fewer would change which fills a search prunes."""
        points = probes(3, 65)
        squares = {(2, 0, 0): Fraction(1), (0, 2, 0): Fraction(1), (0, 0, 2): Fraction(1)}
        for place, code in ((63, "dead"), (64, "open")):
            point = points[place]
            only_there = add(squares, line(*(-2 * x for x in point),
                                           sum(x * x for x in point) - Fraction(1, 100)))
            _, face = obligations(APPLY_LEMMA, Statement(NAMES, only_there))[-1]
            with self.subTest(place):
                self.assertEqual(judge(face, {}).code, code)

    def test_a_probe_value_past_the_arithmetic_limits_decides_nothing(self):
        (step,) = obligations(APPLY_LEMMA, Statement(("x0",), {(6,): Fraction(1, 2**2040)}))
        self.assertEqual(judge(step[0], {}).code, "open")

    def test_a_residual_past_the_arithmetic_limits_gets_no_verdict(self):
        (step,) = obligations(APPLY_LEMMA, Statement(("x0",), {(2,): Fraction(1, 2**1500)}))
        with self.assertRaises(LimitExceeded):
            judge(step[0], {(2,): Fraction(1, 3**1000)})

    def test_an_image_over_other_variables_is_refused_even_where_the_goal_vanishes(self):
        only_mixed = Statement(NAMES[:2], {(1, 1): Fraction(1)})
        for step in obligations(APPLY_LEMMA, only_mixed):
            for obligation in step:
                for arity in (1, 3):
                    with self.subTest(obligation.kind, arity=arity), self.assertRaises(ValueError):
                        judge(obligation, {(0,) * arity: Fraction(1)})

    def test_terms_off_the_face_are_not_held_against_a_partial_fill(self):
        statement = goal([line(1, 0, 1), line(2, -1, 0)], 2)
        axis, face = obligations(APPLY_LEMMA, statement)[0]
        unfinished = add(image([line(1, 0, 1), line(2, 0, 0)], 2), {(1, 1): Fraction(7)})
        self.assertEqual([judge(o, unfinished).code for o in (axis, face)], ["met", "met"])

    def test_a_dead_fill_has_no_completion(self):
        """Whatever the later variables add, the finished residual is negative at the witness."""
        rng, dead = random.Random(0), 0
        for _ in range(150):
            arity = rng.choice((2, 3))
            maps = [line(*(rng.randint(-2, 2) for _ in range(arity + 1))) for _ in range(2)]
            statement = goal(maps, arity)
            turn = order(statement.target, arity)
            place = rng.randrange(arity)
            filled = [line(*(rng.randint(-2, 2) if i in turn[:place + 1] else 0
                             for i in range(arity)), rng.randint(-2, 2)) for _ in range(2)]
            for obligation in obligations(APPLY_LEMMA, statement)[place]:
                found = judge(obligation, image(filled, arity))
                self.assertEqual(found.obligation, obligation)
                self.assertEqual(found.code == "met", not found.residual)
                self.assertEqual(found.code == "dead", found.witness is not None)
                if found.code != "dead":
                    continue
                dead += 1
                later = [add(m, line(*(rng.randint(-5, 5) if i in turn[place + 1:] else 0
                                       for i in range(arity)), 0)) for m in filled]
                finished = add(statement.target, scale(image(later, arity), Fraction(-1)))
                self.assertLess(evaluate(finished, found.witness), 0)
                self.assertEqual(evaluate(finished, found.witness),
                                 evaluate(found.residual, found.witness))
        self.assertGreater(dead, 100)


class Rules(unittest.TestCase):
    FIELDS = {"name": "apply_lemma", "version": 1, "conclusion": "lemma",
              "obligations": ("axis", "face"), "soundness": "why"}

    def test_the_id_covers_every_field(self):
        changes = [{"name": "other"}, {"version": 2}, {"conclusion": "cancel"},
                   {"obligations": ("face",)}, {"obligations": ("face", "axis")},
                   {"soundness": "because"}]
        ids = {Rule(**self.FIELDS | change).id for change in changes}
        self.assertEqual(len(ids | {Rule(**self.FIELDS).id}), len(changes) + 1)

    def test_a_rule_that_names_no_kernel_rule_or_obligation_is_refused(self):
        wrong = {"name": ("", "apply lemma", 1), "version": (0, True), "conclusion": ("guess",),
                 "obligations": (("axis", "axis"), ("edge",), ({},), (1,), ["axis"], {"axis"}, ""),
                 "soundness": ("", 1)}
        for key, values in wrong.items():
            for value in values:
                with self.subTest(key, value=value), self.assertRaises(ValueError):
                    Rule(**self.FIELDS | {key: value})

    def test_an_obligation_names_its_rule_and_goal(self):
        statement = goal([line(1, 0, 1), line(2, -1, 0)], 2)
        for rule in RULES:
            for step in obligations(rule, statement):
                self.assertEqual([(o.rule, o.goal) for o in step],
                                 [(rule.id, statement.identifier())] * 2)

    def test_a_rule_sets_the_kinds_it_declares_in_its_own_order(self):
        for kinds in (("face",), ("face", "axis")):
            rule = Rule(**self.FIELDS | {"obligations": kinds})
            (step,) = obligations(rule, goal([line(1, 1), line(1, 0)], 1))
            self.assertEqual(tuple(o.kind for o in step), kinds)


if __name__ == "__main__":
    unittest.main()
