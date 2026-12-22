"""The v0 action language: each action's outcome, its diagnostic and the assembled proof."""

import unittest
from fractions import Fraction
from functools import cache

from ananta.domains import sos
from ananta.domains.algebra import monomials
from ananta.rls import VERSION, check_request
from ananta.rls.polynomial import Budget, add, compose, polynomial, scale
from ananta.rls.statement import statement
from ananta.sleb.actions import (
    Diagnostic,
    Divide,
    Invalid,
    Use,
    UseCancel,
    apply,
    diagnose,
    evidence,
    replay,
)
from ananta.sleb.library import standard

LIBRARY = standard()
ROBINSON_MULTIPLIED = 4


@cache
def items(family):
    return sos.generate(seed=0, per_family=8, families=[family])


def first(family, **knobs):
    for item in items(family):
        if all(item.knobs.get(key) == value for key, value in knobs.items()):
            claim = statement(item.problem)
            return item, claim.target, len(claim.variables)
    raise LookupError(family)


def cited(node, arity):
    slot = LIBRARY.slot(node["id"])
    names = LIBRARY.entries[slot].variables
    return slot, tuple(polynomial(node["map"][name], arity) for name in names)


def x(index, arity):
    return {tuple(int(i == index) for i in range(arity)): Fraction(1)}


class UseAction(unittest.TestCase):
    def test_use_closes_an_affine_image_with_its_generating_map(self):
        item, goal, arity = first("A.affine")
        step = apply(goal, arity, Use(*cited(item.evidence["tree"], arity)), LIBRARY)
        self.assertTrue(step.closed)
        self.assertFalse(step.dead)
        self.assertEqual(diagnose(step), Diagnostic("closed"))

    def test_use_leaves_the_other_images_of_a_sum(self):
        item, goal, arity = first("B.sum")
        slot, maps = cited(item.evidence["tree"]["of"][0], arity)
        step = apply(goal, arity, Use(slot, maps), LIBRARY)
        image = compose(LIBRARY.entries[slot].target, list(maps), arity, Budget())
        self.assertEqual(step.rest, add(goal, scale(image, Fraction(-1))))
        self.assertFalse(step.closed or step.dead)
        self.assertEqual(diagnose(step), Diagnostic("residual", step.rest))

    def test_the_wrong_lemma_leaves_a_dead_residual(self):
        item, goal, arity = first("A.affine", base="motzkin")
        _, maps = cited(item.evidence["tree"], arity)
        choilam_affine = 3
        step = apply(goal, arity, Use(choilam_affine, maps), LIBRARY)
        self.assertTrue(step.dead)
        self.assertEqual(diagnose(step).code, "dead")


class UseCancelAction(unittest.TestCase):
    def test_use_cancel_closes_a_projective_image(self):
        item, goal, arity = first("A.proj")
        step = apply(goal, arity, UseCancel(*cited(item.evidence["tree"]["of"], arity)), LIBRARY)
        self.assertTrue(step.closed)
        self.assertEqual(step.node["rule"], "cancel")

    def test_use_cancel_needs_a_multiplied_lemma_and_a_strict_multiplier(self):
        _, goal, arity = first("A.proj")
        affine = (x(0, arity), x(1, arity))
        self.assertEqual(apply(goal, arity, UseCancel(1, affine), LIBRARY),
                         Invalid("not_multiplied"))
        through_origin = (x(0, arity), x(1, arity), {})
        self.assertEqual(apply(goal, arity, UseCancel(0, through_origin), LIBRARY),
                         Invalid("not_strict"))


class DivideAction(unittest.TestCase):
    def test_divide_strips_a_unit_factor_and_keeps_the_image(self):
        item, goal, arity = first("B.product")
        image, factor = item.evidence["tree"]["of"]
        line = polynomial(factor["of"][1]["factor"], arity)
        step = apply(goal, arity, Divide((line,)), LIBRARY)
        self.assertEqual(step.join, "mul")
        self.assertFalse(step.closed or step.dead)
        self.assertTrue(apply(step.rest, arity, Use(*cited(image, arity)), LIBRARY).closed)

    def test_divide_needs_nonzero_squares_that_divide_the_goal(self):
        _, goal, arity = first("B.product")
        self.assertEqual(apply(goal, arity, Divide((x(0, arity),)), LIBRARY),
                         Invalid("not_divisible"))
        self.assertEqual(apply(goal, arity, Divide(()), LIBRARY), Invalid("no_squares"))
        self.assertEqual(apply(goal, arity, Divide(({},)), LIBRARY), Invalid("no_squares"))


class Unusable(unittest.TestCase):
    def test_actions_that_cannot_apply_are_invalid_not_errors(self):
        _, goal, arity = first("A.affine", vars=3)
        pair = (x(0, arity), x(1, arity))
        wider = (x(0, arity + 1), x(1, arity + 1))
        for code, action in [("unknown_lemma", Use(99, pair)), ("bad_map", Use(1, pair[:1])),
                             ("bad_map", Use(1, wider)), ("bad_map", Divide(wider))]:
            with self.subTest(code=code, action=action):
                self.assertEqual(apply(goal, arity, action, LIBRARY), Invalid(code))

    def test_an_expansion_past_the_kernel_limits_is_invalid(self):
        dense = {power: Fraction(1) for power in monomials(5, 4)}
        goal = {(0,) * 5: Fraction(1)}
        action = Use(ROBINSON_MULTIPLIED, (dense, dense, dense))
        self.assertEqual(apply(goal, 5, action, LIBRARY), Invalid("limit"))

    def test_a_closed_goal_takes_no_actions(self):
        with self.assertRaises(ValueError):
            apply({}, 2, Divide(({(1, 0): Fraction(1)},)), LIBRARY)


class Assembly(unittest.TestCase):
    def test_a_replayed_path_assembles_into_a_proof_the_kernel_proves(self):
        item, goal, arity = first("B.product")
        image, factor = item.evidence["tree"]["of"]
        actions = [Divide((polynomial(factor["of"][1]["factor"], arity),)),
                   Use(*cited(image, arity))]
        steps = replay(goal, arity, actions, LIBRARY)
        result = check_request({"version": VERSION, "problem": item.problem,
                                "evidence": evidence(steps, LIBRARY)})
        self.assertEqual(result["verdict"], "PROVED")
        with self.assertRaises(ValueError):
            evidence(steps[:1], LIBRARY)

    def test_replay_stops_at_the_first_invalid_or_dead_outcome(self):
        _, goal, arity = first("B.product")
        outcomes = replay(goal, arity, [Divide(()), Divide(({},))], LIBRARY)
        self.assertEqual(outcomes, [Invalid("no_squares")])
