"""The v0 action language: each action's outcome, its diagnostic and the assembled proof."""

import unittest
from dataclasses import replace
from fractions import Fraction
from functools import cache

from ananta.domains import sos
from ananta.domains.algebra import monomials, problem
from ananta.rls import VERSION, check_request
from ananta.rls.polynomial import Budget, add, compose, polynomial, scale
from ananta.rls.proof import Rejected
from ananta.rls.rules import probes
from ananta.rls.statement import statement
from ananta.sleb.actions import (
    Diagnostic,
    Divide,
    Invalid,
    Use,
    UseCancel,
    diagnose,
    evidence,
    extend,
    replay,
)
from ananta.sleb.library import Library, standard

LIBRARY = standard()
MOTZKIN_MULTIPLIED, MOTZKIN_AFFINE, ROBINSON_MULTIPLIED = 0, 1, 4


@cache
def items(family):
    return sos.generate(seed=0, per_family=8, families=[family])


def first(family, **knobs):
    for item in items(family):
        if all(item.knobs.get(key) == value for key, value in knobs.items()):
            return item, statement(item.problem)
    raise LookupError(family)


def claim_of(poly, arity):
    return statement(problem([f"x{i}" for i in range(arity)], poly))


def cited(node, arity):
    slot = LIBRARY.slot(node["id"])
    names = LIBRARY.entries[slot].variables
    return slot, tuple(polynomial(node["map"][name], arity) for name in names)


def x(index, arity):
    return {tuple(int(i == index) for i in range(arity)): Fraction(1)}


def first_step(claim, action):
    return extend(claim, [], action, LIBRARY)


class UseAction(unittest.TestCase):
    def test_use_closes_an_affine_image_with_its_generating_map(self):
        item, claim = first("A.affine")
        arity = len(claim.variables)
        step = first_step(claim, Use(*cited(item.evidence["tree"], arity)))
        self.assertTrue(step.closed)
        self.assertFalse(step.dead)
        self.assertEqual(diagnose(step), Diagnostic("closed"))

    def test_use_leaves_the_other_images_of_a_sum(self):
        item, claim = first("B.sum")
        arity = len(claim.variables)
        slot, maps = cited(item.evidence["tree"]["of"][0], arity)
        step = first_step(claim, Use(slot, maps))
        image = compose(LIBRARY.entries[slot].target, list(maps), arity, Budget())
        self.assertEqual(step.rest, add(claim.target, scale(image, Fraction(-1))))
        self.assertFalse(step.closed or step.dead)
        self.assertEqual(diagnose(step), Diagnostic("residual", step.rest))

    def test_a_residual_is_probed_at_the_eight_points_s1_used(self):
        """More or fewer points would change what the S1 records replay to."""
        points = probes(2, 9)
        self.assertEqual(len(set(points)), 9)
        maps = (x(0, 2), x(1, 2))
        image = compose(LIBRARY.entries[MOTZKIN_AFFINE].target, list(maps), 2, Budget())
        for place, dead in ((7, True), (8, False)):
            a, b = points[place]
            only_there = {(2, 0): Fraction(1), (0, 2): Fraction(1), (1, 0): -2 * a, (0, 1): -2 * b,
                          (0, 0): a * a + b * b - Fraction(1, 100)}
            step = first_step(claim_of(add(image, only_there), 2), Use(MOTZKIN_AFFINE, maps))
            with self.subTest(place):
                self.assertEqual(step.dead, dead)

    def test_the_wrong_lemma_leaves_a_dead_residual(self):
        item, claim = first("A.affine", base="motzkin")
        _, maps = cited(item.evidence["tree"], len(claim.variables))
        choilam_affine = 3
        step = first_step(claim, Use(choilam_affine, maps))
        self.assertTrue(step.dead)
        self.assertEqual(diagnose(step).code, "dead")


class UseCancelAction(unittest.TestCase):
    def test_use_cancel_closes_a_projective_image(self):
        item, claim = first("A.proj")
        step = first_step(claim, UseCancel(*cited(item.evidence["tree"]["of"],
                                                  len(claim.variables))))
        self.assertTrue(step.closed)
        self.assertEqual(step.node["rule"], "cancel")

    def test_use_cancel_needs_a_multiplied_lemma_and_a_strict_multiplier(self):
        _, claim = first("A.proj")
        arity = len(claim.variables)
        affine = (x(0, arity), x(1, arity))
        self.assertEqual(first_step(claim, UseCancel(MOTZKIN_AFFINE, affine)),
                         Invalid("not_multiplied"))
        through_origin = (x(0, arity), x(1, arity), {})
        self.assertEqual(first_step(claim, UseCancel(MOTZKIN_MULTIPLIED, through_origin)),
                         Invalid("not_strict"))

    def test_a_kernel_refusal_that_signals_a_bug_is_raised(self):
        item, claim = first("A.proj")
        slot, maps = cited(item.evidence["tree"]["of"], len(claim.variables))
        lemma = LIBRARY.entries[slot]
        broken = list(LIBRARY.entries)
        broken[slot] = replace(lemma, base=scale(lemma.base, Fraction(2)))
        with self.assertRaises(Rejected):
            extend(claim, [], UseCancel(slot, maps), Library(tuple(broken)))

    def test_an_open_step_past_the_kernels_input_limit_is_a_limit(self):
        huge = {(0,): Fraction(10**39)}
        action = UseCancel(MOTZKIN_MULTIPLIED, (huge, {}, {(0,): Fraction(1)}))
        self.assertEqual(first_step(claim_of({(0,): Fraction(2)}, 1), action), Invalid("limit"))


class DivideAction(unittest.TestCase):
    def test_divide_strips_a_unit_factor_and_keeps_the_image(self):
        item, claim = first("B.product")
        arity = len(claim.variables)
        image, factor = item.evidence["tree"]["of"]
        step = first_step(claim, Divide((polynomial(factor["of"][1]["factor"], arity),)))
        self.assertEqual(step.join, "mul")
        self.assertFalse(step.closed or step.dead)
        self.assertTrue(extend(claim, [step], Use(*cited(image, arity)), LIBRARY).closed)

    def test_divide_needs_nonzero_squares_that_divide_the_goal(self):
        _, claim = first("B.product")
        self.assertEqual(first_step(claim, Divide((x(0, len(claim.variables)),))),
                         Invalid("not_divisible"))
        self.assertEqual(first_step(claim, Divide(())), Invalid("no_squares"))
        self.assertEqual(first_step(claim, Divide(({},))), Invalid("no_squares"))


class Unusable(unittest.TestCase):
    def test_actions_that_cannot_apply_are_invalid_not_errors(self):
        _, claim = first("A.affine", vars=3)
        arity = len(claim.variables)
        pair = (x(0, arity), x(1, arity))
        wider = (x(0, arity + 1), x(1, arity + 1))
        for code, action in [("unknown_lemma", Use(99, pair)), ("bad_map", Use(1, pair[:1])),
                             ("bad_map", Use(1, wider)), ("bad_map", Divide(wider))]:
            with self.subTest(code=code, action=action):
                self.assertEqual(first_step(claim, action), Invalid(code))

    def test_an_expansion_past_the_kernel_limits_is_invalid(self):
        dense = {power: Fraction(1) for power in monomials(5, 4)}
        action = Use(ROBINSON_MULTIPLIED, (dense, dense, dense))
        self.assertEqual(first_step(claim_of({(0,) * 5: Fraction(1)}, 5), action),
                         Invalid("limit"))

    def test_a_closed_goal_takes_no_actions(self):
        item, claim = first("A.affine")
        use = Use(*cited(item.evidence["tree"], len(claim.variables)))
        with self.assertRaises(ValueError):
            extend(claim, [first_step(claim, use)], use, LIBRARY)


class Paths(unittest.TestCase):
    def test_a_replayed_path_assembles_into_a_proof_the_kernel_proves(self):
        item, claim = first("B.product")
        arity = len(claim.variables)
        image, factor = item.evidence["tree"]["of"]
        actions = [Divide((polynomial(factor["of"][1]["factor"], arity),)),
                   Use(*cited(image, arity))]
        steps = replay(claim, actions, LIBRARY)
        result = check_request({"version": VERSION, "problem": item.problem,
                                "evidence": evidence(steps, LIBRARY)})
        self.assertEqual(result["verdict"], "PROVED")
        with self.assertRaises(ValueError):
            evidence(steps[:1], LIBRARY)

    def test_replay_stops_at_the_first_invalid_or_dead_outcome(self):
        _, claim = first("B.product")
        outcomes = replay(claim, [Divide(()), Divide(({},))], LIBRARY)
        self.assertEqual(outcomes, [Invalid("no_squares")])

    def test_a_probe_value_past_the_arithmetic_limit_leaves_the_path_open(self):
        factor = 1 + 2**254
        divide = Divide(({(0,): Fraction(2**127)},))
        close = Use(MOTZKIN_MULTIPLIED, ({}, {}, {(8,): Fraction(1, factor)}))
        outcomes = replay(claim_of({(64,): Fraction(1)}, 1), [divide] * 8 + [close], LIBRARY)
        self.assertEqual([diagnose(o).code for o in outcomes], ["residual"] * 8 + ["closed"])

    def test_a_path_closes_only_within_the_kernels_whole_proof_limits(self):
        one = Use(MOTZKIN_AFFINE, ({}, {}))
        for length, last in ((33, "closed"), (34, "limit")):
            with self.subTest(length=length):
                claim = claim_of({(0, 0): Fraction(length)}, 2)
                outcomes = replay(claim, [one] * length, LIBRARY)
                self.assertEqual(len(outcomes), length)
                self.assertEqual(diagnose(outcomes[-1]).code, last)
