"""Policy-only rollouts: what a search spends, where it stops and what the kernel proves of it."""

import itertools
import unittest
from fractions import Fraction
from functools import cache

from ananta.domains import sos
from ananta.domains.algebra import problem
from ananta.rls import VERSION, check_request
from ananta.rls.statement import statement
from ananta.sleb.actions import Diagnostic, Use, evidence
from ananta.sleb.imitation import path
from ananta.sleb.library import standard
from ananta.sleb.rollout import Attempt, solve
from ananta.sleb.tokens import ACTION_ROOM, CONTEXT, encode_action, encode_poly, encode_state

LIBRARY = standard()
MOTZKIN_AFFINE = 1
X = ("x0", "x1")
ONE = ["use", "L1", "0", ",", "0", "[END]"]


@cache
def items(family):
    return sos.generate(seed=0, per_family=8, families=[family])


def spelled(item):
    """An item's claim and its certificate's actions as tokens."""
    claim = statement(item.problem)
    arity = len(claim.variables)
    actions = path(item.evidence["tree"], arity, LIBRARY)
    return claim, [encode_action(action, arity) for action in actions]


def claim_of(poly):
    return statement(problem(list(X), poly))


def constant(value):
    """The claim that `value` is nonnegative, over x0 and x1. Motzkin's affine lemma is 1 at
    (a, 0), so ONE and each of `ones` take 1 from it and leave the rest open."""
    return claim_of({(0, 0): Fraction(value)})


def ones():
    for value in itertools.count(1):
        yield encode_action(Use(MOTZKIN_AFFINE, ({(0, 0): Fraction(value)}, {})), 2)


def deads():
    """Distinct actions that each leave the claim `constant(1)` negative everywhere: the lemma
    is (a^2 - 1)^2 at (a, 1)."""
    for value in itertools.count(2):
        yield encode_action(Use(MOTZKIN_AFFINE, ({(0, 0): Fraction(value)},
                                                 {(0, 0): Fraction(1)})), 2)


def garbage():
    for value in itertools.count():
        yield [*str(value), "[END]"]


def other_lemma(sample):
    """The same maps into the other training form's affine lemma."""
    return [{"L1": "L3", "L3": "L1"}.get(token, token) for token in sample]


def claim_of_length(length):
    """A claim over x0 and x1, positive everywhere, whose first state takes `length` tokens."""
    room = length - len(encode_state(LIBRARY, {}, 2)) + 1
    goal = {(0, 0): Fraction(3)}
    while len(encode_poly(goal, X)) < room - 60:
        goal[(2 * (len(goal) % 6), 2 * (len(goal) // 6))] = Fraction(3 * 10**40)
    while len(encode_poly(goal, X)) < room:
        goal[(0, 0)] = 10 * goal[(0, 0)] + 3
    return claim_of(goal)


def verdict(record, attempt):
    """The kernel's own verdict on the proof an attempt's path assembles into."""
    request = {"version": VERSION, "problem": record,
               "evidence": evidence(list(attempt.steps), LIBRARY)}
    return check_request(request)["verdict"]


class Script:
    """A proposer that deals scripted samples in turn, over and over, and keeps each request.

    `later` plays at the states after the claim's own; without it one script plays everywhere.
    """

    def __init__(self, first, later=None):
        self.first = itertools.cycle(first)
        self.later = self.first if later is None else itertools.cycle(later)
        self.asked = []
        self.dealt = []

    def __call__(self, state, count):
        if len(self.dealt) > 1000:
            raise AssertionError("the search drew far more samples than any cap in these tests")
        self.asked.append((state, count))
        deck = self.first if state[-2] == "none" else self.later
        batch = [next(deck) for _ in range(count)]
        self.dealt += batch
        return batch

    @property
    def counts(self):
        return [count for _, count in self.asked]


class Solving(unittest.TestCase):
    def test_the_certificates_action_solves_an_affine_item_in_one_check(self):
        item = items("A.affine")[0]
        claim, (certificate,) = spelled(item)
        for budget in (1, 64):
            with self.subTest(budget=budget):
                attempt = solve(Script([certificate]), claim, LIBRARY, budget)
                self.assertTrue(attempt.solved)
                self.assertEqual(attempt, Attempt(attempt.steps, 1, budget,
                                                  budget * len(certificate), {"closed": 1}))
                self.assertEqual(len(attempt.steps), 1)
                self.assertEqual(verdict(item.problem, attempt), "PROVED")

    def test_a_two_step_item_solves_through_its_residual_which_the_next_state_shows(self):
        item = items("B.product")[0]
        claim, (divide, use) = spelled(item)
        script = Script([divide], later=[use])
        attempt = solve(script, claim, LIBRARY, 64)
        self.assertEqual((attempt.checks, attempt.samples, attempt.codes),
                         (2, 72, {"residual": 1, "closed": 1}))
        self.assertEqual(len(attempt.steps), 2)
        self.assertEqual(verdict(item.problem, attempt), "PROVED")
        arity, rest = len(claim.variables), attempt.steps[0].rest
        self.assertEqual([state for state, _ in script.asked],
                         [encode_state(LIBRARY, claim.target, arity),
                          encode_state(LIBRARY, rest, arity, Diagnostic("residual", rest))])

    def test_the_same_tokens_at_a_later_state_are_judged_there(self):
        attempt = solve(Script([ONE]), constant(2), LIBRARY, 4)
        self.assertEqual((attempt.checks, attempt.codes), (2, {"residual": 1, "closed": 1}))
        self.assertEqual(len(attempt.steps), 2)
        self.assertEqual(verdict(constant(2).record(), attempt), "PROVED")

    def test_a_repeated_first_step_goes_on_from_the_state_it_reached(self):
        claim, (divide, use) = spelled(items("B.product")[0])
        script = Script([divide], later=[other_lemma(use), use])
        attempt = solve(script, claim, LIBRARY, 8)
        self.assertTrue(attempt.solved)
        self.assertEqual((attempt.checks, attempt.codes),
                         (3, {"residual": 1, "dead": 1, "closed": 1}))
        self.assertEqual(script.counts, [8, 7])


class Spending(unittest.TestCase):
    def test_a_repeat_costs_no_check(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        wrong = other_lemma(certificate)
        attempt = solve(Script([wrong, wrong, wrong, certificate]), claim, LIBRARY, 4)
        self.assertTrue(attempt.solved)
        self.assertEqual((attempt.checks, attempt.samples, attempt.codes),
                         (2, 4, {"dead": 1, "closed": 1}))

    def test_garbage_spends_the_budget_as_syntax(self):
        claim, _ = spelled(items("A.affine")[0])
        attempt = solve(Script(garbage()), claim, LIBRARY, 16)
        self.assertEqual(attempt, Attempt((), 16, 16, 38, {"syntax": 16}))
        self.assertFalse(attempt.solved)

    def test_distinct_wrong_actions_spend_the_budget_and_no_more(self):
        for budget in (1, 4, 16, 64):
            with self.subTest(budget=budget):
                attempt = solve(Script(deads()), constant(1), LIBRARY, budget)
                self.assertEqual((attempt.steps, attempt.checks, attempt.samples, attempt.codes),
                                 ((), budget, budget, {"dead": budget}))

    def test_every_sample_returned_is_counted_with_its_tokens_used_or_not(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        script = Script([["[END]"], certificate, ["1"] * ACTION_ROOM])
        attempt = solve(script, claim, LIBRARY, 64)
        self.assertEqual((attempt.checks, attempt.codes), (2, {"syntax": 1, "closed": 1}))
        self.assertEqual((attempt.samples, attempt.tokens),
                         (64, 22 + 21 * len(certificate) + 21 * ACTION_ROOM))

    def test_the_claim_is_asked_for_up_to_64_samples_and_a_later_state_for_up_to_8(self):
        for budget, counts in ((1, [1]), (4, [4, 3, 2, 1]), (16, [16] + [8] * 6),
                               (64, [64] + [8] * 24), (100, [64] + [8] * 42)):
            with self.subTest(budget=budget):
                script = Script(ones())
                attempt = solve(script, constant(1000), LIBRARY, budget)
                self.assertEqual(script.counts, counts)
                self.assertEqual(attempt.samples, sum(counts))
                self.assertEqual(attempt.codes, {"residual": attempt.checks})


class Stopping(unittest.TestCase):
    def test_endless_repeats_end_at_the_sample_cap_with_one_check(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        for budget, counts in ((4, [4, 3, 3, 3, 3]), (64, [64, 63, 63, 63, 63])):
            with self.subTest(budget=budget):
                script = Script([other_lemma(certificate)])
                attempt = solve(script, claim, LIBRARY, budget)
                self.assertEqual((attempt.steps, attempt.checks, attempt.codes),
                                 ((), 1, {"dead": 1}))
                self.assertEqual(script.counts, counts)
                self.assertEqual(attempt.samples, sum(counts))

    def test_at_the_sample_cap_the_sample_just_taken_is_judged_and_the_queue_is_left(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        wrong = other_lemma(certificate)
        taken = solve(Script([*[wrong] * 13, certificate, wrong, wrong]), claim, LIBRARY, 4)
        self.assertEqual((taken.solved, taken.checks, taken.samples), (True, 2, 16))
        queued = solve(Script([*[wrong] * 14, certificate, certificate]), claim, LIBRARY, 4)
        self.assertEqual((queued.solved, queued.checks, queued.samples), (False, 1, 16))

    def test_a_dead_residual_ends_its_rollout(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        script = Script([other_lemma(certificate), certificate])
        attempt = solve(script, claim, LIBRARY, 2)
        self.assertTrue(attempt.solved)
        self.assertEqual(attempt.codes, {"dead": 1, "closed": 1})
        self.assertEqual(script.counts, [2])

    def test_a_rollout_stops_after_four_steps(self):
        four = solve(Script([ONE]), constant(4), LIBRARY, 8)
        self.assertEqual((len(four.steps), four.checks, four.codes),
                         (4, 4, {"residual": 3, "closed": 1}))
        five = solve(Script([ONE]), constant(5), LIBRARY, 8)
        self.assertEqual((five.steps, five.checks, five.codes), ((), 4, {"residual": 4}))


class Overflowing(unittest.TestCase):
    def test_a_claim_too_long_for_the_context_is_counted_and_costs_nothing(self):
        script = Script([ONE])
        attempt = solve(script, claim_of_length(CONTEXT - ACTION_ROOM + 1), LIBRARY, 4)
        self.assertEqual(attempt, Attempt((), 0, 0, 0, {"overflow": 1}))
        self.assertEqual(script.asked, [])

    def test_a_later_state_with_no_room_ends_its_rollout_and_is_counted_once(self):
        claim = claim_of_length(CONTEXT - ACTION_ROOM)
        script = Script([ONE])
        attempt = solve(script, claim, LIBRARY, 4)
        self.assertEqual(attempt, Attempt((), 1, 16, 16 * len(ONE),
                                          {"residual": 1, "overflow": 1}))
        self.assertEqual([state for state, _ in script.asked],
                         [encode_state(LIBRARY, claim.target, 2)] * 5)


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.claim, (cls.certificate,) = spelled(items("A.affine")[0])

    def test_a_batch_of_another_size_than_asked_is_refused(self):
        for size in (0, 3, 5):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "asked for 4"):
                solve(lambda state, count, size=size: [self.certificate] * size,
                      self.claim, LIBRARY, 4)

    def test_a_sample_that_is_not_a_whole_sample_is_refused(self):
        whole = ["use", "L1", "1", "[END]"]
        for name, sample in (("empty", []), ("no end", whole[:-1]), ("past its end", [*whole, "1"]),
                             ("two ends", [*whole, "[END]"]),
                             ("past the room", ["1"] * (ACTION_ROOM + 1)),
                             ("ends past the room", [*["1"] * ACTION_ROOM, "[END]"]),
                             ("outside the vocabulary", ["use", "L1", "x8", "[END]"]),
                             ("token ids", list(range(ACTION_ROOM)))):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "vocabulary tokens"):
                solve(lambda state, count, sample=sample: [sample] * count,
                      self.claim, LIBRARY, 4)

    def test_a_sample_that_fills_the_room_is_judged(self):
        cut = ["1"] * ACTION_ROOM
        ended = [*["1"] * (ACTION_ROOM - 1), "[END]"]
        attempt = solve(Script([cut, ended]), self.claim, LIBRARY, 2)
        self.assertEqual((attempt.checks, attempt.codes), (2, {"syntax": 2}))

    def test_a_negative_budget_is_refused_and_a_budget_of_zero_asks_nothing(self):
        with self.assertRaises(ValueError):
            solve(Script([self.certificate]), self.claim, LIBRARY, -1)
        script = Script([self.certificate])
        self.assertEqual(solve(script, self.claim, LIBRARY, 0), Attempt((), 0, 0, 0, {}))
        self.assertEqual(script.asked, [])
