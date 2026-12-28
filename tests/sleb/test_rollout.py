"""Policy-only rollouts: what a search spends, where it stops and what the kernel proves of it."""

import itertools
import random
import re
import unittest
from fractions import Fraction
from functools import cache, reduce

from ananta.domains import sos
from ananta.domains.algebra import problem
from ananta.rls import VERSION, check_request
from ananta.rls.polynomial import Budget, add, compose, evaluate
from ananta.rls.statement import Statement, statement
from ananta.sleb import imitation, transcript
from ananta.sleb.actions import Diagnostic, Use, diagnose, evidence, replay
from ananta.sleb.imitation import path
from ananta.sleb.library import standard
from ananta.sleb.rollout import Attempt, solve, solve_in_steps, within
from ananta.sleb.steps import Walk
from ananta.sleb.tokens import (
    ACTION_ROOM,
    CONTEXT,
    VOCAB,
    decode_action,
    decode_poly,
    decode_step,
    encode_action,
    encode_poly,
    encode_state,
)

LIBRARY = standard()
MOTZKIN_AFFINE = 1
X = ("x0", "x1")
ONE = ["use", "L1", "0", ",", "0", "[END]"]
NO_STEP = {"unknown_lemma": ["use", "L9", "0", "[END]"],
           "bad_map": ["use", "L1", "0", "[END]"],
           "not_multiplied": ["use_cancel", "L1", "0", ",", "0", "[END]"],
           "not_strict": ["use_cancel", "L0", "0", ",", "0", ",", "0", "[END]"],
           "not_divisible": ["divide", "1", "x0", "[END]"],
           "no_squares": ["divide", "0", "[END]"]}

# Small steps for the redesign's worked example, `worked`, each under the code it earns: OPENS at
# the claim, and FILLS after the first step that is met.
OPENS = {code: text.split() for code, text in {
    "met": "open use L1 1 x0 + 1 , 2 x0 [END]", "open": "open use L1 1 , 1 [END]",
    "dead": "open use L1 1 x0 + 2 , 2 x0 [END]", "unknown_lemma": "open use L9 1 , 1 [END]",
    "bad_map": "open use L1 1 [END]", "not_multiplied": "open use_cancel L1 1 , 1 [END]",
    "syntax": "fill 0 , 0 [END]"}.items()}
FILLS = {code: text.split() for code, text in {
    "closed": "fill 0 , - 1 x1 [END]", "dead": "fill 0 , 1 x1 [END]",
    "bad_map": "fill 0 [END]", "syntax": "open use L1 1 , 1 [END]"}.items()}
NOTHING = ["fill", "0", ",", "0", "[END]"]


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


def babble(rng):
    """Samples of random vocabulary tokens, each through its first [END] or to the room's end."""
    while True:
        sample = []
        while len(sample) < ACTION_ROOM and sample[-1:] != ["[END]"]:
            sample.append(rng.choice(VOCAB))
        yield sample


def picks(deck, rng):
    """Samples picked from the deck at random, without end."""
    while True:
        yield rng.choice(deck)


def other_lemma(sample):
    """The same maps into the other training form's lemma of the same kind."""
    other = {"L0": "L2", "L1": "L3", "L2": "L0", "L3": "L1"}
    return [other.get(token, token) for token in sample]


@cache
def decks():
    """Claims, each with samples to deal at it: some close it within four steps, and the rest
    leave a residual, end a rollout or spell nothing."""
    noise = [*NO_STEP.values(), *itertools.islice(garbage(), 2)]
    found = [(constant(value), [ONE, *itertools.islice(ones(), 2), *itertools.islice(deads(), 2),
                                *noise]) for value in range(1, 6)]
    for family, index in (("A.affine", 2), ("B.product", 0), ("B.sum", 4), ("B.sum", 6)):
        claim, actions = spelled(items(family)[index])
        found.append((claim, [*actions, *map(other_lemma, actions), *noise]))
    return found


@cache
def routes():
    """Claims, each with a route through it: the state before each step, and the action taken
    there, as tokens. Each route closes its claim, but for constant(5), which no four steps
    close."""
    found = []
    for claim, actions in (*((constant(value), [ONE] * min(value, 4)) for value in range(1, 6)),
                           *(spelled(items(family)[index]) for family, index in
                             (("A.affine", 2), ("B.product", 0), ("B.sum", 4), ("B.sum", 6)))):
        arity = len(claim.variables)
        steps = replay(claim, [decode_action(action, arity) for action in actions], LIBRARY)
        states = [encode_state(LIBRARY, claim.target, arity),
                  *(encode_state(LIBRARY, step.rest, arity, diagnose(step)) for step in steps[:-1])]
        found.append((claim, list(zip(map(tuple, states), actions, strict=True))))
    return found


@cache
def worked():
    """The redesign's example as a walk: Motzkin's form at a = x0 + 1 and b = 2 x0 - x1."""
    maps = [decode_poly(text.split(), X) for text in ("1 x0 + 1", "2 x0 - 1 x1")]
    form = LIBRARY.entries[MOTZKIN_AFFINE].target
    return Walk(claim_of(compose(form, maps, 2, Budget())), LIBRARY)


@cache
def certificates():
    """The A.affine and A.proj items of seeds 0 to 2, each a walk with its certificate's small
    steps as tokens."""
    found = []
    for seed in (0, 1, 2):
        for item in sos.generate(seed, 8, ["A.affine", "A.proj"]):
            walk = Walk(statement(item.problem), LIBRARY)
            arity = len(walk.order)
            steps = imitation.steps(item.evidence["tree"], arity, LIBRARY, walk.order)
            found.append((walk, [encode_action(step, arity) for step in steps]))
    return found


@cache
def step_decks():
    """Walks over two and three variables, each with small steps to deal at any of its states:
    its certificate's, the same gone wrong, and samples that are none."""
    noise = [NOTHING, *OPENS.values(), *NO_STEP.values(), *itertools.islice(garbage(), 2)]
    return [(walk, [*steps, other_lemma(steps[0]), *noise])
            for walk, steps in certificates()[::5] if len(steps) < 4]


def falsified(claim):
    """A claim that fails at (1, ..., 1) and is `claim` wherever a variable is zero, so that small
    steps can tell the two apart only where every variable is live."""
    arity = len(claim.variables)
    excess = -1 - evaluate(claim.target, (Fraction(1),) * arity)
    return Statement(claim.variables, add(claim.target, {(2,) * arity: excess}))


def accepted(state):
    """The steps that a small-step state shows as accepted, each as one text."""
    _, *turns = " ".join(state).split(" [OBL] ")
    return tuple(turn.split(" [ACT] ")[1] for turn in turns[:-1])


def after(*steps):
    """What `accepted` reads off the state after `steps`, which are given as tokens."""
    return tuple(map(" ".join, steps))


def along(steps):
    """The scripts of a Tree that deals each of `steps` after the ones before it."""
    return {after(*steps[:count]): [step] for count, step in enumerate(steps)}


def hidden(state):
    """A small-step state without its obligations' polynomials."""
    return re.sub(r"(\[OBL\] x\d) : [^\[]+", r"\1 ", " ".join(state)).split()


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


def guard(dealt):
    if dealt > 4000:
        raise AssertionError("the search drew far more samples than any in these tests may")


class Script:
    """A proposer that deals scripted samples in turn, over and over, and keeps each request.

    `later` plays at the states after the claim's own; without it one script plays everywhere.
    It deals to a search in small steps as well.
    """

    def __init__(self, first, later=None):
        self.first = itertools.cycle(first)
        self.later = self.first if later is None else itertools.cycle(later)
        self.asked = []
        self.dealt = []

    def __call__(self, state, count):
        guard(len(self.dealt))
        self.asked.append((state, count))
        deck = self.deck(state)
        batch = [next(deck) for _ in range(count)]
        self.dealt += batch
        return batch

    def deck(self, state):
        return self.first if state[-2] == "none" or state.count("[OBL]") == 1 else self.later

    @property
    def counts(self):
        return [count for _, count in self.asked]


class Tree(Script):
    """A Script for small steps, with samples of its own `after` each run of accepted steps."""

    def __init__(self, scripts):
        super().__init__([])
        self.scripts = {steps: itertools.cycle(deck) for steps, deck in scripts.items()}

    def deck(self, state):
        return self.scripts[accepted(state)]


def shuffled(deck, seed):
    """A Script that picks from the deck at random, whatever the state."""
    return Script(picks(deck, random.Random(seed)))


class Streams(Script):
    """`Policy` for small steps: after each run of accepted steps, right or wrong, a stream of its
    own deals the certificate's step for the variable to fill, with probability `right`, and
    otherwise one of `kinds` samples. The first of those is a step that goes on and is wrong."""

    def __init__(self, steps, seed, right, kinds):
        super().__init__([])
        others = [OPENS["open"], NOTHING, *itertools.islice(garbage(), kinds)][:kinds]
        self.stream = cache(lambda accepted: self.draws(
            steps[len(accepted)], others, right, random.Random(f"{seed} after {accepted}")))

    @staticmethod
    def draws(step, others, right, rng):
        while True:
            yield step if rng.random() < right else rng.choice(others)

    def deck(self, state):
        return self.stream(accepted(state))


class Policy:
    """A proposer whose samples at a state do not depend on the sizes of its batches.

    Each state of the route has a stream of its own. A sample from it is the action the route
    takes there, with probability `right`, and otherwise one of `kinds` samples of garbage.
    Garbage ends a rollout, so a search meets the route's states and no other, each after one
    run of steps.
    """

    def __init__(self, route, seed, right, kinds):
        self.streams = {state: (action, random.Random(f"{seed} at step {depth}"))
                        for depth, (state, action) in enumerate(route)}
        self.right, self.kinds, self.dealt = right, kinds, 0

    def __call__(self, state, count):
        guard(self.dealt)
        self.dealt += count
        action, rng = self.streams[tuple(state)]
        return [action if rng.random() < self.right else [*str(rng.randrange(self.kinds)), "[END]"]
                for _ in range(count)]


class Solving(unittest.TestCase):
    def test_the_certificates_action_solves_an_affine_item_in_one_check(self):
        item = items("A.affine")[0]
        claim, (certificate,) = spelled(item)
        for budget in (1, 64):
            with self.subTest(budget=budget):
                attempt = solve(Script([certificate]), claim, LIBRARY, budget)
                self.assertTrue(attempt.solved)
                self.assertEqual(attempt, Attempt(attempt.steps, 1, 1, budget,
                                                  budget * len(certificate), {"closed": 1}))
                self.assertEqual(len(attempt.steps), 1)
                self.assertEqual(verdict(item.problem, attempt), "PROVED")

    def test_a_two_step_item_solves_through_its_residual_which_the_next_state_shows(self):
        item = items("B.product")[0]
        claim, (divide, use) = spelled(item)
        script = Script([divide], later=[use])
        attempt = solve(script, claim, LIBRARY, 64)
        self.assertEqual((attempt.checks, attempt.taken, attempt.samples, attempt.codes),
                         (2, 2, 72, {"residual": 1, "closed": 1}))
        self.assertEqual(attempt.tokens, 64 * len(divide) + 8 * len(use))
        self.assertEqual(len(attempt.steps), 2)
        self.assertEqual(verdict(item.problem, attempt), "PROVED")
        arity, rest = len(claim.variables), attempt.steps[0].rest
        self.assertEqual([state for state, _ in script.asked],
                         [encode_state(LIBRARY, claim.target, arity),
                          encode_state(LIBRARY, rest, arity, Diagnostic("residual", rest))])

    def test_each_state_of_a_longer_path_shows_what_its_own_last_step_left(self):
        script = Script([ONE])
        attempt = solve(script, constant(3), LIBRARY, 8)
        self.assertEqual(len(attempt.steps), 3)
        self.assertEqual([state for state, _ in script.asked],
                         [encode_state(LIBRARY, constant(3).target, 2),
                          *(encode_state(LIBRARY, rest, 2, Diagnostic("residual", rest))
                            for rest in (constant(2).target, constant(1).target))])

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
        self.assertEqual((attempt.checks, attempt.taken, attempt.codes),
                         (3, 4, {"residual": 1, "dead": 1, "closed": 1}))
        self.assertEqual(script.counts, [8, 7])


class Spending(unittest.TestCase):
    def test_a_repeat_costs_no_check(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        wrong = other_lemma(certificate)
        attempt = solve(Script([wrong, wrong, wrong, certificate]), claim, LIBRARY, 4)
        self.assertTrue(attempt.solved)
        self.assertEqual((attempt.checks, attempt.taken, attempt.samples, attempt.codes),
                         (2, 4, 4, {"dead": 1, "closed": 1}))

    def test_a_repeat_of_garbage_costs_no_check(self):
        attempt = solve(Script([["[END]"]]), constant(1), LIBRARY, 4)
        self.assertEqual(attempt, Attempt((), 1, 16, 16, 16, {"syntax": 1}))

    def test_the_same_tokens_at_one_state_reached_by_other_steps_are_judged_again(self):
        script = Script(itertools.islice(ones(), 2), later=[next(deads())])
        attempt = solve(script, constant(3), LIBRARY, 4)
        self.assertEqual((attempt.checks, attempt.codes), (4, {"residual": 2, "dead": 2}))
        (_, _), (after_one, _), (after_other, _) = script.asked
        self.assertEqual(after_one, after_other)

    def test_an_action_in_another_spelling_is_garbage(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        respelled = [*certificate[:2], "+", *certificate[2:]]
        attempt = solve(Script([respelled, certificate]), claim, LIBRARY, 2)
        self.assertEqual((attempt.checks, attempt.codes), (2, {"syntax": 1, "closed": 1}))

    def test_garbage_spends_the_budget_as_syntax(self):
        claim, _ = spelled(items("A.affine")[0])
        attempt = solve(Script(garbage()), claim, LIBRARY, 16)
        self.assertEqual(attempt, Attempt((), 16, 16, 16, 38, {"syntax": 16}))
        self.assertFalse(attempt.solved)

    def test_distinct_wrong_actions_spend_the_budget_and_no_more(self):
        for budget in (1, 4, 16, 64):
            with self.subTest(budget=budget):
                attempt = solve(Script(deads()), constant(1), LIBRARY, budget)
                self.assertEqual(attempt, Attempt((), budget, budget, budget, attempt.tokens,
                                                  {"dead": budget}))

    def test_a_proposer_that_never_repeats_spends_its_whole_budget(self):
        for budget in (16, 64, 256):
            with self.subTest(budget=budget):
                attempt = solve(Script(ones()), constant(1000), LIBRARY, budget)
                self.assertEqual((attempt.steps, attempt.checks, attempt.taken, attempt.codes),
                                 ((), budget, budget, {"residual": budget}))

    def test_every_sample_returned_is_counted_with_its_tokens_used_or_not(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        script = Script([["[END]"], certificate, ["1"] * ACTION_ROOM])
        attempt = solve(script, claim, LIBRARY, 64)
        self.assertEqual((attempt.checks, attempt.taken, attempt.codes),
                         (2, 2, {"syntax": 1, "closed": 1}))
        self.assertEqual((attempt.samples, attempt.tokens),
                         (64, 22 + 21 * len(certificate) + 21 * ACTION_ROOM))

    def test_the_claim_is_asked_for_up_to_64_samples_and_a_later_state_for_up_to_8(self):
        tail = [7, 6, 5, 3, 2, 1]
        for budget, counts in ((1, [1]), (4, [4, 3, 2, 1]), (16, [16] + [8] * 6 + tail),
                               (64, [64] + [8] * 42 + tail), (100, [64] + [8] * 69 + tail)):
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
                self.assertEqual((attempt.steps, attempt.checks, attempt.taken, attempt.codes),
                                 ((), 1, 4 * budget, {"dead": 1}))
                self.assertEqual(script.counts, counts)
                self.assertEqual(attempt.samples, sum(counts))

    def test_the_last_sample_the_cap_allows_is_judged_and_none_is_drawn_after_it(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        wrong = other_lemma(certificate)
        last = solve(Script([*[wrong] * 15, certificate]), claim, LIBRARY, 4)
        self.assertEqual((last.solved, last.checks, last.taken, last.samples), (True, 2, 16, 16))
        late = solve(Script([*[wrong] * 16, certificate]), claim, LIBRARY, 4)
        self.assertEqual((late.solved, late.checks, late.taken, late.samples), (False, 1, 16, 16))

    def test_at_the_sample_cap_a_rollout_stops_between_its_steps(self):
        """The first of `deads` takes 9: it leaves 20 at 11, then at 2, then dead, so a rollout
        is three samples and the sixteenth is taken at the claim."""
        script = Script([next(deads())])
        attempt = solve(script, constant(20), LIBRARY, 4)
        self.assertEqual((attempt.checks, attempt.taken, attempt.codes),
                         (3, 16, {"residual": 2, "dead": 1}))
        self.assertEqual(script.counts, [4, 3, 2, 1, 1, 1, 1, 1, 1, 1])

    def test_a_dead_residual_ends_its_rollout(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        script = Script([other_lemma(certificate), certificate])
        attempt = solve(script, claim, LIBRARY, 2)
        self.assertTrue(attempt.solved)
        self.assertEqual(attempt.codes, {"dead": 1, "closed": 1})
        self.assertEqual(script.counts, [2])

    def test_an_action_that_yields_no_step_ends_its_rollout_under_its_own_code(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        script = Script([*NO_STEP.values(), certificate])
        attempt = solve(script, claim, LIBRARY, 8)
        self.assertTrue(attempt.solved)
        self.assertEqual(attempt.codes, {**dict.fromkeys(NO_STEP, 1), "closed": 1})
        self.assertEqual(script.counts, [8])

    def test_a_rollout_stops_after_four_steps(self):
        four = solve(Script([ONE]), constant(4), LIBRARY, 8)
        self.assertEqual((len(four.steps), four.checks, four.codes),
                         (4, 4, {"residual": 3, "closed": 1}))
        five = solve(Script([ONE]), constant(5), LIBRARY, 8)
        self.assertEqual((five.steps, five.checks, five.taken, five.codes),
                         ((), 4, 32, {"residual": 4}))


class Overflowing(unittest.TestCase):
    def test_a_claim_too_long_for_the_context_is_counted_and_costs_nothing(self):
        script = Script([ONE])
        attempt = solve(script, claim_of_length(CONTEXT - ACTION_ROOM + 1), LIBRARY, 4)
        self.assertEqual(attempt, Attempt((), 0, 0, 0, 0, {"overflow": 1}))
        self.assertEqual(script.asked, [])

    def test_a_claim_over_more_variables_than_have_names_is_counted_and_costs_nothing(self):
        """The kernel reads sixteen variables, and the vocabulary names eight."""
        names, script = [f"x{i}" for i in range(9)], Script([ONE])
        claim = statement(problem(names, {(2,) + (0,) * 8: Fraction(1)}))
        nothing = Attempt((), 0, 0, 0, 0, {"overflow": 1})
        self.assertEqual(solve(script, claim, LIBRARY, 4), nothing)
        for visible in (True, False):
            self.assertEqual(solve_in_steps(script, Walk(claim, LIBRARY), 4, visible), nothing)
        self.assertEqual(script.asked, [])

    def test_a_later_state_with_no_room_ends_its_rollout_and_is_counted_once(self):
        claim = claim_of_length(CONTEXT - ACTION_ROOM)
        script = Script([ONE])
        attempt = solve(script, claim, LIBRARY, 4)
        self.assertEqual(attempt, Attempt((), 1, 16, 16, 16 * len(ONE),
                                          {"residual": 1, "overflow": 1}))
        self.assertEqual([state for state, _ in script.asked],
                         [encode_state(LIBRARY, claim.target, 2)] * 5)

    def test_each_later_state_with_no_room_is_counted(self):
        attempt = solve(Script(ones()), claim_of_length(CONTEXT - ACTION_ROOM), LIBRARY, 4)
        self.assertEqual(attempt, Attempt((), 4, 4, 4, 4 * len(ONE),
                                          {"residual": 4, "overflow": 4}))


class Audited(unittest.TestCase):
    def audit(self, attempt, script, claim, budget, first):
        """Fail unless the attempt, and the requests the script kept, hold to the contract of a
        search whose first state is `first`."""
        self.assertLessEqual(attempt.checks, budget, "the budget is exceeded")
        self.assertLessEqual(attempt.taken, 4 * budget, "the sample cap is exceeded")
        self.assertTrue(attempt.checks <= attempt.taken <= attempt.samples,
                        "a check is not a sample taken, or a sample taken was not drawn")
        self.assertEqual(sum(attempt.codes.values()) - attempt.codes.get("overflow", 0),
                         attempt.checks, "the codes do not count the checks")
        self.assertEqual((attempt.samples, attempt.tokens),
                         (sum(script.counts), sum(map(len, script.dealt))),
                         "the samples or the tokens returned are miscounted")
        for state, count in script.asked:
            self.assertIn(count, range(1, min(budget, 64 if state == first else 8) + 1),
                          "a state asked for nothing, or for more than it may")
        if attempt.solved:
            self.assertEqual(attempt.codes["closed"], 1)
            self.assertLessEqual(len(attempt.steps), 4, "a path is longer than a rollout")
            self.assertEqual(verdict(claim.record(), attempt), "PROVED")
        else:
            self.assertNotIn("closed", attempt.codes)
            self.assertTrue(attempt.checks == budget or attempt.taken == 4 * budget,
                            "the search stopped with checks and samples to spare")


class Dealing(Audited):
    """What holds of a search whatever it is dealt, over seeded random proposers."""

    def test_the_budget_holds_the_counts_add_up_and_the_kernel_proves_every_solve(self):
        ends = set()
        for seed in range(300):
            rng = random.Random(seed)
            claim, deck = rng.choice(decks())
            script = Script(picks(rng.sample(deck, rng.randint(1, len(deck))), rng))
            budget = rng.choice((1, 2, 3, 5, 8, 16, 64))
            with self.subTest(seed=seed):
                attempt = solve(script, claim, LIBRARY, budget)
                self.audit(attempt, script, claim, budget,
                           encode_state(LIBRARY, claim.target, len(claim.variables)))
                ends.add("solved" if attempt.solved else
                         "budget" if attempt.checks == budget else "sample cap")
        self.assertEqual(ends, {"solved", "budget", "sample cap"})

    def test_samples_of_random_vocabulary_tokens_are_judged_and_spend_the_budget(self):
        for seed in range(20):
            rng = random.Random(seed)
            script = Script(babble(rng))
            budget = rng.choice((1, 4, 16, 64))
            with self.subTest(seed=seed):
                attempt = solve(script, constant(1), LIBRARY, budget)
                self.audit(attempt, script, constant(1), budget,
                           encode_state(LIBRARY, constant(1).target, 2))
                self.assertEqual(attempt.checks, budget)


class Cutting(unittest.TestCase):
    """What a search at a smaller budget would have done, read off one at a larger budget."""

    def test_within_is_the_budget_in_checks_and_four_times_it_in_samples_taken(self):
        for budget, checks, taken in ((1, 1, 1), (2, 2, 8), (64, 1, 256)):
            self.assertTrue(within(budget, checks, taken), (budget, checks, taken))
        for budget, checks, taken in ((1, 2, 2), (2, 3, 8), (2, 2, 9), (64, 65, 65)):
            self.assertFalse(within(budget, checks, taken), (budget, checks, taken))

    def test_a_search_at_a_smaller_budget_solves_just_when_a_larger_one_solved_within_it(self):
        seen = set()
        for seed in range(250):
            rng = random.Random(seed)
            claim, route = rng.choice(routes())
            dealing = (route, seed, rng.choice((0.1, 0.3, 0.6)), rng.choice((1, 2, 8, 64)))
            full = solve(Policy(*dealing), claim, LIBRARY, 64)
            for budget in (1, 2, 4, 16):
                cut = full.solved and within(budget, full.checks, full.taken)
                with self.subTest(seed=seed, budget=budget):
                    run = solve(Policy(*dealing), claim, LIBRARY, budget)
                    self.assertEqual(run.solved, cut)
                    if cut:
                        self.assertEqual((run.steps, run.checks, run.taken),
                                         (full.steps, full.checks, full.taken))
                seen.add("unsolved" if not full.solved else "within" if cut else
                         "past the budget" if full.checks > budget else "past the sample cap")
        self.assertEqual(seen, {"unsolved", "within", "past the budget", "past the sample cap"})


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

    def test_a_token_outside_the_vocabulary_is_refused_wherever_it_stands(self):
        for at in range(ACTION_ROOM):
            sample = ["1"] * ACTION_ROOM
            sample[at] = "x8"
            with self.subTest(at=at), self.assertRaisesRegex(ValueError, "vocabulary tokens"):
                solve(lambda state, count, sample=sample: [sample] * count,
                      self.claim, LIBRARY, 4)

    def test_one_bad_sample_anywhere_in_a_batch_is_refused(self):
        for at in range(4):
            batch = [self.certificate] * 4
            batch[at] = self.certificate[:-1]
            with self.subTest(at=at), self.assertRaisesRegex(ValueError, "vocabulary tokens"):
                solve(lambda state, count, batch=batch: batch, self.claim, LIBRARY, 4)

    def test_any_vocabulary_token_may_stand_in_a_sample_and_all_of_them_in_one(self):
        tokens = [token for token in VOCAB if token != "[END]"]
        samples = [*([token, "[END]"] for token in tokens), [*tokens[:ACTION_ROOM - 1], "[END]"]]
        attempt = solve(Script(samples), self.claim, LIBRARY, len(samples))
        self.assertEqual((attempt.checks, attempt.codes),
                         (len(samples), {"syntax": len(samples)}))

    def test_a_sample_that_fills_the_room_is_judged(self):
        cut = ["1"] * ACTION_ROOM
        ended = [*["1"] * (ACTION_ROOM - 1), "[END]"]
        attempt = solve(Script([cut, ended]), self.claim, LIBRARY, 2)
        self.assertEqual((attempt.checks, attempt.codes), (2, {"syntax": 2}))

    def test_a_negative_budget_is_refused_and_a_budget_of_zero_asks_nothing(self):
        with self.assertRaises(ValueError):
            solve(Script([self.certificate]), self.claim, LIBRARY, -1)
        script = Script([self.certificate])
        self.assertEqual(solve(script, self.claim, LIBRARY, 0), Attempt((), 0, 0, 0, 0, {}))
        self.assertEqual(script.asked, [])


class InSteps(Audited):
    """A search in small steps, always run in both arms: the obligations shown, then hidden."""

    def search(self, walk, budget, proposer, *dealing):
        """The attempt and the script of a search with `proposer(*dealing)`. Both arms must make
        the same attempt, and see the same states but for the obligations' polynomials."""
        script, blind = proposer(*dealing), proposer(*dealing)
        attempt = solve_in_steps(script, walk, budget, visible=True)
        self.assertEqual(solve_in_steps(blind, walk, budget, visible=False), attempt)
        self.assertEqual([(hidden(state), count) for state, count in script.asked], blind.asked)
        return attempt, script

    def test_a_certificate_solves_in_one_check_for_each_variable(self):
        for walk, steps in certificates():
            arity = len(walk.order)
            fills = tuple(decode_step(step, arity) for step in steps)
            with self.subTest(goal=walk.claim.identifier()):
                attempt, script = self.search(walk, arity, Tree, along(steps))
                self.assertEqual((attempt.checks, attempt.taken, attempt.codes),
                                 (arity, arity, {"met": arity - 1, "closed": 1}))
                self.assertEqual(attempt.steps, (reduce(walk.take, fills, None),))
                self.assertEqual(verdict(walk.claim.record(), attempt), "PROVED")
                self.assertEqual([state for state, _ in script.asked],
                                 [transcript.state(walk, fills[:count], visible=True)
                                  for count in range(arity)])

    def test_every_judged_step_costs_a_check_and_a_repeat_goes_where_the_first_one_went(self):
        """The claim is dealt a dead step, one that is open and one that is met, over and over. The
        open one is completed once, wrongly, and the met one twice wrongly and then rightly."""
        right, wrong = OPENS["met"], OPENS["open"]
        attempt, script = self.search(worked(), 8, Tree, {
            after(): [OPENS["dead"], wrong, right], after(wrong): [NOTHING],
            after(right): [FILLS["dead"], FILLS["bad_map"], FILLS["closed"]]})
        self.assertEqual(attempt, Attempt(
            attempt.steps, 7, 15, 20, sum(map(len, script.dealt)),
            {"dead": 2, "open": 1, "residual": 1, "met": 1, "bad_map": 1, "closed": 1}))
        self.assertEqual(script.counts, [8, 6, 4, 2])
        self.assertEqual(verdict(worked().claim.record(), attempt), "PROVED")

    def test_only_a_step_that_is_met_or_open_goes_on_to_the_next_variable(self):
        for code, step in OPENS.items():
            with self.subTest(code):
                attempt, _ = self.search(worked(), 1, Tree, {after(): [step]})
                self.assertEqual((attempt.checks, attempt.codes), (1, {code: 1}))
                _, script = self.search(worked(), 2, Script, [step], [["[END]"]])
                goes_on = [accepted(state) for state, _ in script.asked if accepted(state)]
                self.assertEqual(goes_on, [after(step)] if code in ("met", "open") else [])

    def test_the_step_for_the_last_variable_closes_the_claim_or_ends_its_rollout(self):
        ends = [("met", code, step) for code, step in FILLS.items()]
        for first, code, step in (*ends, ("open", "residual", NOTHING)):
            with self.subTest(code):
                attempt, _ = self.search(worked(), 8, Tree, along([OPENS[first], step]))
                self.assertEqual((attempt.checks, attempt.codes), (2, {first: 1, code: 1}))
                self.assertEqual((attempt.solved, attempt.taken),
                                 (True, 2) if code == "closed" else (False, 32))

    def test_a_failed_fill_is_not_shown_to_the_next_one(self):
        right = OPENS["met"]
        wrong = [["fill", "0", ",", str(slope), "x1", "[END]"] for slope in range(1, 10)]
        attempt, script = self.search(worked(), 16, Tree, {
            after(): [right], after(right): [*wrong, FILLS["closed"]]})
        self.assertEqual((attempt.checks, attempt.taken, attempt.codes),
                         (11, 20, {"met": 1, "dead": 9, "closed": 1}))
        after_it = transcript.state(worked(), [decode_step(right, 2)], visible=True)
        self.assertEqual(script.asked[1:], [(after_it, 8), (after_it, 7)])

    def test_the_same_fill_after_another_first_step_is_judged_again(self):
        first, other = OPENS["open"], other_lemma(OPENS["open"])
        attempt, _ = self.search(worked(), 8, Script, [first, other], [NOTHING])
        self.assertEqual((attempt.checks, attempt.codes), (4, {"open": 2, "residual": 2}))

    def test_the_claim_is_asked_for_up_to_64_samples_and_a_later_state_for_up_to_8(self):
        """The lemma is 1 at (a, 0), so each first step leaves 999 and zeros never close it."""
        walk = Walk(constant(1000), LIBRARY)
        opens = [["open", *step] for step in itertools.islice(ones(), 64)]
        for budget, counts in ((1, [1]), (8, [8, 7, 5, 3, 1]),
                               (100, [64] + [8] * 46 + [7, 5, 3, 1])):
            with self.subTest(budget=budget):
                attempt, script = self.search(walk, budget, Script, opens, [NOTHING])
                self.assertEqual((attempt.checks, script.counts), (budget, counts))

    def test_garbage_costs_the_same_in_small_steps_as_in_whole_actions(self):
        for seed in range(20):
            rng = random.Random(seed)
            deck = list(itertools.islice(babble(rng), rng.choice((1, 4, 100))))
            budget = rng.choice((0, 1, 4, 16, 64))
            with self.subTest(seed=seed):
                attempt, script = self.search(worked(), budget, shuffled, deck, seed)
                whole = shuffled(deck, seed)
                self.assertEqual(solve(whole, worked().claim, LIBRARY, budget), attempt)
                self.assertEqual(whole.counts, script.counts)

    def test_neither_search_reads_the_actions_of_the_other(self):
        claim, (certificate,) = spelled(items("A.affine")[0])
        attempt, _ = self.search(Walk(claim, LIBRARY), 1, Script, [certificate])
        self.assertEqual(attempt.codes, {"syntax": 1})
        attempt = solve(Script([OPENS["met"]]), worked().claim, LIBRARY, 1)
        self.assertEqual(attempt.codes, {"syntax": 1})

    def test_the_budget_holds_the_counts_add_up_and_the_kernel_proves_every_solve(self):
        ends = set()
        for seed in range(200):
            rng = random.Random(seed)
            walk, deck = rng.choice(step_decks())
            deck = rng.sample(deck, rng.randint(1, len(deck)))
            budget = rng.choice((1, 2, 3, 5, 8, 16, 64))
            with self.subTest(seed=seed):
                attempt, script = self.search(walk, budget, shuffled, deck, seed)
                self.audit(attempt, script, walk.claim, budget,
                           transcript.state(walk, [], visible=True))
                ends.add("solved" if attempt.solved else
                         "budget" if attempt.checks == budget else "sample cap")
        self.assertEqual(ends, {"solved", "budget", "sample cap"})

    def test_a_false_goal_is_never_solved(self):
        for walk, steps in certificates():
            false = Walk(falsified(walk.claim), LIBRARY)
            with self.subTest(goal=walk.claim.identifier()):
                attempt, _ = self.search(false, len(steps), Tree, along(steps))
                self.assertEqual((attempt.steps, attempt.codes),
                                 ((), {"met": len(steps) - 1, "dead": 1}))
        for seed in range(60):
            rng = random.Random(seed)
            walk, deck = rng.choice(step_decks())
            claim, whole = rng.choice(decks())
            with self.subTest(seed=seed):
                attempt, _ = self.search(Walk(falsified(walk.claim), LIBRARY), 64, shuffled, deck,
                                         seed)
                self.assertFalse(attempt.solved)
                self.assertFalse(solve(shuffled(whole, seed), falsified(claim), LIBRARY,
                                       64).solved)

    def test_a_search_at_a_smaller_budget_solves_just_when_a_larger_one_solved_within_it(self):
        seen = set()
        for seed in range(60):
            rng = random.Random(seed)
            walk, steps = rng.choice([found for found in certificates() if len(found[1]) < 4])
            dealing = (steps, seed, rng.choice((0.1, 0.3, 0.6)), rng.choice((1, 2, 8)))
            full, _ = self.search(walk, 64, Streams, *dealing)
            for budget in (1, 2, 4, 8, 16):
                cut = full.solved and within(budget, full.checks, full.taken)
                with self.subTest(seed=seed, budget=budget):
                    run = solve_in_steps(Streams(*dealing), walk, budget, visible=True)
                    self.assertEqual(run.solved, cut)
                    if cut:
                        self.assertEqual((run.steps, run.checks, run.taken),
                                         (full.steps, full.checks, full.taken))
                seen.add("unsolved" if not full.solved else "within" if cut else
                         "past the budget" if full.checks > budget else "past the sample cap")
        self.assertEqual(seen, {"unsolved", "within", "past the budget", "past the sample cap"})

    def test_a_state_too_long_for_the_context_ends_its_rollout_and_costs_nothing(self):
        """With its obligation hidden, a claim's state is as long as it is for whole actions. This
        one then has no token to spare: it does not fit with the obligation shown, and hidden it
        leaves no room for a second state."""
        walk = Walk(claim_of_length(CONTEXT - ACTION_ROOM), LIBRARY)
        script = Script([OPENS["open"]])
        self.assertEqual(solve_in_steps(script, walk, 4, visible=True),
                         Attempt((), 0, 0, 0, 0, {"overflow": 1}))
        self.assertEqual(script.asked, [])
        self.assertEqual(solve_in_steps(script, walk, 4, visible=False),
                         Attempt((), 1, 16, 16, 16 * len(OPENS["open"]),
                                 {"open": 1, "overflow": 1}))

    def test_a_proposer_or_a_budget_that_breaks_the_contract_is_refused(self):
        step = OPENS["met"]
        for name, propose in (("too few", lambda state, count: [step] * (count - 1)),
                              ("no end", lambda state, count: [step[:-1]] * count)):
            with self.subTest(name), self.assertRaises(ValueError):
                solve_in_steps(propose, worked(), 4, visible=True)
        with self.assertRaises(ValueError):
            solve_in_steps(Script([step]), worked(), -1, visible=True)
