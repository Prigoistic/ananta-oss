"""SLEB tokens: the vocabulary, the polynomial grammar, actions, states and the channel."""

import random
import unittest
from fractions import Fraction

from ananta.sleb.actions import Diagnostic, Divide, Use, UseCancel
from ananta.sleb.library import standard
from ananta.sleb.tokens import (
    ACTION_ROOM,
    CONTEXT,
    DIAGNOSTIC_ROOM,
    GOAL_VARIABLES,
    KINDS,
    MAX_DIGITS,
    VOCAB,
    Channel,
    Malformed,
    Overflow,
    channel,
    decode_action,
    decode_poly,
    encode_action,
    encode_poly,
    encode_state,
)

X = ("x0", "x1")


def random_poly(rng, arity):
    poly = {}
    for _ in range(rng.randint(0, 12)):
        power = tuple(rng.randint(0, 6) for _ in range(arity))
        numerator = rng.choice((rng.randint(-9, 9), rng.randint(-10**30, 10**30)))
        poly[power] = Fraction(numerator, rng.choice((1, 1, 2, 7, 10**12)))
    return {power: c for power, c in poly.items() if c}


def kinds(tokens):
    return [KINDS[kind] for kind, _, _ in channel(tokens)]


def goal_of_length(length):
    """A goal over x0, x1 whose tokens number exactly `length`."""
    goal = {(0, 0): Fraction(1)}
    while len(encode_poly(goal, X)) < length - 90:
        goal[(len(goal), 0)] = Fraction(1)
    while len(encode_poly(goal, X)) < length:
        goal[(0, 0)] = 10 * goal[(0, 0)] + 1
    return goal


class Vocabulary(unittest.TestCase):
    def test_the_vocabulary_is_small_and_has_no_repeats(self):
        self.assertLessEqual(len(VOCAB), 64)
        self.assertEqual(len(set(VOCAB)), len(VOCAB))

    def test_every_token_has_a_kind_and_others_are_refused(self):
        for token in VOCAB:
            Channel().push(token)
        with self.assertRaises(ValueError):
            Channel().push("x8")


class Polynomials(unittest.TestCase):
    def test_terms_run_high_degree_first_with_digits_least_significant_first(self):
        poly = {(2, 1): Fraction(3, 2), (0, 0): Fraction(-10), (1, 0): Fraction(12)}
        self.assertEqual(encode_poly(poly, X),
                         ["3", "/", "2", "x0", "^", "2", "x1", "+", "2", "1", "x0", "-", "0", "1"])
        self.assertEqual(encode_poly({}, X), ["0"])

    def test_decode_inverts_encode(self):
        rng = random.Random(0)
        for _ in range(500):
            names = GOAL_VARIABLES[:rng.randint(1, 8)]
            poly = random_poly(rng, len(names))
            self.assertEqual(decode_poly(encode_poly(poly, names), names), poly)

    def test_decode_adds_like_terms_in_any_order(self):
        self.assertEqual(decode_poly(["1", "x1", "x0", "+", "2", "x0", "x1"], X),
                         {(1, 1): Fraction(3)})
        self.assertEqual(decode_poly(["1", "x0", "-", "1", "x0"], X), {})

    def test_like_terms_cannot_add_up_past_the_digit_limit(self):
        nines = ["9"] * MAX_DIGITS
        p, q = 4 * 10**38 + 1, 4 * 10**38 + 3
        for tokens in ([*nines, "x0", "+", *nines, "x0"],
                       ["1", "/", *str(p)[::-1], "x0", "+", "1", "/", *str(q)[::-1], "x0"]):
            with self.subTest(tokens=len(tokens)), self.assertRaises(Malformed):
                decode_poly(tokens, X)

    def test_decode_refuses_what_no_polynomial_spells(self):
        for tokens in ([], ["1", "/", "0"], ["1"] * 78, ["1", "x0", "^", "5", "6"],
                       ["1", "x0", "x1"], ["x0"], ["1", "+"]):
            with self.subTest(tokens=tokens), self.assertRaises(Malformed):
                decode_poly(tokens, X[:1])


class Actions(unittest.TestCase):
    def test_actions_round_trip(self):
        line = {(1, 0, 0): Fraction(2), (0, 0, 0): Fraction(-1, 3)}
        quadratic = {(0, 2, 0): Fraction(1), (1, 0, 1): Fraction(-5)}
        for action in (Use(3, (line, quadratic)), UseCancel(0, (line, quadratic, {})),
                       Divide((line,))):
            with self.subTest(action=type(action).__name__):
                self.assertEqual(decode_action(encode_action(action, 3), 3), action)

    def test_generated_garbage_is_malformed(self):
        for tokens in (["use", "L1", "1", "x0"], ["use", "1", "x0", "[END]"],
                       ["divide", "1", "x5", "[END]"], ["use", "L1", "1", "[END]", "[END]"],
                       ["closed", "[END]"], ["use", "L1", "1", ",", "[END]"]):
            with self.subTest(tokens=tokens), self.assertRaises(Malformed):
                decode_action(tokens, 2)

    def test_an_action_has_one_spelling(self):
        self.assertEqual(decode_action(["use", "L1", "1", "x0", "^", "2", ",", "0", "[END]"], 2),
                         Use(1, ({(2, 0): Fraction(1)}, {})))
        doubled = [name for name in GOAL_VARIABLES for _ in range(2)]
        squares = ["1", *doubled, "+", "1", *doubled[:14], "+", "1", *doubled[:12]]
        for other in (["use", "L1", "1", "x0", "x0", ",", "0", "[END]"],
                      ["use", "L1", "+", "1", "x0", ",", "0", "[END]"],
                      ["use", "L1", "1", "+", "1", "x0", ",", "0", "[END]"],
                      ["use", "L1", "2", "/", "4", "x0", ",", "0", "[END]"],
                      ["use", "L1", "1", "0", "x0", ",", "0", "[END]"],
                      ["use", "L1", "1", "x0", ",", "0", "x1", "[END]"],
                      ["divide", *squares, "[END]"]):
            with self.subTest(tokens=other), self.assertRaises(Malformed):
                decode_action(other, 2 if other[0] == "use" else 8)

    def test_a_decoded_action_is_written_back_token_for_token(self):
        rng = random.Random(0)
        decoded = 0
        for _ in range(4000):
            arity = rng.randint(1, 3)
            maps = tuple({power: c % 97 - 48 or Fraction(1, 3) for power, c in
                          random_poly(rng, arity).items() if sum(power) < 9} for _ in range(2))
            try:
                tokens = encode_action(Use(rng.randrange(6), maps), arity)
            except Overflow:
                continue
            at = rng.randrange(2, len(tokens) - 1)
            change = rng.choice(([rng.choice(VOCAB)], [rng.choice(VOCAB), tokens[at]], []))
            changed = [*tokens[:at], *change, *tokens[at + 1:]]
            try:
                action = decode_action(changed, arity)
            except Malformed:
                continue
            decoded += 1
            self.assertEqual(encode_action(action, arity), changed)
        self.assertGreater(decoded, 200)

    def test_an_action_the_decoder_cannot_read_back_does_not_encode(self):
        line = {(1, 0): Fraction(1)}
        for action in (Use(1, ({(65, 0): Fraction(1)}, {})), Use(1, ({(1, 0): Fraction(0)}, {})),
                       Use(-1, (line, {})), Use(40, (line, {}))):
            with self.subTest(action=action), self.assertRaises(Overflow):
                encode_action(action, 2)

    def test_an_action_takes_at_most_its_room(self):
        long = {(i, 0): Fraction(1) for i in range(1, 30)}
        with self.assertRaises(Overflow):
            encode_action(Use(1, (long, {})), 2)
        spelled = ["use", "L1", *encode_poly(long, X), ",", "0", "[END]"]
        self.assertGreater(len(spelled), ACTION_ROOM)
        with self.assertRaisesRegex(Malformed, "at most"):
            decode_action(spelled, 2)


class States(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = standard()

    def test_layout_lists_the_library_then_goal_diagnostic_and_action_marker(self):
        goal = {(2, 0): Fraction(1), (0, 0): Fraction(1)}
        tokens = encode_state(self.library, goal, 2)
        self.assertEqual(tokens[0], "[LIB]")
        self.assertEqual(tokens[-3:], ["[DIAG]", "none", "[ACT]"])
        start = tokens.index("[GOAL]")
        self.assertEqual(tokens[start + 1:start + 4], ["x0", "x1", ":"])
        self.assertEqual(decode_poly(tokens[start + 4:-3], X), goal)
        self.assertEqual(sum(t.startswith("L") for t in tokens), len(self.library.entries))

    def test_a_long_residual_keeps_its_highest_degree_terms(self):
        residual = {(i, j): Fraction(i + 7 * j + 1) for i in range(20) for j in range(20)}
        diagnostic = Diagnostic("residual", residual)
        tokens = encode_state(self.library, {(0, 0): Fraction(1)}, 2, diagnostic)
        shown = tokens[tokens.index("residual") + 1:-1]
        self.assertEqual(shown[-1], "[TRUNC]")
        self.assertLessEqual(len(shown), DIAGNOSTIC_ROOM)
        kept = decode_poly(shown[:-1], X)
        lowest_kept = min(sum(power) for power in kept)
        self.assertTrue(all(sum(power) <= lowest_kept for power in residual.keys() - kept))
        self.assertTrue(all(residual[power] == c for power, c in kept.items()))

    def test_a_cut_diagnostic_keeps_its_marker_or_the_state_overflows(self):
        fixed = len(encode_state(self.library, {}, 2, Diagnostic("dead"))) - 1
        dead = Diagnostic("dead", {(1, 0): Fraction(1)})
        one_left = goal_of_length(CONTEXT - ACTION_ROOM - fixed - 1)
        self.assertEqual(encode_state(self.library, one_left, 2, dead)[-4:],
                         ["[DIAG]", "dead", "[TRUNC]", "[ACT]"])
        none_left = goal_of_length(CONTEXT - ACTION_ROOM - fixed)
        self.assertEqual(len(encode_state(self.library, none_left, 2, Diagnostic("dead"))),
                         CONTEXT - ACTION_ROOM)
        with self.assertRaises(Overflow):
            encode_state(self.library, none_left, 2, dead)

    def test_a_state_that_cannot_fit_overflows(self):
        huge = {(i, j): Fraction(10**9) for i in range(40) for j in range(40)}
        with self.assertRaises(Overflow):
            encode_state(self.library, huge, 2)
        self.assertGreater(len(encode_poly(huge, X)), CONTEXT)


class Channels(unittest.TestCase):
    def test_kinds_terms_and_places_on_an_action(self):
        tokens = ["[ACT]", "use", "L1", "2", "1", "x0", "^", "2", "-", "3", "/", "4", ",", "1",
                  "[END]"]
        self.assertEqual(channel(tokens), [
            (0, 0, 0), (3, 0, 0), (1, 0, 0), (6, 0, 0), (6, 0, 1), (9, 0, 0), (10, 0, 0),
            (8, 0, 0), (5, 1, 0), (6, 1, 0), (10, 1, 0), (7, 1, 0), (0, 0, 0), (6, 0, 0),
            (0, 0, 0)])

    def test_declared_variables_differ_from_monomial_variables(self):
        tokens = encode_state(standard(), {(1, 0): Fraction(-1)}, 2)
        goal = tokens.index("[GOAL]")
        self.assertEqual(kinds(tokens[goal:goal + 7]),
                         ["structure", "declared", "declared", "structure", "separator",
                          "numerator", "variable"])

    def test_the_channel_is_causal(self):
        goal = {(1, 0): Fraction(-12), (0, 2): Fraction(3, 4)}
        tokens = encode_state(standard(), goal, 2, Diagnostic("residual", goal))
        tokens += encode_action(Divide((goal,)), 2)
        full = channel(tokens)
        for cut in range(0, len(tokens), 7):
            self.assertEqual(channel(tokens[:cut]), full[:cut])
