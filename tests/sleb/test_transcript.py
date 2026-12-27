"""The transcript of small steps: what a policy reads before each one, in both arms."""

import re
import unittest
from fractions import Fraction

from ananta.domains import sos
from ananta.domains.algebra import problem
from ananta.rls.polynomial import Budget, compose
from ananta.rls.statement import statement
from ananta.sleb import imitation
from ananta.sleb.actions import Use
from ananta.sleb.library import standard
from ananta.sleb.steps import Open, Walk
from ananta.sleb.tokens import (
    ACTION_ROOM,
    CONTEXT,
    GOAL_VARIABLES,
    Overflow,
    decode_poly,
    decode_step,
    encode_action,
    encode_poly,
    encode_problem,
)
from ananta.sleb.transcript import state

LIBRARY = standard()
MOTZKIN = 1
X = ("x0", "x1")
ROOM = CONTEXT - ACTION_ROOM


def walk_of(goal):
    return Walk(statement(problem(X, goal)), LIBRARY)


def walk_of_length(length, visible):
    """A walk over x0 and x1 whose first state takes `length` tokens. Its goal is 1 on either
    axis, so an obligation takes two tokens more where it is visible."""
    goal = {(0, 0): Fraction(1), (2, 2): Fraction(1)}
    room = length - len(state(walk_of(goal), [], visible)) + len(encode_poly(goal, X))
    powers = ((2 * i, 2 * j) for i in range(2, 9) for j in range(1, 9))
    while len(encode_poly(goal, X)) < room - 60:
        goal[next(powers)] = Fraction(10**40)
    while len(encode_poly(goal, X)) < room:
        goal[2, 2] *= 10
    return walk_of(goal)


class WorkedExample(unittest.TestCase):
    """The redesign's example: Motzkin's form at a = x0 + 1 and b = 2 x0 - x1."""

    def test_each_state_reads_as_the_plan_writes_it(self):
        maps = [decode_poly(text.split(), X) for text in ("1 x0 + 1", "2 x0 - 1 x1")]
        goal = compose(LIBRARY.entries[MOTZKIN].target, maps, 2, Budget())
        opened = "open use L1 1 x0 + 1 , 2 x0 [END]"
        for visible, first, second in (
                (True, "[OBL] x0 : 0 2 x0 ^ 6 + 8 4 x0 ^ 5 + 8 2 x0 ^ 4 - 8 x0 ^ 3 - 8 x0 ^ 2 + 1 "
                       "[ACT]", "[OBL] x1 : 1 x1 ^ 4 - 2 x1 ^ 2 + 1 [ACT]"),
                (False, "[OBL] x0 [ACT]", "[OBL] x1 [ACT]")):
            before = " ".join(encode_problem(LIBRARY, goal, 2))
            with self.subTest(visible=visible):
                self.assertEqual(" ".join(state(walk_of(goal), [], visible)), f"{before} {first}")
                step = decode_step(opened.split(), 2)
                self.assertEqual(" ".join(state(walk_of(goal), [step], visible)),
                                 f"{before} {first} {opened} {second}")


class Certificates(unittest.TestCase):
    """Every state on the way through the A.affine and A.proj items of seeds 0 to 2."""

    @classmethod
    def setUpClass(cls):
        cls.paths = []
        for item in (item for seed in (0, 1, 2)
                     for item in sos.generate(seed, 8, ["A.affine", "A.proj"])):
            walk = Walk(statement(item.problem), LIBRARY)
            steps = imitation.steps(item.evidence["tree"], len(walk.order), LIBRARY, walk.order)
            cls.paths += [(walk, steps[:count]) for count in range(len(steps))]

    def test_a_state_reads_back_as_the_goal_on_each_axis_and_the_accepted_steps(self):
        for walk, steps in self.paths:
            arity, goal = len(walk.order), walk.claim.target
            names = GOAL_VARIABLES[:arity]
            head, *turns = " ".join(state(walk, steps, True)).split(" [OBL] ")
            self.assertEqual(head.split(), encode_problem(LIBRARY, goal, arity))
            shown, written = zip(*(turn.split(" [ACT]") for turn in turns), strict=True)
            for variable, text in zip(walk.order[:len(steps) + 1], shown, strict=True):
                name, axis = text.split(" : ")
                self.assertEqual(name, names[variable])
                self.assertEqual(decode_poly(axis.split(), names),
                                 {p: c for p, c in goal.items() if sum(p) == p[variable]})
            *accepted, next_one = written
            self.assertEqual([decode_step(text.split(), arity) for text in accepted], steps)
            self.assertEqual(next_one, "")

    def test_the_hidden_state_is_the_visible_one_without_the_obligations_polynomials(self):
        for walk, steps in self.paths:
            visible = " ".join(state(walk, steps, True))
            hidden, cut = re.subn(r"(\[OBL\] x\d) : [^\[]+", r"\1 ", visible)
            self.assertEqual(cut, len(steps) + 1)
            self.assertEqual(state(walk, steps, False), hidden.split())

    def test_a_state_goes_on_from_the_state_and_the_step_before_it(self):
        """So a policy that learns from an item's last transcript has read every state of it."""
        for walk, steps in self.paths:
            for visible in (True, False):
                if steps:
                    before = [*state(walk, steps[:-1], visible),
                              *encode_action(steps[-1], len(walk.order))]
                    after = state(walk, steps, visible)
                    self.assertEqual(after[:len(before)], before)
                    self.assertEqual(after[len(before):].count("[OBL]"), 1)


class Room(unittest.TestCase):
    def test_a_state_leaves_the_room_a_step_may_take_or_overflows(self):
        for visible in (True, False):
            with self.subTest(visible=visible):
                self.assertEqual(len(state(walk_of_length(ROOM, visible), [], visible)), ROOM)
                with self.assertRaises(Overflow):
                    state(walk_of_length(ROOM + 1, visible), [], visible)

    def test_a_state_that_fits_only_without_its_obligation_overflows_only_with_it(self):
        walk = walk_of_length(ROOM, visible=False)
        self.assertEqual(len(state(walk, [], visible=False)), ROOM)
        with self.assertRaises(Overflow):
            state(walk, [], visible=True)

    def test_a_step_that_the_tokens_cannot_hold_overflows(self):
        with self.assertRaises(Overflow):
            state(walk_of_length(1000, True), [Open(Use(40, ({}, {})))], visible=True)


if __name__ == "__main__":
    unittest.main()
