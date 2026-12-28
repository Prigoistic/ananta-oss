"""Small steps: a lemma application filled one variable at a time, its judge and its labels."""

import random
import unittest
from fractions import Fraction

from ananta.domains import sos
from ananta.domains.algebra import const, lemma_node, problem
from ananta.rls import VERSION, check_request
from ananta.rls.polynomial import Budget, add, compose, scale
from ananta.rls.statement import statement
from ananta.sleb import imitation, tokens
from ananta.sleb.actions import Divide, Invalid, Step, Use, UseCancel, evidence
from ananta.sleb.library import standard
from ananta.sleb.steps import Fill, Open, Partial, Walk, split

LIBRARY = standard()
MOTZKIN_MULTIPLIED, MOTZKIN, ROBINSON = 0, 1, 5


def line(arity, constant, *coefficients):
    poly = {tuple(int(i == j) for j in range(arity)): Fraction(c)
            for i, c in enumerate(coefficients) if c}
    return poly | ({(0,) * arity: Fraction(constant)} if constant else {})


def items():
    """Every A.affine and A.proj item of S0's seeds, which hold 208 certificates."""
    return [item for seed in (0, 1, 2) for item in
            sos.generate(seed, 8, ["A.affine", "A.proj", "C.robinson_affine", "C.robinson_proj"])]


def finish(walk, steps):
    """The outcome of every step, up to the first that cannot go on."""
    partial, outcomes = None, []
    for step in steps:
        outcomes.append(walk.take(partial, step))
        partial = outcomes[-1]
        if not isinstance(partial, Partial) or partial.code == "dead":
            break
    return outcomes


class WorkedExample(unittest.TestCase):
    """The redesign's example: Motzkin's form at a = x0 + 1 and b = 2 x0 - x1."""

    MAPS = (line(2, 1, 1), line(2, 0, 2, -1))

    def setUp(self):
        goal = compose(LIBRARY.entries[MOTZKIN].target, list(self.MAPS), 2, Budget())
        self.walk = Walk(statement(problem(["x0", "x1"], goal)), LIBRARY)
        self.first = Open(Use(MOTZKIN, (line(2, 1, 1), line(2, 0, 2))))

    def test_the_right_steps_meet_their_obligations_and_close(self):
        self.assertEqual(self.walk.order, (0, 1))
        partial, step = finish(self.walk, [self.first, Fill(({}, line(2, 0, 0, -1)))])
        self.assertEqual(partial.code, "met")
        self.assertTrue(step.closed)
        verdict = check_request({"version": VERSION, "problem": self.walk.claim.record(),
                                 "evidence": evidence([step], LIBRARY)})
        self.assertEqual(verdict["verdict"], "PROVED")

    def test_a_wrong_sign_on_the_last_variable_does_not_close(self):
        *_, step = finish(self.walk, [self.first, Fill(({}, line(2, 0, 0, 1)))])
        self.assertIsInstance(step, Step)
        self.assertFalse(step.closed)

    def test_a_wrong_first_part_is_dead(self):
        wrong = Open(Use(MOTZKIN, (line(2, 1, 2), line(2, 0, 2))))
        self.assertEqual([o.code for o in finish(self.walk, [wrong])], ["dead"])

    def test_the_transcript_spells_as_the_plan_does(self):
        spelled = " ".join(tokens.encode_action(self.first, 2))
        self.assertEqual(spelled, "open use L1 1 x0 + 1 , 2 x0 [END]")
        self.assertEqual(" ".join(tokens.encode_action(Fill(({}, line(2, 0, 0, -1))), 2)),
                         "fill 0 , - 1 x1 [END]")
        axis = self.walk.shown(1)
        self.assertEqual(" ".join(tokens.encode_obligation(axis, 2, visible=True)),
                         "[OBL] x1 : 1 x1 ^ 4 - 2 x1 ^ 2 + 1 [ACT]")
        self.assertEqual(tokens.encode_obligation(axis, 2, visible=False),
                         ["[OBL]", "x1", "[ACT]"])


class Refusals(unittest.TestCase):
    def setUp(self):
        goal = compose(LIBRARY.entries[MOTZKIN].target, [line(2, 1, 1), line(2, 0, 2, -1)], 2,
                       Budget())
        self.walk = Walk(statement(problem(["x0", "x1"], goal)), LIBRARY)
        self.maps = (line(2, 1, 1), line(2, 0, 2))

    def test_a_first_step_that_opens_nothing_usable_is_invalid(self):
        for code, step in {
            "unknown_lemma": Open(Use(len(LIBRARY.entries), self.maps)),
            "not_multiplied": Open(UseCancel(MOTZKIN, self.maps)),
            "bad_map": Open(Use(MOTZKIN, self.maps[:1])),
            "syntax": Fill(self.maps),
        }.items():
            with self.subTest(code):
                self.assertEqual(self.walk.take(None, step), Invalid(code))

    def test_a_step_may_add_only_the_terms_its_variable_brings(self):
        opened = self.walk.take(None, Open(Use(MOTZKIN, self.maps)))
        early = (line(2, 1, 1), line(2, 0, 2, -1))
        self.assertEqual(self.walk.take(None, Open(Use(MOTZKIN, early))), Invalid("bad_map"))
        for late in (line(2, 1), line(2, 0, 1), line(2, 1, 0, 1)):
            self.assertEqual(self.walk.take(opened, Fill(({}, late))), Invalid("bad_map"))
        mixed = {(1, 1): Fraction(1)}
        self.assertIsInstance(self.walk.take(opened, Fill(({}, mixed))), Step)
        self.assertEqual(self.walk.take(opened, Fill(({},))), Invalid("bad_map"))
        self.assertEqual(self.walk.take(opened, Open(Use(MOTZKIN, self.maps))), Invalid("syntax"))

    def test_flat_actions_and_steps_do_not_read_as_each_other(self):
        flat, step = Use(MOTZKIN, self.maps), Open(Use(MOTZKIN, self.maps))
        for decode, spelling in ((tokens.decode_step, tokens.encode_action(flat, 2)),
                                 (tokens.decode_action, tokens.encode_action(step, 2)),
                                 (tokens.decode_action, tokens.encode_action(Fill(self.maps), 2)),
                                 (tokens.decode_step, ["open", "divide", "1", "[END]"]),
                                 (tokens.decode_step, ["open", *tokens.encode_action(step, 2)]),
                                 (tokens.decode_step, [])):
            with self.subTest(spelling), self.assertRaises(tokens.Malformed):
                decode(spelling, 2)
        with self.assertRaises(tokens.Malformed):
            tokens.decode_step(["open", *tokens.encode_action(Divide(self.maps), 2)], 2)


class Labels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = []
        for item in items():
            claim = statement(item.problem)
            walk = Walk(claim, LIBRARY)
            cls.paths.append((item, walk, imitation.steps(
                item.evidence["tree"], len(claim.variables), LIBRARY, walk.order)))

    def test_every_certificate_is_met_step_by_step_and_closes(self):
        for item, walk, steps in self.paths:
            with self.subTest(item.id):
                *partials, last = finish(walk, steps)
                self.assertEqual(len(steps), len(walk.claim.variables))
                self.assertEqual({p.code for p in partials} - {"met"}, set())
                self.assertTrue(last.closed)

    def test_every_step_reads_back_from_its_spelling(self):
        for _, walk, steps in self.paths:
            arity = len(walk.claim.variables)
            for step in steps:
                self.assertEqual(tokens.decode_step(tokens.encode_action(step, arity), arity), step)

    def test_a_label_does_not_depend_on_which_symmetric_maps_the_certificate_holds(self):
        """Motzkin's form is even in both variables and symmetric in them."""
        rng = random.Random(0)
        for _ in range(50):
            maps = [line(3, *(rng.randint(-2, 2) for _ in range(4))) for _ in range(2)]
            order = tuple(rng.sample(range(3), 3))
            labels = []
            for a, b in ((0, 1), (1, 0)):
                for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    turned = (scale(maps[a], Fraction(s)), scale(maps[b], Fraction(t)))
                    tree = {"rule": "lemma", "id": LIBRARY.entries[MOTZKIN].id, "map": {
                        name: [[list(p), [c.numerator, c.denominator]] for p, c in m.items()]
                        for name, m in zip(LIBRARY.entries[MOTZKIN].variables, turned,
                                           strict=True)}}
                    labels.append(imitation.steps(tree, 3, LIBRARY, order))
            self.assertEqual(labels, labels[:1] * 8)

    def test_a_first_step_does_not_depend_on_what_the_later_ones_fill(self):
        """Motzkin's form lets its maps change signs and places, and only the parts that are filled
        first may choose among those."""
        rng = random.Random(0)
        for _ in range(50):
            order = tuple(rng.sample(range(3), 3))
            first = [{(0, 0, 0): Fraction(rng.randint(1, 3)),
                      tuple(int(place == order[0]) for place in range(3)): Fraction(sign)}
                     for sign in (1, -1)]
            opened = []
            for _ in range(4):
                later = [line(3, 0, *(rng.randint(-2, 2) * (place != order[0])
                                      for place in range(3))) for _ in first]
                maps = dict(zip("ab", map(add, first, later), strict=True))
                opened.append(imitation.steps(lemma_node(LIBRARY.entries[MOTZKIN].id, maps), 3,
                                              LIBRARY, order)[0])
            self.assertEqual(opened, opened[:1] * 4)

    def test_a_split_adds_up_to_the_application(self):
        for item, walk, steps in self.paths:
            whole = [dict(m) for m in steps[0].use.maps]
            for step in steps[1:]:
                whole = [add(m, part) for m, part in zip(whole, step.parts, strict=True)]
            use = type(steps[0].use)(steps[0].use.slot, tuple(whole))
            with self.subTest(item.id):
                self.assertEqual(split(use, walk.order), steps)


class Dead(unittest.TestCase):
    def test_a_goal_below_the_image_is_dead_at_the_first_step(self):
        maps = [line(2, 1, 1), line(2, 0, 2, -1)]
        goal = add(compose(LIBRARY.entries[MOTZKIN].target, maps, 2, Budget()), const(-1, 2))
        walk = Walk(statement(problem(["x0", "x1"], goal)), LIBRARY)
        first = split(Use(MOTZKIN, tuple(maps)), walk.order)[0]
        self.assertEqual(walk.take(None, first).code, "dead")


if __name__ == "__main__":
    unittest.main()
