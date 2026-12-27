"""Obligations against real certificates: no slice of a true one is dead, and wrong slices show."""

import random
import unittest
from collections import Counter
from fractions import Fraction

from ananta.domains import sos
from ananta.rls.polynomial import Budget, add, compose, evaluate
from ananta.rls.rules import APPLY_LEMMA, APPLY_MULTIPLIED_LEMMA, judge, obligations
from ananta.rls.statement import statement
from ananta.sleb import imitation
from ananta.sleb.actions import UseCancel
from ananta.sleb.library import standard

S0_SEEDS = (0, 1, 2, *range(1000, 1010))


def upto(maps, free):
    """The maps as filled once only the variables in `free` have been."""
    return [{power: c for power, c in poly.items()
             if all(not e or i in free for i, e in enumerate(power))} for poly in maps]


def left(goal, form, maps, point):
    """The goal less the lemma at `point`, by evaluating each map there and expanding nothing."""
    return evaluate(goal.target, point) - evaluate(form, tuple(evaluate(m, point) for m in maps))


class Certificates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Each S0 certificate of the two training families: goal, lemma form, maps, rule."""
        library, cls.applied = standard(), []
        for seed in S0_SEEDS:
            for item in sos.generate(seed, 8, ("A.affine", "A.proj")):
                goal = statement(item.problem)
                (action,) = imitation.path(item.evidence["tree"], len(goal.variables), library)
                lemma = library.entries[action.slot]
                cancels = isinstance(action, UseCancel)
                cls.applied.append((goal, lemma.base if cancels else lemma.target, action.maps,
                                    APPLY_MULTIPLIED_LEMMA if cancels else APPLY_LEMMA))

    def test_every_slice_of_every_certificate_meets_its_obligations(self):
        self.assertEqual(Counter(rule.name for *_, rule in self.applied),
                         {"apply_lemma": 104, "apply_multiplied_lemma": 104})
        for goal, form, maps, rule in self.applied:
            arity = len(goal.variables)
            for axis, face in obligations(rule, goal):
                image = compose(form, upto(maps, face.free), arity, Budget())
                self.assertEqual([judge(axis, image).code, judge(face, image).code],
                                 ["met", "met"])

    def test_a_wrong_coefficient_in_any_slice_is_caught(self):
        """It is never `met` unless it leaves the goal's slice as it is, and 94 times in
        100 it is `dead`, with a point where every completion is negative."""
        rng, wrong, dead = random.Random(0), Counter(), Counter()
        for goal, form, maps, rule in self.applied:
            arity = len(goal.variables)
            filled = ()
            for axis, face in obligations(rule, goal):
                (variable,), before, filled = axis.free, filled, face.free
                slope = tuple(int(i == variable) for i in range(arity))
                for power in [slope] if before else [slope, (0,) * arity]:
                    planted = upto(maps, filled)
                    place = rng.randrange(len(planted))
                    planted[place] = add(planted[place], {power: Fraction(rng.choice((-2, -1, 1,
                                                                                      2)))})
                    image = compose(form, planted, arity, Budget())
                    later = [add(m, {tuple(int(i == j) for i in range(arity)):
                                     Fraction(rng.randint(1, 5))
                                     for j in range(arity) if j not in filled}) for m in planted]
                    for obligation in (axis, face):
                        found = judge(obligation, image)
                        same = upto([image], obligation.free)[0] == obligation.shown
                        self.assertEqual(found.code == "met", same)
                        wrong[obligation.kind] += not same
                        dead[obligation.kind] += found.code == "dead"
                        if found.code == "dead":
                            self.assertLess(left(goal, form, later, found.witness), 0)
        for kind in ("axis", "face"):
            self.assertGreater(wrong[kind], 500)
            self.assertGreater(dead[kind], 0.94 * wrong[kind])


if __name__ == "__main__":
    unittest.main()
