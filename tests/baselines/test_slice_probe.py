"""The slice enumerator's answers are kernel proofs, and it finds them without a family hint."""

import json
import unittest
from fractions import Fraction
from pathlib import Path

from ananta.domains import sos
from ananta.domains.algebra import add, const, linear, problem
from ananta.rls.statement import statement
from experiments.rls_hard import slice_probe

RECORD = Path(__file__).parents[2] / "experiments" / "rls_hard" / "slice_probe.json"


class SliceProbe(unittest.TestCase):
    def test_it_proves_an_item_of_every_family_the_record_names(self):
        self.assertEqual(set(json.loads(RECORD.read_text())["solve"]), set(slice_probe.FAMILIES))
        for item in sos.generate(7, 1, slice_probe.FAMILIES):
            with self.subTest(item.family, **item.knobs):
                self.assertTrue(slice_probe.attempt(item.problem)[0])

    def test_it_does_not_prove_a_false_goal(self):
        """The forms reach zero, so an image less any positive constant is negative somewhere."""
        item = next(iter(sos.generate(7, 1, ["A.affine"])))
        claim = statement(item.problem)
        arity = len(claim.variables)
        for shift in (Fraction(-1), Fraction(-1, 1000)):
            moved = problem(claim.variables, add(claim.target, const(shift, arity)))
            self.assertFalse(slice_probe.attempt(moved)[0])

    def test_the_kernel_refuses_maps_that_do_not_give_the_goal(self):
        item = next(iter(sos.generate(7, 1, ["A.affine"])))
        claim = statement(item.problem)
        arity = len(claim.variables)
        one = (0,) * arity
        wrong = {one: [Fraction(1), Fraction(1)], next(iter(linear([1] + [0] * arity, arity))):
                 [Fraction(1), Fraction(1)]}
        self.assertFalse(slice_probe.proved(claim, list(range(arity)), ("motzkin",), [wrong],
                                            homogeneous=False))


if __name__ == "__main__":
    unittest.main()
