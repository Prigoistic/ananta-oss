"""The axis probe's committed record is what its code computes, and its enumeration agrees with the
judge of the small steps."""

import json
import random
import unittest
from pathlib import Path

import numpy as np

from ananta.rls.statement import statement
from ananta.sleb import data, scored
from ananta.sleb.actions import Use
from ananta.sleb.steps import Open, Walk
from experiments.sleb_v1 import axis_probe

RECORD = json.loads((Path(axis_probe.__file__).with_name("axis_probe.json")).read_text())


class AxisProbe(unittest.TestCase):
    def test_the_record_is_what_the_code_computes(self):
        self.assertEqual(axis_probe.record(), RECORD)

    def test_a_slice_fits_exactly_when_the_judge_of_the_steps_says_met(self):
        rng = random.Random(0)
        codes = set()
        for item, library in rng.sample(axis_probe.unseen(), 12):
            lemmas, right, shown = axis_probe.question(item, library)
            fits = axis_probe.fitting(lemmas[right], shown)
            walk = Walk(statement(item.problem), library)
            (variable,), arity = shown.free, len(walk.order)
            unit = tuple(int(place == variable) for place in range(arity))
            constant = (0,) * arity
            chosen = [*np.flatnonzero(fits), *rng.sample(range(len(fits)), 20)]
            for at in chosen:
                a, a0, b, b0 = map(int, axis_probe.SLICES[at])
                maps = tuple({power: value for power, value in ((unit, slope), (constant, start))
                              if value} for slope, start in ((a, a0), (b, b0)))
                step = Open(Use(library.slot(lemmas[right].id), maps))
                code = walk.take(None, step).code
                codes.add(code)
                self.assertEqual(code == "met", bool(fits[at]))
        self.assertLessEqual({"met", "dead"}, codes)

    def test_the_unseen_set_offers_only_lemmas_that_training_may_not_show(self):
        banned = scored.banned()
        for _, library in axis_probe.unseen():
            forms = [entry.base for entry in library.entries if entry.base]
            self.assertEqual(len(forms), 3)
            self.assertTrue(all(data.goal_key(form) in banned for form in forms))


if __name__ == "__main__":
    unittest.main()
