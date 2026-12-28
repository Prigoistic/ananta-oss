"""The axis probe's committed record is what its code computes, and its enumeration agrees with the
judge of the small steps."""

import json
import random
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from ananta.baselines.slices import values
from ananta.rls.statement import statement
from ananta.sleb import data, matching, scored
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
        for item, library in rng.sample(scored.unseen(), 12):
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
        for _, library in scored.unseen():
            forms = [entry.base for entry in library.entries if entry.base]
            self.assertEqual(len(forms), 3)
            self.assertTrue(all(data.goal_key(form) in banned for form in forms))

    def test_the_training_code_finds_the_same_slices(self):
        for item, library in scored.unseen()[::6]:
            lemmas, _, shown = axis_probe.question(item, library)
            case = matching.case(item, library)
            for lemma, form in zip(lemmas, case.forms, strict=True):
                found = {tuple(int(poly.get(power, 0)) for poly in maps
                               for power in ((1,), (0,)))
                         for maps in matching.fitting(form, case.axis)}
                rows = axis_probe.SLICES[axis_probe.fitting(lemma, shown)]
                self.assertEqual(found, {tuple(map(int, row)) for row in rows})

    def test_partial_readers_score_the_same_through_the_scoring_of_a_run(self):
        pairs = scored.unseen()
        items = [matching.case(*pair) for pair in pairs]
        asked = [axis_probe.question(*pair) for pair in pairs]
        met: dict = {}
        for lemmas, right, shown in asked:
            own = lemmas[right].id
            met[own] = met.get(own, 0) + axis_probe.fitting(lemmas[right], shown).astype(int)
        blind = {own: axis_probe.SLICES[count.argmax()] for own, count in met.items()}
        rows = []
        for item, (lemmas, _, shown) in zip(items, asked, strict=True):
            goal = np.rint(axis_probe.on_axis(shown) @ axis_probe.POWERS)[6]
            for turn, lemma in enumerate(lemmas):
                a, a0, b, b0 = map(int, blind[lemma.id])
                maps = tuple({power: Fraction(value) for power, value in (((1,), slope),
                                                                          ((0,), start)) if value}
                             for slope, start in ((a, a0), (b, b0)))
                images = values(lemma.target, axis_probe.IMAGES) @ axis_probe.POWERS
                rows.append({"id": item.id, "turn": turn,
                             "answer": " ".join(matching.answer(0, maps)),
                             "none": -int((np.rint(images)[:, 6] == goal).sum())})
        self.assertEqual(matching.slices_met("P", items, rows),
                         RECORD["U"]["axis_met_by_best_fixed_slice_per_lemma"])
        self.assertAlmostEqual(float(matching.lemmas_named("P", items, rows)) / len(items),
                               RECORD["U"]["lemma_named_by_coefficients"]["t^6"], places=3)


if __name__ == "__main__":
    unittest.main()
