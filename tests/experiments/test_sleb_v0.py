"""The committed SLEB v0 results are the ones the code computes. Slow: each test redoes a result."""

import json
import random
import unittest
from pathlib import Path

from ananta.domains import sos
from ananta.rls.statement import statement
from ananta.sleb import control, scored

RESULTS = Path(__file__).parents[2] / "experiments" / "sleb_v0"


class BlindControl(unittest.TestCase):
    def test_the_committed_control_is_the_one_the_code_computes(self):
        affine = scored.validation_items()["A.affine"]
        self.assertEqual(json.loads((RESULTS / "blind_control.json").read_text()),
                         control.table(affine))

    def test_the_largest_size_has_every_goal_with_its_chance(self):
        ranking = control.ranking(3, 2)
        self.assertEqual(len({goal for goal, _ in ranking}), 20_250)
        self.assertEqual(sum(chance for _, chance in ranking), 1)

    def test_the_generator_lands_in_the_largest_size_s_likeliest_goals_as_expected(self):
        ranking = control.ranking(3, 2)
        likeliest = {goal for goal, _ in ranking[:64]}
        rng = random.Random(1)
        goals = []
        while len(goals) < 3_000:
            knobs = {"base": rng.choice(sos.TRAIN_FORMS), "vars": 3, "height": 2, "support": 2}
            try:
                record, _, _ = sos.build("A.affine", rng, knobs)
            except sos.Reject:
                continue
            goals.append(control.key(statement(record).target))
        self.assertLessEqual(set(goals), {goal for goal, _ in ranking})
        self.assertAlmostEqual(sum(goal in likeliest for goal in goals) / len(goals),
                               float(sum(chance for _, chance in ranking[:64])), delta=0.008)


if __name__ == "__main__":
    unittest.main()
