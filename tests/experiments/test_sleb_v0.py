"""The committed SLEB v0 results are the ones the code computes. Slow: each test redoes a result."""

import json
import random
import unittest
from pathlib import Path

from ananta.domains import sos
from ananta.rls.statement import statement
from ananta.sleb import control, rollout, scored
from tests.experiments.registered import validation

RESULTS = Path(__file__).parents[2] / "experiments" / "sleb_v0"


class BlindControl(unittest.TestCase):
    def test_the_committed_control_is_the_one_the_code_computes(self):
        affine = validation()["A.affine"]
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


class Round0(unittest.TestCase):
    def test_the_committed_stop_rule_follows_from_the_committed_searches(self):
        record = json.loads((RESULTS / "s1_round0.json").read_text())
        rows = [json.loads(line) for line in
                (RESULTS / "s1_searches.jsonl").read_text().splitlines()]
        gate = {item.id for item in validation()["A.affine"] if scored.gated(item)}
        read = [row for row in rows if row["final"] and row["id"] in gate]
        self.assertEqual({row["id"] for row in read}, gate)
        self.assertEqual(len(read), len(gate))
        solved = {budget: sum(row["solved"] and rollout.within(budget, row["checks"], row["taken"])
                              for row in read) for budget in scored.BUDGETS}
        self.assertEqual(solved, {1: 0, 4: 0, 16: 1, 64: 6})
        rule = record["stop_rule"]
        self.assertEqual((rule["solved"], rule["of"], rule["threshold"], rule["passes"]),
                         (solved[64], len(gate), scored.THRESHOLD, False))


if __name__ == "__main__":
    unittest.main()
