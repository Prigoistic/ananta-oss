"""The goal-blind control: every goal's exact chance, and what guessing the likeliest solves."""

import json
import random
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from ananta.domains import sos
from ananta.domains.algebra import problem
from ananta.rls.statement import statement
from ananta.sleb import control, scored

COMMITTED = Path(__file__).parents[2] / "experiments" / "sleb_v0" / "blind_control.json"
GATED = ("vars 2, height 2", "vars 3, height 2")


def drawn(arity, height, count, seed):
    """Goals of `count` A.affine items of one size, drawn as the benchmark generator draws."""
    rng = random.Random(seed)
    goals = []
    while len(goals) < count:
        knobs = {"base": rng.choice(sos.TRAIN_FORMS), "vars": arity, "height": height,
                 "support": 2}
        try:
            record, _, _ = sos.build("A.affine", rng, knobs)
        except sos.Reject:
            continue
        goals.append(control.key(statement(record).target))
    return goals


def stating(goal, arity, height):
    """A held-in A.affine item, as far as the control reads one, that states `goal`."""
    names = [f"x{i}" for i in range(arity)]
    return SimpleNamespace(family="A.affine", knobs={"vars": arity, "height": height},
                           problem=problem(names, dict(goal)))


def ranked(arity, height, places):
    return [stating(control.ranking(arity, height)[place][0], arity, height) for place in places]


class Ranking(unittest.TestCase):
    def test_the_held_in_sizes_are_the_generator_s_train_knobs(self):
        self.assertEqual(control.GROUPS, ((2, 1), (2, 2), (3, 1), (3, 2)))

    def test_every_goal_of_a_size_has_its_chance_likeliest_first(self):
        for arity, height, goals in ((2, 1, 27), (2, 2, 1_950), (3, 1, 405)):
            with self.subTest(arity=arity, height=height):
                ranking = control.ranking(arity, height)
                chances = [chance for _, chance in ranking]
                self.assertEqual(len({goal for goal, _ in ranking}), goals)
                self.assertEqual(len(ranking), goals)
                self.assertEqual(sum(chances), 1)
                self.assertEqual(chances, sorted(chances, reverse=True))

    def test_the_generator_draws_each_small_goal_as_often_as_its_chance_says(self):
        chance = dict(control.ranking(2, 1))
        count = 2_000
        seen = Counter(drawn(2, 1, count, seed=0))
        self.assertLessEqual(set(seen), set(chance))
        misfit = sum((seen[goal] - count * share) ** 2 / (count * share)
                     for goal, share in chance.items())
        self.assertLess(misfit, 60, "chi-square on 26 degrees of freedom: 60 is 1 in 5,000")

    def test_the_generator_lands_in_the_likeliest_goals_as_often_as_expected(self):
        ranking = control.ranking(2, 2)
        likeliest = {goal for goal, _ in ranking[:64]}
        expected = float(sum(chance for _, chance in ranking[:64]))
        goals = drawn(2, 2, 2_000, seed=1)
        self.assertLessEqual(set(goals), {goal for goal, _ in ranking})
        self.assertAlmostEqual(sum(goal in likeliest for goal in goals) / len(goals), expected,
                               delta=0.02)


class Table(unittest.TestCase):
    def test_guessing_solves_an_item_when_its_goal_ranks_within_the_budget(self):
        places = (0, 3, 4, 15, 16, 63, 64)
        table = control.table(ranked(2, 2, places) + ranked(3, 1, places))
        within = {"1": 1, "4": 2, "16": 4, "64": 6}
        self.assertEqual(set(table["groups"]), {"vars 2, height 2", "vars 3, height 1"})
        for group in table["groups"].values():
            self.assertEqual((group["items"], group["solved"]), (7, within))
        self.assertEqual((table["gate"]["items"], table["gate"]["solved"]), (7, within))
        for budget, rate in table["groups"]["vars 2, height 2"]["expected_rate"].items():
            self.assertAlmostEqual(table["gate"]["expected_rate"][budget], rate, places=12)

    def test_a_size_with_fewer_goals_than_the_budget_is_guessed_whole(self):
        table = control.table(ranked(2, 1, range(27)))
        group = table["groups"]["vars 2, height 1"]
        self.assertEqual((group["goals"], group["items"], group["solved"]["64"]), (27, 27, 27))
        self.assertEqual(group["expected_rate"]["64"], 1.0)
        self.assertEqual((table["gate"]["items"], table["gate"]["expected_rate"]), (0, {}))

    def test_the_expected_rate_is_the_chance_of_the_goals_within_the_budget(self):
        ranking = control.ranking(2, 2)
        table = control.table(ranked(2, 2, (9, 9, 9, 500)))
        rates = table["groups"]["vars 2, height 2"]["expected_rate"]
        self.assertEqual(rates, {str(budget): float(sum(chance for _, chance in ranking[:budget]))
                                 for budget in (1, 4, 16, 64)})
        self.assertEqual(table["gate"]["threshold"], 0.10)
        self.assertAlmostEqual(table["gate"]["chance_of_passing"],
                               control.tail([rates["64"]] * 4, 0.4), places=12)

    def test_the_committed_gate_follows_from_its_two_sizes(self):
        table = json.loads(COMMITTED.read_text())
        sizes = [table["groups"][name] for name in GATED]
        gate = table["gate"]
        self.assertEqual(gate["items"], sum(size["items"] for size in sizes))
        for budget in map(str, scored.BUDGETS):
            self.assertEqual(gate["solved"][budget], sum(size["solved"][budget] for size in sizes))
            self.assertAlmostEqual(
                gate["expected_rate"][budget],
                sum(size["items"] * size["expected_rate"][budget] for size in sizes)
                / gate["items"], places=12)
        chances = [size["expected_rate"]["64"] for size in sizes for _ in range(size["items"])]
        self.assertAlmostEqual(gate["chance_of_passing"],
                               control.tail(chances, scored.THRESHOLD * gate["items"]), places=12)
        self.assertEqual(gate["threshold"], scored.THRESHOLD)


class Tail(unittest.TestCase):
    def test_the_tail_is_the_chance_of_more_successes_than_asked(self):
        self.assertEqual(control.tail([0.5, 0.5], 1), 0.25)
        self.assertEqual(control.tail([0.5, 0.5], 0.5), 0.75)
        self.assertEqual(control.tail([0.5, 0.5], 2), 0.0)
        self.assertEqual(control.tail([1.0, 1.0, 1.0], 2), 1.0)
        self.assertAlmostEqual(control.tail([0.1, 0.2, 0.3], 0), 1 - 0.9 * 0.8 * 0.7, places=12)
        self.assertAlmostEqual(control.tail([0.1, 0.2, 0.3], 2), 0.1 * 0.2 * 0.3, places=12)


if __name__ == "__main__":
    unittest.main()
