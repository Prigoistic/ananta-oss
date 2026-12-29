"""The choice probe's attacks prove what its record says they prove, and its goals are the ones
it describes."""

import json
import random
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from ananta.baselines import BASELINES, Budget, attempt
from ananta.domains.algebra import add, const, problem
from ananta.rls.polynomial import MAX_TERMS
from ananta.rls.statement import digest
from experiments.rls_hard import choice_probe as probe

RECORD = Path(__file__).parents[2] / "experiments" / "rls_hard" / "choice_probe.json"
FIRST_DRAWS = {
    "one image": "fcad23d1ddffd5b4",
    "dense sum, 4 variables": "95e20b2c827c1b56",
    "dense sum, 6 variables": "7ed2076bca1d24bb",
    "cofactor": "79e94e5e5f83947b",
    "27 fractions": "1db9bb5ad52a1c71",
    "27 fractions, cofactor": "abc6e3cc12781730",
    "93 fractions, cofactor": "98ef7b4b70679805",
    "93 fractions, cofactor, 3 squares": "3e2de4dd35d097b9",
}


def attacked(baseline, poly):
    names = probe.names(len(next(iter(poly))))
    return attempt(BASELINES[baseline], problem(names, poly), Budget(60))


class ChoiceProbe(unittest.TestCase):
    def test_the_record_covers_every_goal_of_every_family(self):
        families = json.loads(RECORD.read_text())["families"]
        self.assertEqual({name: f.items for name, f in probe.FAMILIES.items()},
                         {name: row["goals"] for name, row in families.items()})
        for name, row in families.items():
            for attack in probe.FAMILIES[name].attacks:
                self.assertLessEqual(row[attack]["solved"], row["goals"])

    def test_every_family_still_draws_the_goals_of_the_record(self):
        draws = {}
        for name, family in probe.FAMILIES.items():
            poly, _ = probe.drawn(random.Random(f"choice_probe:{name}:0:0"), family)
            draws[name] = digest(problem(probe.names(family.arity), poly))[:16]
        self.assertEqual(draws, FIRST_DRAWS)

    def test_a_run_tells_the_attacks_from_the_earlier_baselines(self):
        """`plane` and `outliers` prove this goal in less time than each earlier baseline gets."""
        with mock.patch.object(probe, "EARLIER_CAP", 0.3):
            row = probe.run("cofactor", 0)
        self.assertEqual({attack: row[attack][0] for attack in probe.FAMILIES["cofactor"].attacks},
                         {"table": True, "earlier": False, "told": True})

    def test_columns_prices_again_after_the_first_images_fail(self):
        """The right image is not among the six that the first dual scores lowest."""
        poly, _ = probe.goal("one image", 3)
        goal = problem(probe.names(3), poly)
        self.assertEqual(attempt(BASELINES["columns"], goal, Budget(30)).verdict, "PROVED")

    def test_images_below_the_goal_prove_a_sum_of_two(self):
        poly, _ = probe.goal("dense sum, 4 variables", 0)
        self.assertEqual(attacked("below", poly).verdict, "PROVED")

    def test_the_plane_of_the_factor_gives_away_one_square_and_not_three(self):
        poly, _ = probe.goal("93 fractions, cofactor", 0)
        self.assertEqual(attacked("plane", poly).verdict, "PROVED")
        poly, _ = probe.goal("93 fractions, cofactor, 3 squares", 0)
        self.assertEqual(attacked("plane", poly).note, "gave up")

    def test_slices_with_outliers_prove_a_goal_with_three_squares(self):
        poly, _ = probe.goal("93 fractions, cofactor, 3 squares", 0)
        self.assertEqual(attacked("outliers", poly).verdict, "PROVED")

    def test_the_right_maps_prove_a_goal_and_wrong_ones_do_not(self):
        poly, [(name, maps, factor)] = probe.goal("93 fractions, cofactor", 0)
        self.assertIsNotNone(probe.told(poly, 3, (name, maps, factor), Budget(60)))
        moved = (add(maps[0], const(1, 3)), maps[1])
        self.assertIsNone(probe.told(poly, 3, (name, moved, factor), Budget(60)))

    def test_a_goal_past_the_kernel_is_solved_by_an_exact_identity_alone(self):
        poly, _ = probe.drawn(random.Random(0), probe.FAMILIES["dense sum, 6 variables"])
        self.assertGreater(len(poly), MAX_TERMS)
        self.assertIsNone(attacked("below", poly).evidence)
        self.assertTrue(probe.past_the_kernel(poly, Budget(60)))
        lower = add(poly, const(Fraction(-1, 10**15), 6))
        self.assertFalse(probe.past_the_kernel(lower, Budget(60)))


if __name__ == "__main__":
    unittest.main()
