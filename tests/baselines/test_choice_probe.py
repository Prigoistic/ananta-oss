"""The choice probe's attacks prove what its record says they prove, and its goals are the ones
it describes."""

import json
import unittest
from pathlib import Path

from ananta.baselines import Budget
from ananta.baselines.core import OutOfBudget
from ananta.domains.algebra import add, compose, const, linear
from experiments.rls_hard import choice_probe as probe

RECORD = Path(__file__).parents[2] / "experiments" / "rls_hard" / "choice_probe.json"


class ChoiceProbe(unittest.TestCase):
    def test_the_record_covers_every_goal_of_every_family(self):
        families = json.loads(RECORD.read_text())["families"]
        self.assertEqual({name: f.items for name, f in probe.FAMILIES.items()},
                         {name: row["goals"] for name, row in families.items()})
        for name, row in families.items():
            for attack in probe.FAMILIES[name].attacks:
                self.assertLessEqual(row[attack]["solved"], row["goals"])

    def test_columns_prove_a_goal_with_a_cofactor(self):
        poly, _ = probe.goal("cofactor", 0)
        self.assertTrue(probe.by_columns(poly, 3, Budget(60), probe.table_price))

    def test_images_below_the_goal_prove_a_sum_of_two(self):
        poly, _ = probe.goal("dense sum, 4 variables", 0)
        self.assertTrue(probe.below(poly, 4, Budget(60), probe.INTEGERS[2], 2))

    def test_the_plane_of_the_factor_gives_away_one_square_and_not_three(self):
        poly, _ = probe.goal("93 fractions, cofactor", 0)
        self.assertTrue(probe.plane(poly, 3, Budget(60)))
        poly, _ = probe.goal("93 fractions, cofactor, 3 squares", 0)
        self.assertFalse(probe.plane(poly, 3, Budget(60)))

    def test_slices_with_outliers_prove_a_goal_with_three_squares(self):
        poly, _ = probe.goal("93 fractions, cofactor, 3 squares", 0)
        self.assertTrue(probe.outliers(poly, 3, Budget(60), probe.FRACTIONS[12]))

    def test_the_right_maps_prove_a_goal_and_wrong_ones_do_not(self):
        poly, [(name, maps, _)] = probe.goal("93 fractions, cofactor", 0)
        master = probe.Master(poly, 3)
        self.assertTrue(probe.finish(poly, master, name, maps, Budget(60)))
        moved = (add(maps[0], const(1, 3)), maps[1])
        self.assertFalse(probe.finish(poly, master, name, moved, Budget(60)))

    def test_a_goal_beyond_its_terms_is_not_proved(self):
        maps = (linear([1, 0, 0, 0], 3), linear([0, 1, 0, 0], 3))
        image = compose(probe.FORMS["motzkin"], list(maps), 3)
        low = add(image, const(-1, 3))
        self.assertTrue(probe.proves(image, 3, [("motzkin", maps, None)], Budget(60)))
        self.assertFalse(probe.proves(low, 3, [("motzkin", maps, None)], Budget(60)))

    def test_too_many_maps_to_list_end_the_search(self):
        poly, _ = probe.goal("93 fractions, cofactor", 0)
        with self.assertRaises(OutOfBudget):
            probe.below(poly, 3, Budget(60), probe.FRACTIONS[12], 1)


if __name__ == "__main__":
    unittest.main()
