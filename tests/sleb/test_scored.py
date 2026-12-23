"""The scored problems: the benchmark's, the held-in validation items, and the gate among them."""

import unittest

from ananta.domains import sos
from ananta.sleb import data, scored


class Evaluation(unittest.TestCase):
    def test_evaluation_problems_are_the_benchmark_s_in_every_family_and_seed(self):
        keys = scored.evaluation_keys()
        self.assertEqual(len(keys), 300)
        for seed in (0, 1, 2):
            for item in sos.generate(seed, 8, ["A.affine", "C.robinson_proj"]):
                self.assertIn(data.problem_key(item.problem), keys)


class Validation(unittest.TestCase):
    def test_validation_items_are_held_in_and_state_no_evaluation_problem(self):
        validation = scored.validation_items((2000,), 8)
        self.assertEqual(set(validation), set(data.FAMILIES))
        for family, items in validation.items():
            self.assertTrue(items)
            self.assertEqual({item.family for item in items}, {family})
        items = [item for family in validation.values() for item in family]
        self.assertEqual(sos.split(items)["train"], items)
        fresh = {data.problem_key(item.problem) for item in sos.generate(2000, 8, ["A.proj"])}
        self.assertTrue(scored.evaluation_keys() & fresh,
                        "no fresh item states an evaluation problem, so this test shows nothing")
        self.assertFalse(scored.evaluation_keys()
                         & {data.problem_key(item.problem) for item in items})

    def test_a_problem_is_scored_once_however_often_the_seeds_draw_it(self):
        once = scored.validation_items((2000,), 8)
        self.assertEqual(scored.validation_items((2000, 2000), 8), once)
        keys = [data.problem_key(item.problem) for items in once.values() for item in items]
        self.assertEqual(len(keys), len(set(keys)))


class Gate(unittest.TestCase):
    def test_the_stop_rule_reads_only_height_two_affine_items(self):
        chosen = [item for item in sos.generate(0, 8, data.FAMILIES) if scored.gated(item)]
        self.assertTrue(chosen)
        self.assertEqual({(item.family, item.knobs["height"]) for item in chosen},
                         {("A.affine", 2)})

    def test_a_size_names_the_variables_and_the_height_an_item_has(self):
        self.assertEqual(scored.size({"base": "motzkin", "vars": 3, "height": 2, "support": 2}),
                         "vars 3, height 2")
        self.assertEqual(scored.size({"base": "motzkin", "height": 1}), "height 1")
        self.assertEqual(scored.size({"base": "choilam", "vars": 2}), "vars 2")


if __name__ == "__main__":
    unittest.main()
