"""The scored problems: the benchmark's, the held-in validation items, and the gate among them."""

import itertools
import unittest

from ananta.domains import sos
from ananta.rls.statement import statement
from ananta.sleb import data, imitation, scored
from ananta.sleb.actions import replay
from ananta.sleb.library import standard


class Evaluation(unittest.TestCase):
    def test_evaluation_problems_are_the_benchmark_s_in_every_family_and_seed(self):
        keys = scored.evaluation_keys()
        self.assertEqual(len(keys), 283)
        for seed in (0, 1, 2):
            for item in sos.generate(seed, 8, ["A.affine", "C.robinson_proj"]):
                self.assertIn(data.problem_key(item.problem), keys)


class Goals(unittest.TestCase):
    def test_a_one_step_item_has_its_problem_for_its_only_goal(self):
        item = sos.generate(0, 1, ["A.affine"])[0]
        self.assertEqual(scored.goals(item), {data.problem_key(item.problem)})

    def test_a_longer_item_also_has_what_each_step_but_the_last_leaves(self):
        library = standard()
        lengths = set()
        for item in sos.generate(0, 8, ["B.product", "A.proj", "B.sum"]):
            claim = statement(item.problem)
            path = imitation.path(item.evidence["tree"], len(claim.variables), library)
            left = [step.rest for step in replay(claim, path, library)]
            lengths.add(len(path))
            with self.subTest(item=item.id):
                self.assertFalse(left[-1])
                self.assertLessEqual({data.problem_key(item.problem),
                                      *map(data.goal_key, left[:-1])}, scored.goals(item))
                if item.family != "B.sum":
                    self.assertEqual(len(scored.goals(item)), len(path))
        self.assertEqual(lengths, {1, 2, 3})

    def test_a_sum_has_what_is_left_after_any_of_its_parts_in_any_order(self):
        library = standard()
        for item in sos.generate(0, 8, ["B.sum"]):
            claim = statement(item.problem)
            path = imitation.path(item.evidence["tree"], len(claim.variables), library)
            keys = {data.goal_key(claim.target)}
            for order in itertools.permutations(path):
                keys |= {data.goal_key(step.rest) for step in replay(claim, order, library)[:-1]}
            with self.subTest(item=item.id):
                self.assertEqual(scored.goals(item), keys)

    def test_an_item_the_action_language_does_not_reach_has_its_problem_only(self):
        item = next(item for item in scored.evaluation_items()
                    if item.family not in imitation.FAMILIES)
        self.assertEqual(scored.goals(item), {data.problem_key(item.problem)})

    def test_training_withholds_every_goal_of_every_scored_item(self):
        validation = scored.validation_items((2000,), 8)
        items = [*scored.evaluation_items(),
                 *(item for family in validation.values() for item in family)]
        withheld = scored.withheld(validation)
        self.assertEqual(withheld, frozenset().union(*map(scored.goals, items)))
        self.assertGreater(len(withheld), len({data.problem_key(item.problem) for item in items}))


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

    def test_half_of_all_goals_are_never_scored_so_that_training_can_show_them(self):
        drawn = sos.split(sos.generate(2000, 80, ["A.affine"]))["train"]
        keys = {data.problem_key(item.problem) for item in drawn}
        kept = {key for key in keys if scored.reserved(key)}
        self.assertGreater(len(keys), 20)
        self.assertTrue(0.25 < len(kept) / len(keys) < 0.75, (len(kept), len(keys)))
        validation = scored.validation_items((2000,), 80)
        for items in validation.values():
            for item in items:
                self.assertTrue(all(map(scored.reserved, scored.goals(item))), item.id)
        shown = {data.problem_key(item.problem) for item in validation["A.affine"]}
        self.assertEqual(shown, kept - scored.evaluation_keys())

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
