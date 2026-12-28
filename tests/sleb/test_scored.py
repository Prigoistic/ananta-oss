"""The scored problems: the benchmark's, the held-in validation items and the gate among them, the
items of new lemmas, and the interval that compares two arms on them."""

import itertools
import math
import unittest
from collections import Counter
from fractions import Fraction
from unittest import mock

from ananta.domains import sos
from ananta.domains.algebra import const, lemma_node, problem, var
from ananta.rls import standing
from ananta.rls.ontology import Source, Store
from ananta.rls.statement import statement
from ananta.sleb import data, imitation, scored, synthetic
from ananta.sleb.actions import replay
from ananta.sleb.library import Library, standard
from ananta.sleb.steps import Walk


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
        new = {data.problem_key(item.problem) for _, drawn in scored.draw() for item in drawn}
        others = frozenset().union(*map(scored.goals, items))
        self.assertEqual(len(new), 144)
        self.assertEqual(withheld, others | new)
        self.assertGreater(len(others), len({data.problem_key(item.problem) for item in items}))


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


class Accepting:
    """Stands for Lean, which admits set N's lemmas in experiments/sleb_v1/admit.py."""

    version = "none"

    def __call__(self, request):
        return True


def closes(item, library):
    """Whether the item's own certificate, filled one variable at a time, closes its goal."""
    claim = statement(item.problem)
    walk = Walk(claim, library)
    outcome = None
    for step in imitation.steps(item.evidence["tree"], len(claim.variables), library, walk.order):
        outcome = walk.take(outcome, step)
    return outcome.closed


class Known(unittest.TestCase):
    def test_k_is_the_gate_with_every_standing_lemma(self):
        validation = scored.validation_items((2000,), 80)
        known = scored.known(validation)
        self.assertEqual([item for item, _ in known],
                         [item for item in validation["A.affine"] if scored.gated(item)])
        self.assertTrue(known)
        for item, library in known:
            self.assertEqual(library, standard())
            self.assertTrue(closes(item, library), item.id)


class New(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drawn = scored.draw()
        cls.bases = [base for base, _ in cls.drawn]
        cls.items = [item for _, items in cls.drawn for item in items]
        store = Store(replay=Accepting())
        for base in (*sos.BASES.values(), *cls.bases):
            for lemma in (base.multiplied, base.affine):
                store.prove(lemma.statement, lemma.proof, source=Source.GENERATOR, round=0)
        cls.view = store.view()

    def test_each_of_eight_lemmas_has_nine_items_of_each_gate_size(self):
        self.assertEqual(len(self.drawn), 8)
        for base, items in self.drawn:
            self.assertEqual(Counter((item.knobs["vars"], item.knobs["height"]) for item in items),
                             {(2, 2): 9, (3, 2): 9})
            for item in items:
                self.assertTrue(scored.gated(item))
                self.assertEqual(item.evidence["tree"]["id"], base.affine.id)
                self.assertTrue(sos.verify(item))

    def test_the_lemmas_differ_from_each_other_and_from_every_named_form(self):
        keys = {data.goal_key(base.form) for base in self.bases}
        self.assertEqual(len(keys), 8)
        self.assertFalse(keys & {data.goal_key(form) for form in sos.FORMS.values()})

    def test_no_two_items_state_one_problem(self):
        self.assertEqual(len({data.problem_key(item.problem) for item in self.items}), 144)

    def test_a_lemma_or_an_item_that_is_drawn_again_is_passed_over(self):
        def stuttering(function):
            """`function`, that gives everything it gives a second time."""
            again = []

            def stutter(*args):
                if not again:
                    again.append(function(*args))
                    return again[0]
                return again.pop()
            return stutter

        with (mock.patch.object(synthetic, "base", stuttering(synthetic.base)),
              mock.patch.object(sos, "build", stuttering(sos.build))):
            self.assertEqual(scored.draw(), self.drawn)

    def test_one_seed_draws_one_set_and_another_seed_another(self):
        self.assertEqual(scored.draw(scored.NEW_SEED), self.drawn)
        other = scored.draw(-1)
        self.assertFalse({data.goal_key(base.form) for base, _ in other}
                         & {data.goal_key(base.form) for base in self.bases})

    def test_an_item_sees_motzkin_choi_lam_and_its_own_lemma_and_closes_with_them(self):
        new = scored.new(self.view)
        self.assertEqual([item for item, _ in new], self.items)
        owner = {item.id: base for base, items in self.drawn for item in items}
        for item, library in new:
            pairs = (sos.BASES["motzkin"], sos.BASES["choilam"], owner[item.id])
            self.assertEqual([entry.id for entry in library.entries],
                             [lemma.id for pair in pairs
                              for lemma in (pair.multiplied, pair.affine)])
            self.assertTrue(closes(item, library), item.id)

    def test_a_view_without_the_new_lemmas_gives_no_set(self):
        with self.assertRaises(KeyError):
            scored.new(standing.view())

    def test_the_ban_covers_a_new_form_however_its_variables_are_named_and_signed(self):
        banned = scored.banned()
        self.assertEqual(len(banned), 8)
        for base in self.bases:
            for order in itertools.permutations(range(3)):
                for signs in itertools.product((1, -1), repeat=3):
                    turned = {tuple(power[i] for i in order):
                              value * math.prod(s ** e for s, e in zip(signs, power, strict=True))
                              for power, value in base.form.items()}
                    self.assertIn(data.goal_key(turned), banned)
        self.assertFalse(banned & {data.goal_key(form) for form in sos.FORMS.values()})


class Rules(unittest.TestCase):
    def test_the_rules_ask_for_half_of_k_and_a_quarter_of_n_at_eight_checks(self):
        self.assertEqual(scored.RULE_BUDGET, 8)
        self.assertEqual(scored.KNOWN_PASS, math.ceil(0.50 * 145))
        self.assertEqual(scored.NEW_PASS, math.ceil(0.25 * 144))


def arm(solved, items=40):
    """One run's outcome on `items` items of which it solved those with these numbers."""
    return {f"item{number:02}": number in solved for number in range(items)}


class Gain(unittest.TestCase):
    """Resampling 40 items of which 4 gain draws a Binomial(40, 1/10) total. Its 2.5% and 97.5%
    points are 1 and 8, each more than seven standard errors inside its step."""

    def test_the_interval_is_the_binomial_s_when_one_arm_solves_nothing(self):
        self.assertEqual(scored.gain([arm({3, 9, 20, 31})], [arm(())]), (1 / 40, 8 / 40))

    def test_only_the_items_where_the_arms_differ_count(self):
        both = set(range(20, 40))
        self.assertEqual(scored.gain([arm(both | {1, 2, 3, 4})], [arm(both)]), (1 / 40, 8 / 40))

    def test_the_seeds_of_an_item_are_resampled_together(self):
        typed, hidden = arm({3, 9, 20, 31}), arm(())
        self.assertEqual(scored.gain([typed] * 3, [hidden] * 3), scored.gain([typed], [hidden]))

    def test_a_seed_s_runs_are_averaged(self):
        """T gains the same four items in one seed of two, so half as much."""
        self.assertEqual(scored.gain([arm({3, 9, 20, 31}), arm(())], [arm(())] * 2),
                         (1 / 80, 8 / 80))

    def test_arms_that_solve_the_same_items_differ_by_nothing(self):
        self.assertEqual(scored.gain([arm({1, 2})] * 2, [arm({1, 2})] * 2), (0, 0))

    def test_an_arm_that_solves_everything_the_other_misses_gains_one(self):
        self.assertEqual(scored.gain([arm(range(40))], [arm(())]), (1, 1))

    def test_exchanging_the_arms_mirrors_the_interval(self):
        typed, hidden = [arm(range(12)), arm(range(5, 20))], [arm(range(8)), arm(range(12, 30))]
        low, high = scored.gain(typed, hidden)
        self.assertLess(low, high)
        self.assertEqual(scored.gain(hidden, typed), (-high, -low))

    def test_the_same_outcomes_give_the_same_interval_in_whatever_order_the_items_come(self):
        """Over 400 seeds the interval's ends are fine enough to show any other resampling."""
        typed, hidden = [arm(range(seed), 400) for seed in range(400)], [arm((), 400)] * 400
        interval = scored.gain(typed, hidden)
        self.assertEqual(scored.gain(typed, hidden), interval)
        self.assertEqual(scored.gain([dict(reversed(run.items())) for run in typed], hidden),
                         interval)

    def test_runs_that_do_not_pair_up_are_refused(self):
        with self.assertRaises(ValueError):
            scored.gain([arm({1})] * 2, [arm({1})])
        with self.assertRaises(ValueError):
            scored.gain([arm({1}, 40)], [arm({1}, 39)])
        with self.assertRaises(ValueError):
            scored.gain([arm({1}, 39)], [arm({1}, 40)])



class Solved(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [(item, standard()) for item in sos.generate(0, 3, ["A.affine"])]
        cls.proofs = {item.id: item.evidence["tree"] for item, _ in cls.cases}

    def test_a_proof_counts_only_when_the_kernel_proves_the_items_own_problem(self):
        first, second, third = self.proofs
        found = scored.solved(self.cases, self.proofs | {second: None})
        self.assertEqual(found, {first: True, second: False, third: True})
        with self.assertRaisesRegex(ValueError, "the kernel refuses"):
            scored.solved(self.cases, self.proofs | {second: self.proofs[first]})

    def test_a_run_must_score_every_item_and_no_other(self):
        first, *rest = self.proofs
        for proofs in ({i: self.proofs[i] for i in rest}, self.proofs | {"another": None}):
            with self.assertRaisesRegex(ValueError, "every item"):
                scored.solved(self.cases, proofs)

    def test_a_proof_may_cite_any_lemma_of_the_items_library_and_no_other(self):
        """(x0^2 - 1)^2 is Motzkin's affine form at (x0, 1), as its certificate says, and Choi-Lam's
        there too."""
        named = [sos.BASES[name] for name in sos.TRAIN_FORMS]
        motzkin, choilam = (lemma_node(base.affine.id, {"a": var(0, 1), "b": const(1, 1)})
                            for base in named)
        goal = problem(["x0"], {(4,): Fraction(1), (2,): Fraction(-2), (0,): Fraction(1)})
        lemmas = [named[0].multiplied.record(), named[0].affine.record()]
        item = sos.Item("A", "A.affine", {}, goal, {"lemmas": lemmas, "tree": motzkin}, {})
        for tree in (motzkin, choilam):
            self.assertEqual(scored.solved([(item, standard())], {item.id: tree}), {item.id: True})
        with self.assertRaisesRegex(ValueError, "the kernel refuses"):
            scored.solved([(item, Library.from_bases(named[:1]))], {item.id: choilam})


class Verdict(unittest.TestCase):
    @staticmethod
    def runs(*counts):
        """One run for each (solved of K, solved of N)."""
        return [{"K": {f"k{i}": i < known for i in range(145)},
                 "N": {f"n{i}": i < new for i in range(144)}} for known, new in counts]

    def test_each_mark_is_met_at_its_count_and_missed_one_below(self):
        for known, new in ((73, 36), (72, 36), (73, 35)):
            self.assertEqual(scored.verdict(self.runs((known, new)), []), {
                "G1": {"solved": known, "of": 145, "needs": 73, "passes": known == 73},
                "G2": {"solved": new, "of": 144, "needs": 36, "passes": new == 36}, "G3": None})

    def test_the_first_two_rules_read_seed_0_alone(self):
        record = scored.verdict(self.runs((72, 144), (145, 144), (145, 144)),
                                self.runs((0, 0), (0, 0), (0, 0)))
        self.assertFalse(record["G1"]["passes"])
        self.assertIsNone(record["G3"])

    def test_the_third_rule_is_not_read_before_three_seeds_or_once_another_rule_fails(self):
        wins = [(100, 60)] * 3
        for typed in (wins[:1], wins[:2], [(72, 60), *wins[1:]], [(100, 35), *wins[1:]]):
            with self.subTest(typed):
                record = scored.verdict(self.runs(*typed), self.runs(*[(60, 40)] * len(typed)))
                self.assertIsNone(record["G3"])

    def test_the_third_rule_needs_a_gain_over_the_items_and_in_every_seed(self):
        typed = self.runs((100, 60), (100, 60), (100, 60))
        for hidden, passes in ((((60, 40), (60, 40), (60, 40)), True),
                               (((60, 40), (60, 40), (100, 60)), False),
                               (((60, 40), (60, 40), (101, 60)), False),
                               (((99, 60), (99, 60), (99, 60)), False)):
            record = scored.verdict(typed, self.runs(*hidden))["G3"]
            with self.subTest(hidden):
                self.assertEqual(record["passes"], passes)
        self.assertEqual(record["more_solved_by_seed"], [1, 1, 1])
        self.assertEqual(record["interval"][0], 0)
        self.assertIsNone(scored.verdict(typed, self.runs((0, 0), (0, 0)))["G3"])


if __name__ == "__main__":
    unittest.main()
