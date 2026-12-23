"""Round 0: batching, the learning-rate schedule, solve-rate tables, resuming, and one tiny run."""

import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from ananta.domains import sos
from ananta.rls.statement import statement
from ananta.sleb import data, imitation, rollout
from ananta.sleb.actions import replay
from ananta.sleb.library import standard
from ananta.sleb.model import Config
from ananta.sleb.round0 import (
    Settings,
    Trainer,
    batches,
    evaluation_keys,
    gated,
    rate,
    rates,
    run,
    search,
    validation_items,
    wilson,
)

TINY = Settings(config=Config(width=32, layers=1, heads=2), tokens=60_000, batch_tokens=4_096,
                chunk_items=16, warmup_steps=5, budget=4, validation_seeds=(2000,),
                validation_per_family=8, validate_every=30_000, gate_items_during=2,
                other_items_at_end=1, checkpoint_every=20_000)


def of_length(length):
    return SimpleNamespace(tokens=("0",) * length)


class Batches(unittest.TestCase):
    def test_every_example_lands_in_one_batch_within_the_padded_limit(self):
        rng = random.Random(0)
        examples = [of_length(rng.randint(40, 900)) for _ in range(200)]
        groups = batches(examples, 2_000, random.Random(1))
        self.assertEqual(sorted(map(id, examples)), sorted(id(e) for g in groups for e in g))
        for group in groups:
            self.assertLessEqual(len(group) * max(len(e.tokens) for e in group), 2_000)
        self.assertGreater(max(map(len, groups)), 8)

    def test_an_example_over_the_limit_is_a_batch_of_its_own(self):
        groups = batches([of_length(50), of_length(5_000), of_length(60)], 2_000, random.Random(0))
        self.assertIn([5_000], [[len(e.tokens) for e in group] for group in groups])

    def test_batch_order_follows_the_generator(self):
        examples = [of_length(length) for length in range(100, 1_100, 10)]
        first = batches(examples, 2_000, random.Random(3))
        self.assertEqual(first, batches(examples, 2_000, random.Random(3)))
        self.assertNotEqual(first, batches(examples, 2_000, random.Random(4)))


class Schedule(unittest.TestCase):
    def test_the_rate_warms_up_over_steps_then_decays_over_the_token_budget(self):
        settings = replace(TINY, warmup_steps=10, tokens=1_000)
        self.assertAlmostEqual(rate(settings, 0, 0), settings.learning_rate / 10)
        self.assertAlmostEqual(rate(settings, 9, 0), settings.learning_rate)
        halfway = (settings.learning_rate + settings.final_rate) / 2
        self.assertAlmostEqual(rate(settings, 50, 500), halfway)
        self.assertAlmostEqual(rate(settings, 99, 1_000), settings.final_rate)
        self.assertAlmostEqual(rate(settings, 99, 5_000), settings.final_rate)


class Gate(unittest.TestCase):
    def test_the_stop_rule_reads_only_height_two_affine_items(self):
        chosen = [item for item in sos.generate(0, 8, data.FAMILIES) if gated(item)]
        self.assertTrue(chosen)
        self.assertEqual({(item.family, item.knobs["height"]) for item in chosen},
                         {("A.affine", 2)})


class Rates(unittest.TestCase):
    def test_a_solve_counts_at_every_budget_that_covers_its_checks(self):
        rows = [{"solved": True, "checks": 1}, {"solved": True, "checks": 5},
                {"solved": True, "checks": 64}, {"solved": False, "checks": 64}]
        table = rates(rows, 64)
        self.assertEqual([table[b]["solved"] for b in ("1", "4", "16", "64")], [1, 1, 2, 3])
        self.assertEqual(table["64"]["rate"], 0.75)
        self.assertEqual(list(rates(rows, 4)), ["1", "4"])

    def test_the_interval_is_wilsons(self):
        low, high = wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=4)
        self.assertAlmostEqual(high, 0.7634, places=4)
        self.assertEqual(wilson(0, 20)[0], 0.0)
        self.assertEqual(wilson(20, 20)[1], 1.0)
        self.assertAlmostEqual(wilson(0, 20)[1], 0.1611, places=4)


class Separation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluation = evaluation_keys()

    def test_evaluation_problems_cover_every_family_and_seed(self):
        for seed in (0, 1, 2):
            for item in sos.generate(seed, 8):
                self.assertIn(data.problem_key(item.problem), self.evaluation)

    def test_validation_items_are_held_in_distinct_and_unseen_by_the_evaluation(self):
        validation = validation_items(TINY, self.evaluation)
        self.assertEqual(set(validation), set(data.FAMILIES))
        self.assertTrue(any(gated(item) for item in validation["A.affine"]))
        items = [item for family in validation.values() for item in family]
        self.assertEqual(sos.split(items)["train"], items)
        keys = [data.problem_key(item.problem) for item in items]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse(self.evaluation & set(keys))
        self.assertTrue(self.evaluation & {data.problem_key(item.problem) for item in
                                           sos.generate(2000, 8, ["A.proj"])},
                        "no fresh item states an evaluation problem, so this test shows nothing")

    def test_a_run_never_trains_on_a_scored_problem(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
                data, "chunk", side_effect=data.chunk) as chunk:
            run(replace(TINY, tokens=1_000), Path(folder), "cpu")
        validation = validation_items(TINY, self.evaluation)
        scored = self.evaluation | {data.problem_key(item.problem)
                                    for items in validation.values() for item in items}
        for call in chunk.call_args_list:
            self.assertEqual(call.args[3], scored)


class Resume(unittest.TestCase):
    def test_a_resumed_run_equals_an_uninterrupted_one(self):
        chunks = [data.chunk(0, index, 8) for index in range(3)]
        whole = Trainer(TINY, "cpu")
        for examples in chunks:
            whole.train(examples)
        first = Trainer(TINY, "cpu")
        first.train(chunks[0])
        with tempfile.TemporaryDirectory() as folder:
            first.save(Path(folder) / "checkpoint.pt")
            resumed = Trainer(TINY, "cpu")
            resumed.load(Path(folder) / "checkpoint.pt")
        for examples in chunks[1:]:
            resumed.train(examples)
        self.assertEqual((resumed.step, resumed.tokens, resumed.chunk),
                         (whole.step, whole.tokens, whole.chunk))
        self.assertEqual([entry["loss"] for entry in resumed.curve],
                         [entry["loss"] for entry in whole.curve])
        for name, weights in whole.model.state_dict().items():
            self.assertTrue(torch.equal(weights, resumed.model.state_dict()[name]), name)

    def test_a_checkpoint_from_other_settings_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            Trainer(TINY, "cpu").save(path)
            with self.assertRaisesRegex(ValueError, "other settings"):
                Trainer(replace(TINY, tokens=TINY.tokens + 1), "cpu").load(path)

    def test_a_diverged_loss_stops_the_run(self):
        trainer = Trainer(TINY, "cpu")
        with torch.no_grad():
            next(trainer.model.parameters()).fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError, "loss is nan at step 0"):
            trainer.train(data.chunk(0, 0, 4))

    def test_training_stops_inside_a_chunk_once_the_budget_is_spent(self):
        trainer = Trainer(replace(TINY, tokens=3_000), "cpu")
        examples = data.chunk(0, 0, 8)
        trainer.train(examples)
        self.assertTrue(trainer.done)
        self.assertLess(trainer.tokens, sum(len(example.tokens) for example in examples))


class Scoring(unittest.TestCase):
    def test_a_path_that_proves_another_problem_is_refused(self):
        library = standard()
        one, other = sos.generate(0, 8, ["A.affine"])[:2]
        claim = statement(one.problem)
        path = imitation.path(one.evidence["tree"], len(claim.variables), library)
        proved = rollout.Attempt(steps=tuple(replay(claim, path, library)), checks=1, samples=2,
                                 tokens=20, codes={"closed": 1})
        trainer = Trainer(TINY, "cpu")
        with mock.patch.object(rollout, "solve", return_value=proved):
            row, = search(trainer.model, [one], TINY, seed=0)
            self.assertEqual((row["solved"], row["checks"], row["samples"], row["sampled_tokens"]),
                             (True, 1, 2, 20))
            with self.assertRaisesRegex(RuntimeError, "refused"):
                search(trainer.model, [other], TINY, seed=0)


class TinyRun(unittest.TestCase):
    def test_a_run_trains_validates_resumes_and_reads_the_stop_rule(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            record = run(TINY, out, "cpu")
            again = run(TINY, out, "cpu")
            lines = (out / "progress.jsonl").read_text().splitlines()
            progress = [json.loads(line) for line in lines]
        self.assertGreaterEqual(record["tokens"], TINY.tokens)
        self.assertLess(record["curve"][-1]["loss"], record["curve"][0]["loss"])
        self.assertEqual(len(record["validations"]), TINY.tokens // TINY.validate_every)
        self.assertEqual(set(record["final"]), set(data.FAMILIES))
        rule = record["stop_rule"]
        sizes = record["final"]["A.affine"]["by_size"]
        gate = [table[str(TINY.budget)] for name, table in sizes.items() if "height 2" in name]
        self.assertEqual((rule["solved"], rule["of"]),
                         (sum(g["solved"] for g in gate), sum(g["of"] for g in gate)))
        self.assertEqual(rule["passes"], rule["rate"] > rule["threshold"])
        self.assertEqual((again["tokens"], again["steps"], again["final"], again["searches"]),
                         (record["tokens"], record["steps"], record["final"], record["searches"]))
        self.assertEqual(sum("loss" in entry for entry in progress), record["chunks"])
        last = [row for row in record["searches"] if row["final"]]
        self.assertEqual({row["trained_tokens"] for row in last}, {record["tokens"]})
        self.assertEqual(len({row["id"] for row in last}), len(last))
        self.assertEqual(sum(row["gated"] for row in last), rule["of"])
        self.assertEqual(sum(row["gated"] and row["solved"] for row in last), rule["solved"])
        during = [row for row in record["searches"] if not row["final"]]
        self.assertEqual(len(during), len(record["validations"]) * TINY.gate_items_during)
        self.assertTrue(all(row["gated"] for row in during))
        for name, family in record["final"].items():
            self.assertEqual(family["checks"],
                             sum(n for code, n in family["codes"].items() if code != "overflow"))
            mine = [row for row in last if row["family"] == name]
            self.assertEqual((family["samples"], family["sampled_tokens"]),
                             (sum(row["samples"] for row in mine),
                              sum(row["sampled_tokens"] for row in mine)))
            self.assertGreaterEqual(family["sampled_tokens"], family["samples"])


if __name__ == "__main__":
    unittest.main()
