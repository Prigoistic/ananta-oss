"""A run of the lemma matching plan: its answers, its record, and the command that writes it."""

import contextlib
import io
import itertools
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from unittest import mock

import torch

from ananta.sleb import data, matcher, matching, scored, tokens
from ananta.sleb.matcher import Settings, answers, ask, run
from ananta.sleb.model import Config, Model, collate, policy_loss
from experiments.matching import run as command
from experiments.matching import verdict

TINY = Settings(config=Config(width=32, layers=1, heads=2), seed=1, tokens=20_000,
                batch_tokens=2_048, chunk_items=12, warmup_steps=5, validate_every=1_000_000,
                checkpoint_every=6_000, first_reading=2)


@cache
def items():
    return [matching.draw(f"matcher:{number}", frozenset()) for number in range(8)]


def small(seed=0):
    torch.manual_seed(seed)
    return Model(TINY.config).eval()


def alone(model, state):
    """The likeliest answer, one question at a time and with no padding."""
    said, none = [], None
    while len(said) < matcher.ROOM and said[-1:] != ["[END]"]:
        row = [*state, *said]
        with torch.no_grad():
            hidden, _ = model(torch.tensor([[tokens.INDEX[token] for token in row]]),
                              torch.tensor([tokens.channel(row)]))
            logs = torch.log_softmax(model.policy(hidden[0, -1]), dim=-1)
        none = logs[tokens.INDEX["none"]].item() if none is None else none
        said.append(tokens.VOCAB[logs.argmax().item()])
    return said, none


class Answers(unittest.TestCase):
    def test_answers_side_by_side_are_those_of_each_question_alone(self):
        states = [matching.question(item.forms[:count], item.axis)
                  for item in items() for count in (1, 3)]
        for seed in range(3):
            model = small(seed)
            with mock.patch.object(matcher, "ASKED_AT_ONCE", 5):
                found = answers(model, states)
            for (said, none), state in zip(found, states, strict=True):
                slow, chance = alone(model, state)
                self.assertEqual(said, slow)
                self.assertAlmostEqual(none, chance, places=4)

    def test_answering_leaves_the_model_in_the_mode_it_found_it_in(self):
        model = small().train()
        answers(model, [matching.question(items()[0].forms, items()[0].axis)])
        self.assertTrue(model.training)

    def test_a_small_model_learns_66_questions_by_heart_and_scores_full_marks(self):
        """The rows, the loss, the answers and the scoring fit together in both arms."""
        learnt = [matching.draw(f"heart:{number}", frozenset()) for number in range(22)]
        turned = [replace(item, forms=tuple(item.forms[place] for place in order),
                          right=order.index(item.right))
                  for item in learnt for order in matching.orders()]
        for arm, taught in (("P", learnt), ("C", turned)):
            with self.subTest(arm):
                rows = [row for item in taught for row in matching.examples(arm, item)]
                self.assertEqual(len(rows), 66)
                torch.manual_seed(0)
                model = Model(Config(width=96, layers=2, heads=4))
                optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
                batch = collate(rows)
                for _ in range(400):
                    loss = policy_loss(model, batch)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if loss.item() < 0.003:
                        break
                said = ask(model, arm, "K", learnt)
                self.assertEqual(matching.slices_met(arm, learnt, said), len(learnt))
                self.assertEqual(matching.lemmas_named(arm, learnt, said), len(learnt))


class Asking(unittest.TestCase):
    def test_arm_p_records_the_exact_chance_of_none(self):
        """A rounded one would make ties."""
        with mock.patch.object(matcher, "answers", lambda model, asked: [
                (["[END]"], -1 / (place + 3)) for place in range(len(asked))]):
            rows = ask(None, "P", "K", items())
        self.assertEqual([row["none"] for row in rows], [-1 / (at + 3) for at in range(24)])

    def test_a_model_is_told_the_lemma_only_for_the_answer_called_given(self):
        for arm in matching.ARMS:
            shown = []

            def echo(model, asked, shown=shown):
                shown.append([list(state) for state in asked])
                return [(["[END]"], -1.0 - len(shown))] * len(asked)

            with mock.patch.object(matcher, "answers", echo):
                rows = ask(None, arm, "K", items())
            own, told = shown
            for place, (row, state, start) in enumerate(zip(rows, own, told, strict=True)):
                item, turn = items()[place // 3], place % 3
                order = matching.orders()[turn] if arm == "C" else (turn,)
                self.assertEqual(state, matching.question([item.forms[at] for at in order],
                                                          item.axis))
                slot = tokens.SLOTS[order.index(item.right) if arm == "C" else 0]
                self.assertEqual(start, [*state, "open", "use", slot])
                self.assertEqual(row, {"set": "K", "id": item.id, "turn": turn, "none": -2.0,
                                       "answer": "[END]", "given": f"open use {slot} [END]"})


class Run(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.sets = {"K": items()[:4], "U": items()[4:]}

    def test_a_run_records_its_readings_and_every_answer(self):
        banned = scored.banned()
        for arm in matching.ARMS:
            with self.subTest(arm):
                settings = replace(TINY, arm=arm)
                with mock.patch.object(matching, "chunk", side_effect=matching.chunk) as chunk:
                    record = run(settings, self.sets, self.out / arm, "cpu")
                drawn = [call.args for call in chunk.call_args_list][:record["chunks"]]
                self.assertEqual(drawn, [(arm, 1, index, 12, banned)
                                         for index in range(record["chunks"])])
                self.assertGreaterEqual(record["tokens"], TINY.tokens)
                self.assertEqual([entry["items"] for entry in record["validations"]], [24])
                self.assertEqual(json.loads(json.dumps(record["settings"])),
                                 json.loads(json.dumps(asdict(settings))))
                labels = [row["set"] for row in record["answers"]]
                self.assertEqual({label: labels.count(label) for label in labels}, {
                    "K": 12, "U": 12, "K, another axis": 12, "U, another axis": 12})

    def test_the_control_asks_with_another_axis_and_judges_on_the_items_own(self):
        """A policy that has learnt nothing at the first reading. At the end it knows K's slices
        by heart, whatever the axis, and reads U's."""
        asked, heart = [], {item.id: item.axis for item in self.sets["K"]}

        def learnt(model, arm, label, given):
            asked.append((label, given))
            rows = []
            for item, turn in itertools.product(given, range(3)):
                maps = matching.label(item.forms[turn], heart.get(item.id, item.axis))
                said = matching.answer(0, maps if len(asked) > len(self.sets) else None)
                rows.append({"set": label, "id": item.id, "turn": turn, "none": 0.0,
                             "answer": " ".join(said), "given": ""})
            return rows

        with mock.patch.object(matcher, "ask", learnt):
            record = run(TINY, self.sets, self.out, "cpu")
        readings = [reading["marks"] for reading in [*record["validations"], record]]
        self.assertEqual([(marks["M1"]["met"], marks["M2"]["met"], marks["M1"]["met_when_told"])
                          for marks in readings], [(0, 0, 0), (4, 4, 0)])
        self.assertEqual(dict(asked)["K, another axis"], matching.exchanged(self.sets["K"]))
        self.assertEqual(record["met_with_another_axis"], {"K": 4.0, "U": 0.0})

    def test_a_stopped_run_resumes_to_the_same_record(self):
        whole = run(TINY, self.sets, self.out / "whole", "cpu")
        real, calls = matching.chunk, []

        def dies(*given):
            calls.append(given)
            if len(calls) == 6:
                raise KeyboardInterrupt
            return real(*given)

        with mock.patch.object(matching, "chunk", dies), self.assertRaises(KeyboardInterrupt):
            run(TINY, self.sets, self.out / "cut", "cpu")
        again = run(TINY, self.sets, self.out / "cut", "cpu")
        for record in (whole, again):
            for clock in ("train_seconds", "data_wait_seconds", "tokens_per_second"):
                record.pop(clock)
            for entry in record["curve"]:
                entry.pop("tokens_per_second")
        self.assertEqual(whole, again)

    def test_the_command_refuses_a_run_that_the_plan_does_not_have(self):
        with (mock.patch.object(command, "run") as called,
              mock.patch("sys.argv", ["run", "--arm", "C", "--seed", "0", "--large", "--out", "x"]),
              contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
            command.main()
        called.assert_not_called()

    def test_the_stream_is_drawn_without_the_new_lemmas(self):
        with mock.patch.object(matching, "chunk", side_effect=RuntimeError("seen")) as chunk:
            with self.assertRaisesRegex(RuntimeError, "seen"):
                run(TINY, self.sets, self.out, "cpu")
        self.assertEqual(chunk.call_args_list[0].args, ("P", 1, 0, 12, scored.banned()))

    def test_the_command_writes_a_record_and_its_answers(self):
        for given, settings in (
                ("--arm C --seed 2", Settings(arm="C", seed=2)),
                ("--arm P --seed 0 --large --tokens 9", Settings(config=Config(), tokens=9))):
            record = {"tokens_per_second": 1.0, "marks": {"passes": False},
                      "answers": [{"id": "a"}]}
            with (self.subTest(given),
                  mock.patch.object(command, "run", return_value=record) as called,
                  mock.patch.object(matching, "sets", return_value=self.sets),
                  mock.patch("sys.argv", ["run", *given.split(), "--out", str(self.out)]),
                  contextlib.redirect_stdout(io.StringIO())):
                command.main()
                self.assertEqual(called.call_args.args[:3], (settings, self.sets, self.out))
                self.assertEqual((self.out / "answers.jsonl").read_text(), '{"id": "a"}\n')
                self.assertNotIn("answers", json.loads((self.out / "result.json").read_text()))


class Registered(unittest.TestCase):
    def test_the_verdict_reads_the_settings_that_a_run_has(self):
        for config, wanted in ((matcher.SMALL, verdict.SMALL), (Config(), verdict.LARGE)):
            found = asdict(Settings(config=config))
            self.assertEqual(found, verdict.SETTINGS | {"arm": "P", "seed": 0, "config": wanted})
        self.assertEqual(Settings().first_reading * Settings().chunk_items, 39_168)
        self.assertEqual(sum(each.numel() for each in Model(matcher.SMALL).parameters()),
                         3_850_519)

    def test_an_unknown_arm_is_refused(self):
        with self.assertRaises(ValueError):
            Settings(arm="T")
        self.assertNotIn("T", matching.ARMS)
        self.assertIn("T", data.ARMS)

    def test_a_padding_that_does_not_divide_the_context_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must divide the context"):
            Settings(pad_multiple=60)


if __name__ == "__main__":
    unittest.main()
