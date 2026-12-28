"""A run of the redesign: what each arm trains on and is shown, its two controls, its record, and
the command that writes it."""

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

from ananta.domains import sos
from ananta.rls import standing
from ananta.rls.statement import statement
from ananta.sleb import arms, data, imitation, round0, scored, transcript
from ananta.sleb.arms import Settings, misled, run, search, without_new
from ananta.sleb.library import Library, standard
from ananta.sleb.model import Config
from ananta.sleb.steps import Walk
from ananta.sleb.tokens import encode_action, encode_poly, encode_problem
from ananta.sleb.training import start
from experiments.sleb_v1 import admit
from experiments.sleb_v1 import run as command

TINY = Settings(config=Config(width=32, layers=1, heads=2), seed=1, tokens=40_000,
                batch_tokens=4_096, chunk_items=16, warmup_steps=5, validation_seeds=(2000, 2001),
                validation_per_family=48, validate_every=20_000, known_items_during=2,
                checkpoint_every=15_000)


@cache
def validation():
    """The validation items of TINY, found once, since that takes most of a tiny run's time."""
    return scored.validation_items(TINY.validation_seeds, TINY.validation_per_family)


def new_cases():
    """Two items of each new lemma, with the library that `scored.new` gives them."""
    return [(item, Library.from_bases([*(sos.BASES[name] for name in sos.TRAIN_FORMS), base]))
            for base, items in scored.draw() for item in (items[0], items[-1])]


class Reader:
    """Proposes the next label step, or the whole label, of the case that a state shows, and keeps
    every state it was shown. It has nothing to say of a goal or a library that is no case's."""

    def __init__(self, cases, arm):
        self.seen, self.labels = [], {}
        for item, library in cases:
            claim = statement(item.problem)
            tree, arity = item.evidence["tree"], len(claim.variables)
            self.labels[tuple(encode_problem(library, claim.target, arity))] = [
                encode_action(step, arity) for step in (
                    imitation.path(tree, arity, library) if arm == "F" else
                    imitation.steps(tree, arity, library, Walk(claim, library).order))]

    def __call__(self, state, count):
        self.seen.append(state)
        end = state.index("[OBL]" if "[OBL]" in state else "[DIAG]")
        label = self.labels.get(tuple(state[:end]), [["[END]"]])
        return [label[max(state.count("[OBL]") - 1, 0)]] * count


class Search(unittest.TestCase):
    def test_every_arm_solves_by_its_labels_and_the_kernel_proves_the_rows(self):
        """Some labels spell other maps than the certificate does, and a row holds the label's."""
        cases = new_cases()
        for arm in data.ARMS:
            with self.subTest(arm):
                rows = search(Reader(cases, arm), arm, "N", cases)
                self.assertEqual([row["checks"] for row in rows],
                                 [1 if arm == "F" else item.knobs["vars"] for item, _ in cases])
                kept = json.loads(json.dumps({row["id"]: row["proof"] for row in rows}))
                self.assertEqual(set(scored.solved(cases, kept).values()), {True})
                self.assertNotEqual(kept, {item.id: item.evidence["tree"] for item, _ in cases})
                self.assertEqual({row["set"] for row in rows}, {"N"})

    def test_only_arm_t_is_shown_an_obligations_polynomial(self):
        cases = new_cases()[:4]
        shown = {}
        for arm in data.ARMS:
            reader = Reader(cases, arm)
            search(reader, arm, "N", cases)
            shown[arm] = {state[-1 - state[::-1].index("[OBL]") + 2]
                          for state in reader.seen if "[OBL]" in state}
        self.assertEqual(shown, {"T": {":"}, "H": {"[ACT]"}, "F": set()})

    def test_a_search_spends_the_rules_budget_and_no_more(self):
        cases = new_cases()[:2]
        signs = itertools.count(1)

        def wrong(state, count):
            return [["fill", str(next(signs) % 10), "[END]"] for _ in range(count)]

        for arm in data.ARMS:
            for row in search(wrong, arm, "N", cases):
                self.assertEqual((row["checks"], row["proof"]), (scored.RULE_BUDGET, None), arm)

    def test_a_row_says_what_its_search_spent(self):
        """A step that is judged once and then repeated until four samples a check are taken."""
        (item, library), *_ = new_cases()
        rows = search(lambda _, count: [["fill", "1", "[END]"]] * count, "T", "N",
                      [(item, library)])
        self.assertEqual(rows, [{
            "set": "N", "id": item.id, "size": "vars 2, height 2", "checks": 1, "taken": 32,
            "samples": 36, "sampled_tokens": 108, "codes": {"syntax": 1}, "proof": None}])


class WrongObligations(unittest.TestCase):
    def test_the_transcript_names_the_goals_variable_and_shows_another_goals_terms(self):
        cases = new_cases()
        claims = [statement(item.problem) for item, _ in cases]
        changed = 0
        for at, walk in enumerate(misled(cases)):
            own = Walk(claims[at], cases[at][1])
            size = (at + 2) % len(cases)
            self.assertNotEqual(cases[at][0].knobs["base"], cases[size][0].knobs["base"])
            other = claims[size]
            theirs = Walk(other, cases[at][1])
            names = [f"x{i}" for i in range(len(own.order))]
            for filled, variable in enumerate(own.order):
                mine, wrong = own.shown(filled), walk.shown(filled)
                self.assertEqual(wrong.free, (variable,))
                source = theirs.order[filled]
                self.assertEqual(
                    " ".join(encode_poly(wrong.shown, names)),
                    " ".join(encode_poly(theirs.shown(filled).shown, names))
                       .replace(f"x{source}", f"x{variable}"))
                changed += wrong.shown != mine.shown
        self.assertGreater(changed, len(cases))

    def test_a_search_shows_them_and_its_judge_is_still_the_goals_own(self):
        cases = new_cases()
        reader, walks = Reader(cases, "T"), misled(cases)
        rows = search(reader, "T", "N", cases, walks)
        self.assertTrue(all(row["proof"] for row in rows))
        self.assertEqual([state for state in reader.seen if state.count("[OBL]") == 1],
                         [transcript.state(walk, [], visible=True) for walk in walks])


class RemovedLemma(unittest.TestCase):
    def test_only_the_new_lemma_is_gone(self):
        named = {lemma.id for lemma in standard().entries[:4]}
        for (item, library), (_, full) in zip(without_new(new_cases()), new_cases(), strict=True):
            self.assertEqual({lemma.id for lemma in library.entries}, named)
            self.assertEqual(library.entries, full.entries[:4])
            with self.assertRaises(imitation.Unsupported):
                imitation.path(item.evidence["tree"], item.knobs["vars"], library)


class TinyRun(unittest.TestCase):
    def test_a_run_trains_its_arm_apart_from_the_scored_sets_and_records_every_search(self):
        new = new_cases()[:4]
        known = {item.id for item, _ in scored.known(validation())}
        apart = scored.withheld(validation()), scored.banned()
        for arm in ("T", "H"):
            with (self.subTest(arm), tempfile.TemporaryDirectory() as folder,
                  mock.patch.object(data, "arm_chunk", side_effect=data.arm_chunk) as chunk):
                record = run(replace(TINY, arm=arm, seed=3), new, Path(folder), "cpu")
                resumed = run(replace(TINY, arm=arm, seed=3), new, Path(folder), "cpu")
                asked = [call.args for call in chunk.call_args_list]
                numbers = [index for _, _, index, *_ in asked]
                self.assertEqual(numbers[:record["chunks"]], list(range(record["chunks"])))
                for given, index in zip(asked, numbers, strict=True):
                    self.assertEqual(given, (arm, 3, index, 16, *apart))
            self.assertEqual(record["settings"]["arm"], arm)
            self.assertEqual(record["ontology"], standing.ANCHOR)
            self.assertLess(record["curve"][-1]["loss"], record["curve"][0]["loss"])
            self.assertEqual((resumed["final"], resumed["searches"]),
                             (record["final"], record["searches"]))
            during = [row for row in record["searches"] if not row["final"]]
            self.assertEqual(len(during), 2 * len(record["validations"]))
            sets = {}
            for row in record["searches"]:
                if row["final"]:
                    sets.setdefault(row["set"], []).append(row["id"])
            controls = {"K, wrong obligations", "N, wrong obligations", "N, lemma removed"}
            self.assertEqual(set(sets), {"K", "N"} | (controls if arm == "T" else set()))
            for name, ids in sets.items():
                self.assertEqual(set(ids), known if name[0] == "K" else {i.id for i, _ in new})
                self.assertEqual(record["final"][name]["of"], len(ids))


class ReadRun(unittest.TestCase):
    """A run of arm T in which a reader that knows every label stands in for the trained model."""

    @classmethod
    def setUpClass(cls):
        new, known = new_cases()[:4], scored.known(validation())
        cls.sets = {"K": (known,), "N": (new,), "K, wrong obligations": (known, misled(known)),
                    "N, wrong obligations": (new, misled(new)),
                    "N, lemma removed": (without_new(new),)}
        cls.reader = Reader([*known, *new], "T")
        chunk = data.arm_chunk("T", 0, 0, 8, frozenset(), frozenset())
        with (tempfile.TemporaryDirectory() as folder,
              mock.patch.object(scored, "validation_items", return_value=validation()),
              mock.patch.object(scored, "withheld", return_value=frozenset()),
              mock.patch.object(data, "arm_chunk", side_effect=[chunk] * 3),
              mock.patch.object(arms, "proposer", return_value=cls.reader) as cls.proposer):
            cls.record = run(replace(TINY, tokens=5_000, validate_every=5_000), new,
                             Path(folder), "cpu")
            cls.saved = torch.load(Path(folder) / "checkpoint.pt", weights_only=True)["model"]

    def test_the_curve_reads_the_first_of_k_and_the_end_every_set_with_its_own_walks(self):
        (known,), (new,) = self.sets["K"], self.sets["N"]
        reader, trained = Reader([*known, *new], "T"), {"trained_tokens": self.record["tokens"]}
        rows = [{**trained, "final": False, **row}
                for row in search(reader, "T", "K", known[:TINY.known_items_during])]
        rows += [{**trained, "final": True, **row} for label, given in self.sets.items()
                 for row in search(reader, "T", label, *given)]
        self.assertEqual(self.record["searches"], rows)
        self.assertEqual(self.reader.seen, reader.seen)

    def test_the_record_counts_the_solves_of_the_curve_and_of_each_set(self):
        """Every label solves its item, but not without the lemma that it cites."""
        self.assertEqual(self.record["validations"], [{"tokens": self.record["tokens"],
                                                       "known": {"solved": 2, "of": 2}}])
        self.assertEqual(self.record["final"], {
            label: {"solved": 0 if label == "N, lemma removed" else len(cases), "of": len(cases)}
            for label, (cases, *_) in self.sets.items()})

    def test_the_trained_model_proposes_and_draws_by_the_tokens_and_then_by_the_seed(self):
        calls = self.proposer.call_args_list
        self.assertEqual([call.kwargs["generator"].initial_seed() for call in calls],
                         [self.record["tokens"], TINY.seed])
        for call in calls:
            weights = call.args[0].state_dict()
            self.assertTrue(all(torch.equal(weights[name], self.saved[name]) for name in weights))


class Registered(unittest.TestCase):
    def test_the_defaults_are_the_redesigns_and_s1s_where_it_names_none(self):
        ours, s1 = asdict(Settings()), asdict(round0.Settings())
        self.assertEqual({name: value for name, value in ours.items() if s1.get(name) != value},
                         {"arm": "T", "tokens": 30_000_000, "validate_every": 5_000_000,
                          "known_items_during": 48})

    def test_settings_that_no_run_can_use_are_refused(self):
        with self.assertRaisesRegex(ValueError, "an arm is one of"):
            replace(TINY, arm="X")
        with self.assertRaisesRegex(ValueError, "must divide the context"):
            replace(TINY, pad_multiple=60)

    def test_a_run_does_not_go_on_from_another_arms_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            start(TINY, Path(folder), "cpu").save(Path(folder) / "checkpoint.pt")
            with self.assertRaisesRegex(ValueError, "other settings"):
                start(replace(TINY, arm="H"), Path(folder), "cpu")


class Command(unittest.TestCase):
    def test_it_runs_what_it_is_asked_for_and_writes_every_search(self):
        searches = [{"set": name, "final": final} for name in "KN" for final in (False, True)]
        record = {"tokens_per_second": 1.0, "final": {"N": {"solved": 1, "of": 144}}}
        found = {**record, "searches": searches}
        asked = ["run", "--arm", "H", "--seed", "2", "--tokens", "9", "--out"]
        with (tempfile.TemporaryDirectory() as folder, mock.patch("sys.argv", [*asked, folder]),
              mock.patch.object(command, "run", return_value=found) as ran,
              contextlib.redirect_stdout(io.StringIO())):
            command.main()
            (settings, new, out, _), _ = ran.call_args
            lines = (out / "searches.jsonl").read_text().splitlines()
            written = json.loads((out / "result.json").read_text())
        self.assertEqual((settings, out), (Settings(arm="H", seed=2, tokens=9), Path(folder)))
        self.assertEqual(new, scored.new(admit.view()))
        self.assertEqual([json.loads(line) for line in lines], searches)
        self.assertEqual(written, {**record, "new_lemmas": admit.ANCHOR})


if __name__ == "__main__":
    unittest.main()
