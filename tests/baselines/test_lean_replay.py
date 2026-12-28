"""The committed Lean replay record covers every recorded answer, and its counts follow from it."""

import json
import unittest
from pathlib import Path
from unittest import mock

from ananta.rls.lean import Verdict
from experiments.rls_hard import lean_replay

ROOT = Path(__file__).parents[2]
RECORD = json.loads((ROOT / "experiments" / "rls_hard" / "lean_replay.json").read_text())


class Record(unittest.TestCase):
    def test_the_counts_follow_from_the_answers(self):
        entries = RECORD["answers"]
        counts = json.loads(json.dumps(lean_replay.summaries(entries)))
        self.assertEqual({key: RECORD[key] for key in counts}, counts)
        for entry in entries:
            self.assertEqual(entry["agreement"],
                             lean_replay.agreement(entry["kernel"], entry["lean"]), entry["item"])

    def test_every_correct_answer_of_the_runs_is_covered_once(self):
        recorded = sorted((row["run"], row["baseline"], row["item"])
                          for path in lean_replay.RUNS
                          for row in lean_replay.Run.load(ROOT / path).rows if row["correct"])
        covered = sorted((run, entry["source"], entry["item"]) for entry in RECORD["answers"]
                         if entry["source"] != lean_replay.GENERATOR for run in entry["runs"])
        self.assertEqual(covered, recorded)

    def test_lean_and_the_kernel_agree_on_every_replayed_answer(self):
        self.assertEqual((RECORD["disagreements"], RECORD["undecided"], RECORD["not_reproduced"]),
                         ([], [], []))


class Agreement(unittest.TestCase):
    def test_only_a_matching_verdict_agrees(self):
        cases = {("PROVED", "accepted"): "agree", ("PROVED", "rejected"): "disagree",
                 ("PROVED", "no proof"): "disagree", ("UNKNOWN", "rejected"): "agree",
                 ("UNKNOWN", "no statement"): "agree", ("UNKNOWN", "accepted"): "disagree",
                 ("PROVED", "timeout"): "timeout",
                 ("PROVED", "crashed"): "crashed", ("REFUTED", None): "python only"}
        for (verdict, lean), expected in cases.items():
            kernel = {"verdict": verdict, "status": "CHECKED"}
            self.assertEqual(lean_replay.agreement(kernel, lean), expected, (verdict, lean))

    def test_a_request_past_the_kernel_s_limits_may_be_past_lean_s_too_but_never_accepted(self):
        kernel = {"verdict": "UNKNOWN", "status": "RESOURCE_LIMIT"}
        for lean, expected in {"crashed": "both past their limits", "accepted": "disagree",
                               "timeout": "both past their limits", "rejected": "agree"}.items():
            self.assertEqual(lean_replay.agreement(kernel, lean), expected, lean)

    def test_an_unrun_request_is_told_from_one_that_lean_rejected(self):
        for error, outcome in {"statement: x": "no statement", "proof: x": "no proof",
                               "timeout: x": "timeout", "line 3: x": "rejected",
                               "file: x": "crashed"}.items():
            verdict = Verdict("a", False, (error,), frozenset())
            self.assertEqual(lean_replay.lean_outcome(verdict), outcome)


class Isolation(unittest.TestCase):
    def test_requests_of_a_file_that_crashed_lean_run_again_alone(self):
        """Lean dies on any file that holds "bad", so its neighbour must not be blamed."""
        files = []

        def run(requests, batch):
            verdicts, keys = {}, list(requests)
            for start in range(0, len(keys), batch):
                files.append(keys[start:start + batch])
                died = "bad" in files[-1]
                verdicts.update({key: Verdict(key, not died, ("file: lean exited 1",) * died,
                                              frozenset()) for key in files[-1]})
            return verdicts

        with mock.patch.object(lean_replay, "run_requests", run):
            verdicts = lean_replay.lean_verdicts(dict.fromkeys(["a", "bad", "b", "c"], {}), batch=2)
        self.assertEqual(files, [["a", "bad"], ["b", "c"], ["a"], ["bad"]])
        self.assertEqual({key: lean_replay.lean_outcome(v) for key, v in verdicts.items()},
                         {"a": "accepted", "bad": "crashed", "b": "accepted", "c": "accepted"})
