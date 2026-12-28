"""The verdict of the lemma matching plan: which runs it reads, and what follows from them."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ananta.sleb import matching
from experiments.matching import verdict


def mark(*missed):
    rules = {rule: {"passes": rule not in missed} for rule in ("M1", "M2", "M3")}
    return rules | {"passes": not missed}


PASS, ONLY_M1, FAIL = mark(), mark("M2", "M3"), mark("M1", "M2")


class Follows(unittest.TestCase):
    def test_every_outcome_of_the_plan_has_its_next_step(self):
        for runs, wanted in (
                ({"P0": PASS, "C0": FAIL}, "confirm arm P on seeds 1 and 2"),
                ({"P0": PASS, "C0": PASS}, "confirm arm P on seeds 1 and 2"),
                ({"P0": ONLY_M1, "C0": PASS}, "confirm arm C on seeds 1 and 2"),
                ({"P0": ONLY_M1, "C0": FAIL}, "stop: P0 misses M2 and M3, C0 misses M1 and M2"),
                ({"P0": FAIL, "C0": ONLY_M1}, "stop: P0 misses M1 and M2, C0 misses M2 and M3"),
                ({"P0": mark("M3"), "C0": FAIL}, "stop: P0 misses M3, C0 misses M1 and M2"),
                ({"P0": FAIL, "C0": FAIL}, "run the larger P once"),
                ({"P0": FAIL, "C0": FAIL, "large": PASS},
                 "ask for a go-ahead to confirm the larger P on seeds 1 and 2"),
                ({"P0": FAIL, "C0": FAIL, "large": ONLY_M1},
                 "stop: large misses M2 and M3"),
                ({"P0": FAIL, "C0": FAIL, "large": FAIL},
                 "stop asking a small model to write maps"),
                ({"P0": PASS, "C0": PASS, "P1": PASS}, "confirm arm P on seeds 1 and 2"),
                ({"P0": PASS, "C0": PASS, "P1": PASS, "P2": PASS}, "arm P passes"),
                ({"P0": PASS, "C0": PASS, "P1": PASS, "P2": ONLY_M1},
                 "stop: arm P did not repeat its pass, P2 misses M2 and M3"),
                ({"P0": FAIL, "C0": PASS, "C1": FAIL},
                 "stop: arm C did not repeat its pass, C1 misses M1 and M2")):
            with self.subTest(wanted, runs=list(runs)):
                self.assertEqual(verdict.follows(runs), wanted)


    def test_one_arm_alone_decides_nothing(self):
        for runs in ({"P0": PASS}, {"C0": FAIL}, {"P0": PASS, "P1": PASS, "P2": PASS}, {}):
            with self.subTest(list(runs)), self.assertRaisesRegex(ValueError, "P0 and C0"):
                verdict.follows(runs)


class Reading(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name)

    def write(self, name, tokens=75_000_000, **changed):
        arm, seed, config = verdict.RUNS[name]
        settings = verdict.SETTINGS | {"arm": arm, "seed": seed, "config": config} | changed
        (self.runs / name).mkdir(exist_ok=True)
        (self.runs / name / "result.json").write_text(json.dumps(
            {"settings": settings, "tokens": tokens, "marks": ["K"]}))
        (self.runs / name / "answers.jsonl").write_text(json.dumps({"set": "K"}) + "\n")

    def test_only_the_registered_run_is_read(self):
        with mock.patch.object(matching, "marks", lambda arm, sets, rows: [rows[0]["set"]]):
            self.write("C0")
            self.assertEqual(verdict.read(self.runs, "C0", {}), ("C", [{"set": "K"}], ["K"]))
            (self.runs / "C0" / "answers.jsonl").write_text(json.dumps({"set": "U"}) + "\n")
            with self.assertRaisesRegex(ValueError, "do not give the marks"):
                verdict.read(self.runs, "C0", {})
            for changed in ({"tokens": 3_000_000}, {"seed": 1}, {"arm": "P"},
                            {"config": verdict.LARGE}, {"learning_rate": 1e-3}):
                with self.subTest(changed):
                    self.write("C0")
                    record = json.loads((self.runs / "C0" / "result.json").read_text())
                    record["settings"] |= changed
                    (self.runs / "C0" / "result.json").write_text(json.dumps(record))
                    with self.assertRaises(ValueError):
                        verdict.read(self.runs, "C0", {})
            self.write("C0", tokens=74_999_999)
            with self.assertRaises(ValueError):
                verdict.read(self.runs, "C0", {})

    def test_the_runs_are_the_plans(self):
        self.assertEqual(verdict.RUNS, {
            "P0": ("P", 0, verdict.SMALL), "P1": ("P", 1, verdict.SMALL),
            "P2": ("P", 2, verdict.SMALL), "C0": ("C", 0, verdict.SMALL),
            "C1": ("C", 1, verdict.SMALL), "C2": ("C", 2, verdict.SMALL),
            "large": ("P", 0, verdict.LARGE)})

    def test_the_command_reads_each_run_there_is_from_its_own_answers(self):
        runs, out = ("P0", "C0", "P1", "P2"), self.runs / "verdict.json"
        answer = {"set": "K"}
        for name in runs:
            self.write(name)
            own = answer | {"of": name}
            (self.runs / name / "answers.jsonl").write_text(json.dumps(own) + "\n")
            record = json.loads((self.runs / name / "result.json").read_text())
            (self.runs / name / "result.json").write_text(json.dumps(
                record | {"marks": PASS | {"read": [name[0], own]}}))
        (self.runs / "C1").mkdir()
        with (mock.patch.object(matching, "sets", return_value={"K": [], "U": []}),
              mock.patch.object(matching, "by_lemma", lambda arm, items, rows: [arm, *rows]),
              mock.patch.object(matching, "marks", lambda arm, sets, rows: PASS | {
                  "read": [arm, *rows]}),
              mock.patch("sys.argv", ["verdict", "--runs", str(self.runs), "--out", str(out)]),
              contextlib.redirect_stdout(io.StringIO())):
            verdict.main()
        self.assertEqual(json.loads(out.read_text()), {
            "runs": {name: PASS | {"read": [name[0], answer | {"of": name}]} for name in runs},
            "next": "arm P passes",
            "by_lemma": {name: {"K": [name[0], answer | {"of": name}], "U": [name[0]]}
                         for name in runs}})


class Committed(unittest.TestCase):
    def test_the_committed_verdict_and_control_are_what_the_committed_answers_give(self):
        folder, sets = Path(verdict.__file__).parent, matching.sets()
        with mock.patch.object(matching, "sets", return_value=sets):
            self.assertEqual(verdict.record(folder / "runs"),
                             json.loads((folder / "verdict.json").read_text()))
        for name in ("P0", "C0"):
            arm, rows, _ = verdict.read(folder / "runs", name, sets)
            control = {label: round(float(matching.slices_met(arm, items, [
                row for row in rows if row["set"] == f"{label}, another axis"])), 3)
                for label, items in sets.items()}
            self.assertEqual(control, json.loads(
                (folder / "runs" / name / "result.json").read_text())["met_with_another_axis"])


if __name__ == "__main__":
    unittest.main()
