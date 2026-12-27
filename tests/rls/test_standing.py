"""The committed ontology: its rules are the code's, and both checkers stand behind its lemmas."""

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ananta.rls import VERSION, check_request, standing
from ananta.rls.lean import LeanUnavailable, lake_path, run_requests, tamper
from ananta.rls.ontology import POLICY, Status, Tampered
from ananta.rls.rules import RULES

LEAN = None
try:
    lake_path()
except LeanUnavailable as exc:
    LEAN = f"Lean replay skipped: {exc}"


def requests():
    lemmas = standing.view().lemmas()
    return {f"lemma{place}": {"version": VERSION, "problem": lemma["statement"],
                              "evidence": {"kind": "proof", "lemmas": lemmas[:place],
                                           "tree": lemma["proof"]}}
            for place, lemma in enumerate(lemmas)}


class Standing(unittest.TestCase):
    def test_the_log_declares_the_rules_the_code_applies(self):
        self.assertEqual(standing.view().rules(), list(RULES))

    def test_it_holds_six_theorems_the_kernel_proves(self):
        view = standing.view()
        self.assertEqual([view.status(r.id) for r in view.records()], [Status.THEOREM] * 6)
        self.assertTrue(POLICY[Status.THEOREM].discharges)
        self.assertEqual({check_request(r)["verdict"] for r in requests().values()}, {"PROVED"})

    def test_an_altered_log_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            cut = Path(directory) / "standing.jsonl"
            cut.write_text("".join(standing.LOG.read_text().splitlines(keepends=True)[:-1]))
            with mock.patch.object(standing, "LOG", cut), self.assertRaises(Tampered):
                inspect.unwrap(standing.view)()

    @unittest.skipIf(LEAN, LEAN)
    def test_lean_proves_every_lemma_and_no_tampered_one(self):
        honest = requests()
        changed = {f"{label}_tampered": tamper(request) for label, request in honest.items()}
        verdicts = run_requests({**honest, **changed})
        self.assertEqual({label for label, v in verdicts.items() if v.accepted}, set(honest))


if __name__ == "__main__":
    unittest.main()
