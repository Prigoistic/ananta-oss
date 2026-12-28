"""The committed ontology log is byte for byte what the admission script writes."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ananta.rls import standing
from ananta.rls.ontology import Disagreement, LeanReplay, Store
from experiments.ontology import admit


class Accepting:
    """Stands for Lean, whose own replay of these lemmas is tests/rls/test_standing.py."""

    version = LeanReplay().version

    def __call__(self, request):
        return True


class Rejecting(Accepting):
    def __call__(self, request):
        return False


class StandingLog(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name) / "standing.jsonl"

    def printed(self, replay):
        """What the script prints when `replay` stands for Lean."""
        with (mock.patch.object(admit, "LeanReplay", replay),
              mock.patch.object(sys, "argv", ["admit", "--out", str(self.out)]),
              contextlib.redirect_stderr(io.StringIO()),
              contextlib.redirect_stdout(io.StringIO()) as printed):
            admit.main()
        return printed.getvalue()

    def test_admission_writes_the_committed_bytes_and_prints_the_anchor(self):
        self.assertEqual(self.printed(Accepting), f"{standing.ANCHOR}\n")
        self.assertEqual(self.out.read_bytes(), standing.LOG.read_bytes())

    def test_a_lemma_that_lean_rejects_stops_the_admission(self):
        with self.assertRaises(Disagreement):
            self.printed(Rejecting)
        self.assertEqual(Store(self.out, replay=Accepting()).view().records(), [])

    def test_a_log_that_exists_is_left_as_it_is(self):
        self.out.touch()
        with self.assertRaises(SystemExit):
            self.printed(Accepting)
        self.assertEqual(self.out.read_bytes(), b"")


if __name__ == "__main__":
    unittest.main()
