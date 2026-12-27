"""The slice probe's committed solves are the ones the registered baseline makes."""

import json
import unittest
from pathlib import Path

from experiments.rls_hard import slice_probe

RECORD = Path(__file__).parents[2] / "experiments" / "rls_hard" / "slice_probe.json"


class SliceProbe(unittest.TestCase):
    def test_the_baseline_proves_every_item_the_record_counts(self):
        counts = {family: (row["items"], row["proved"])
                  for family, row in json.loads(RECORD.read_text())["solve"].items()}
        solves = {family: slice_probe.solve(family) for family in slice_probe.FAMILIES}
        self.assertEqual(counts, {family: (row["items"], row["proved"])
                                  for family, row in solves.items()})


if __name__ == "__main__":
    unittest.main()
