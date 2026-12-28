"""RLS-Hard report aggregation: what counts as a solve, per budget, run and baseline."""

import unittest

from ananta.evaluation import sos_bench


def row(run, baseline, item, verdict, seconds):
    return {"run": run, "baseline": baseline, "item": item, "tier": "A", "family": "A.affine",
            "knobs": {}, "truth": "PROVED", "verdict": verdict, "seconds": seconds,
            "correct": verdict == "PROVED"}


ROWS = [row("seed0", "sdp", "i1", "PROVED", 0.05), row("seed0", "sdp", "i2", "UNKNOWN", 0.01),
        row("seed0", "enum", "i1", "UNKNOWN", 0.3), row("seed0", "enum", "i2", "PROVED", 2.0),
        row("seed1", "sdp", "i3", "PROVED", 0.5), row("seed1", "sdp", "i4", "UNKNOWN", 20.0),
        row("seed1", "enum", "i3", "UNKNOWN", 0.2), row("seed1", "enum", "i4", "UNKNOWN", 0.2)]


class Report(unittest.TestCase):
    def test_a_solve_needs_the_right_verdict_within_the_budget(self):
        curve = sos_bench.curves(ROWS, budgets=(0.1, 1.0, 10.0))["A"]
        means = {name: {b: curve[name][b]["mean"] for b in ("0.1", "1.0", "10.0")}
                 for name in curve}
        self.assertEqual(means, {"sdp": {"0.1": 0.25, "1.0": 0.5, "10.0": 0.5},
                                 "enum": {"0.1": 0.0, "1.0": 0.0, "10.0": 0.25},
                                 "portfolio": {"0.1": 0.25, "1.0": 0.5, "10.0": 0.75}})

    def test_spread_is_taken_across_runs(self):
        self.assertEqual(sos_bench.curves(ROWS, budgets=(10.0,))["A"]["portfolio"]["10.0"],
                         {"mean": 0.75, "min": 0.5, "max": 1.0, "runs": 2})

    def test_family_rates_pool_the_runs(self):
        self.assertEqual(sos_bench.by_family(ROWS, 10.0)["A.affine"],
                         {"items": 4, "enum": 0.25, "sdp": 0.5, "portfolio": 0.75})


if __name__ == "__main__":
    unittest.main()
