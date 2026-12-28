"""Regression cases for exact decisions and untrusted witness data."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from ananta.rls import (
    VERSION,
    check_candidate,
    check_counterexample,
    check_request,
    inspect_partial,
)


def problem(variables, terms):
    return {"kind": "forall_real_nonnegative", "variables": variables, "terms": terms}


def square(terms, weight=(1, 1)):
    return {"weight": list(weight), "terms": terms}


class RLSChecks(unittest.TestCase):
    def test_rational_cross_terms_and_factor_order(self):
        # (x/3 - y)^2 / 2 + y^2 / 2
        goal = problem(["x", "y"], [[[1, 1], [-1, 3]], [[2, 0], [1, 18]], [[0, 2], [1, 1]]])
        factors = [square([[[1, 0], [1, 3]], [[0, 1], [-1, 1]]], (1, 2)),
                   square([[[0, 1], [1, 1]]], (2, 4))]
        for order in (factors, factors[::-1]):
            result = check_candidate(goal, order)
            self.assertEqual((result["verdict"], result["residual"]), ("PROVED", []))

    def test_zero_and_repeated_factors(self):
        x = square([[[1], [1, 1]]])
        self.assertEqual(check_candidate(problem(["x"], []), [])["verdict"], "PROVED")
        goal = problem(["x"], [[[2], [2, 1]]])
        self.assertEqual(check_candidate(goal, [x, x])["verdict"], "PROVED")
        self.assertEqual(check_candidate(goal, [square([], (0, 1))])["verdict"], "UNKNOWN")

    def test_exact_mismatch_and_reduced_residual(self):
        d = 10**50
        goal = problem(["x"], [[[0], [2 * d + 2, 2 * d]]])
        result = check_candidate(goal, [square([[[0], [1, 1]]])])
        self.assertEqual(result["verdict"], "UNKNOWN")
        self.assertEqual(result["status"], "INVALID")
        self.assertEqual(result["residual"], [[[0], [1, d]]])

    def test_exact_identity_with_negative_weight_is_invalid(self):
        goal = problem(["x"], [[[2], [-1, 1]]])
        result = check_candidate(goal, [square([[[1], [1, 1]]], (-1, 1))])
        self.assertEqual((result["verdict"], result["rule"]), ("UNKNOWN", "sos.negative_weight"))

    def test_counterexample_uses_variable_names_and_exact_sign(self):
        goal = problem(["x", "y"], [[[2, 0], [1, 1]], [[0, 1], [-1, 1]]])
        result = check_counterexample(goal, {"y": [1, 3], "x": [1, 2]})
        self.assertEqual((result["verdict"], result["value"]), ("REFUTED", [-1, 12]))
        zero = check_counterexample(goal, {"y": [1, 4], "x": [1, 2]})
        self.assertEqual((zero["verdict"], zero["value"]), ("UNKNOWN", [0, 1]))
        for point in ({"x": [1, 2]}, {"x": [1, 2], "z": [0, 1]}):
            self.assertEqual(check_counterexample(goal, point)["status"], "MALFORMED")

    def test_negative_residual_blocks_only_append_only_branch(self):
        goal = problem(["y", "z"], [[[2, 2], [2, 1]], [[0, 4], [1, 1]]])
        wrong = square([[[2, 0], [1, 1]], [[0, 2], [1, 1]]])
        point = {"y": [1, 1], "z": [0, 1]}
        result = inspect_partial(goal, [wrong], remaining=2, probes=[point])
        self.assertTrue(result["blocked"])
        self.assertEqual(result["residual"], [[[4, 0], [-1, 1]]])
        self.assertEqual((result["verdict"], result["value"]), ("UNKNOWN", [-1, 1]))
        self.assertEqual(check_counterexample(goal, point)["verdict"], "UNKNOWN")
        yz = square([[[1, 1], [1, 1]]])
        fixed = [yz, yz, square([[[0, 2], [1, 1]]])]
        self.assertEqual(inspect_partial(goal, fixed, remaining=0)["verdict"], "PROVED")

    def test_bound_never_refutes_goal(self):
        goal = problem(["x"], [[[2], [1, 1]]])
        for slots, blocked in ((0, True), (1, False)):
            result = inspect_partial(goal, [], remaining=slots)
            self.assertEqual((result["status"], result["verdict"]), ("INCOMPLETE", "UNKNOWN"))
            self.assertIs(result["blocked"], blocked)

    def test_reject_unsupported_statement_and_trial_data(self):
        goal = problem(["x"], [])
        for bad in (dict(goal, assumptions=["x>=0"]), dict(goal, kind="strictly_positive"),
                    problem(["x", "x"], []), problem(["x", 2], []),
                    problem(["x"], [[[0], [0, 1]], [[0], [1, 1]]]),
                    problem(["x"], [[[0, 1], [1, 1]]])):
            with self.subTest(bad=bad):
                self.assertEqual(check_candidate(bad, [])["status"], "MALFORMED")
        for term in ([[True], [1, 1]], [[1.0], [1, 1]], [[-1], [1, 1]],
                     [[0], [1, 0]], [[0], [1, -2]], [[1], [False, 1]], [[1], 0.5]):
            with self.subTest(term=term):
                self.assertEqual(check_candidate(goal, [square([term], (0, 1))])["status"],
                                 "MALFORMED")
        self.assertEqual(inspect_partial(goal, [], remaining=-1)["status"], "MALFORMED")
        self.assertEqual(inspect_partial(goal, [], remaining=2, probes=[{}])["status"],
                         "MALFORMED")

    def test_limits_and_arithmetic_growth_abstain(self):
        goal = problem(["x"], [])
        many_terms = [[[i, j], [1, 1]] for i in range(16) for j in range(16)]
        for result in (check_candidate(goal, [square([])] * 65),
                       check_candidate(goal, [square([[[65], [1, 1]]])]),
                       check_candidate(goal, [square([], (2**256, 1))]),
                       check_candidate(problem(["x", "y"], []), [square(many_terms)] * 33),
                       check_counterexample(problem(["x"], [[[64], [1, 1]]]), {"x": [2**50, 1]})):
            self.assertEqual((result["verdict"], result["status"]), ("UNKNOWN", "RESOURCE_LIMIT"))

    def test_scientific_decay_obligations(self):
        radial = [square([[[1, 0], [1, 1]]], (3, 2)), square([[[0, 1], [1, 1]]], (3, 2))]
        decay = problem(["x", "y"], [[[2, 0], [3, 2]], [[0, 2], [3, 2]]])
        self.assertEqual(check_candidate(decay, radial)["verdict"], "PROVED")
        changed = dict(decay, terms=decay["terms"] + [[[1, 3], [-2, 1]]])
        result = check_counterexample(changed, {"x": [2, 1], "y": [2, 1]})
        self.assertEqual((result["verdict"], result["value"]), ("REFUTED", [-20, 1]))


class RLSProtocol(unittest.TestCase):
    def run_cli(self, data):
        proc = subprocess.run([sys.executable, "-B", "-m", "ananta.rls"],
                              input=data, capture_output=True,
                              cwd=Path(__file__).resolve().parents[2])
        self.assertEqual(proc.stderr, b"")
        return proc.returncode, json.loads(proc.stdout)

    def test_cli_agrees_with_api(self):
        request = {"version": VERSION, "problem": problem(["x"], [[[1], [1, 1]]]),
                   "evidence": {"kind": "counterexample", "point": {"x": [-1, 2]}}}
        code, result = self.run_cli(json.dumps(request).encode())
        self.assertEqual((code, result["verdict"]), (0, "REFUTED"))
        self.assertEqual(result, check_request(request))
        request["evidence"] = {"kind": "sos", "squares": []}
        self.assertEqual(self.run_cli(json.dumps(request).encode()), (1, check_request(request)))
        self.assertEqual(check_request(dict(request, version="ananta.rls.v1"))["status"],
                         "MALFORMED")

    def test_malformed_json_and_oversize(self):
        for data in (b'{"x":1,"x":2}', b'{"x":NaN}', b'1.0', b'\xff', b'[]'):
            code, result = self.run_cli(data)
            self.assertEqual((code, result["status"]), (2, "MALFORMED"))
        for data in (b' ' * 1_048_577, b'9' * 5000):
            code, result = self.run_cli(data)
            self.assertEqual((code, result["status"]), (3, "RESOURCE_LIMIT"))
