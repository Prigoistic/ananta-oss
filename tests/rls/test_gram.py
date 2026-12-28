"""Gram-matrix evidence: p = zᵀQz with Q checked positive semidefinite by exact LDLᵀ."""

import json
import random
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

from ananta.rls import VERSION, check_candidate, check_gram, check_proof, check_request
from ananta.rls.gram import Gram
from ananta.rls.polynomial import Budget

FIXTURES = Path(__file__).parent / "fixtures" / "gram"


def problem(variables, terms):
    return {"kind": "forall_real_nonnegative", "variables": variables, "terms": terms}


def pair(value):
    value = Fraction(value)
    return [value.numerator, value.denominator]


def encoded(matrix):
    return [[pair(q) for q in row] for row in matrix]


def quadratic_form(basis, matrix):
    total = {}
    for i, left in enumerate(basis):
        for j, right in enumerate(basis):
            power = tuple(a + b for a, b in zip(left, right, strict=True))
            total[power] = total.get(power, 0) + Fraction(matrix[i][j])
    return {power: c for power, c in total.items() if c}


def terms(poly):
    return [[list(power), pair(c)] for power, c in sorted(poly.items())]


def congruence(rows, weights):
    """Q = Lᵀ D L for the rows of L and the diagonal D."""
    size = len(rows[0])
    return [[sum((w * row[i] * row[j] for w, row in zip(weights, rows, strict=True)),
                 Fraction(0)) for j in range(size)] for i in range(size)]


def form_value(vector, matrix):
    return sum((Fraction(vector[i]) * matrix[i][j] * Fraction(vector[j])
                for i in range(len(vector)) for j in range(len(vector))), Fraction(0))


def decoded(record):
    return [Fraction(*entry) for entry in record]


def gram_node(basis, matrix):
    return {"rule": "gram", "basis": [list(b) for b in basis], "matrix": encoded(matrix)}


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def sq(terms):
    return {"rule": "sq", "factor": terms}


MOTZKIN = [[[4, 2], [1, 1]], [[2, 4], [1, 1]], [[2, 2], [-3, 1]], [[0, 0], [1, 1]]]
RADIUS = {"rule": "add", "of": [{"rule": "const", "value": [1, 1]},
                                sq([[[1, 0], [1, 1]]]), sq([[[0, 1], [1, 1]]])]}
MOTZKIN_SQUARES = [
    (Fraction(1), {(2, 1): 1, (0, 1): -1}),
    (Fraction(1), {(1, 2): 1, (1, 0): -1}),
    (Fraction(1), {(2, 2): 1, (0, 0): -1}),
    (Fraction(1, 4), {(1, 3): 1, (3, 1): -1}),
    (Fraction(3, 4), {(1, 3): 1, (3, 1): 1, (1, 1): -2}),
]


def from_squares(squares):
    basis = sorted({power for _, factor in squares for power in factor})
    rows = [[Fraction(factor.get(b, 0)) for b in basis] for _, factor in squares]
    return basis, congruence(rows, [w for w, _ in squares])


def random_case(rng, negative):
    """Unit-triangular L makes Q = LᵀDL indefinite exactly when some weight is negative."""
    arity = rng.randint(1, 3)
    pool = sorted({tuple(rng.randint(0, 3) for _ in range(arity)) for _ in range(12)})
    basis = rng.sample(pool, rng.randint(1, min(7, len(pool))))
    size = len(basis)
    rank = rng.randint(1, size)
    pivots = sorted(rng.sample(range(size), rank))
    rows = []
    for pivot in pivots:
        row = [Fraction(0)] * size
        row[pivot] = Fraction(1)
        for j in range(pivot + 1, size):
            if rng.random() < 0.6:
                row[j] = Fraction(rng.randint(-9, 9), rng.randint(1, 9))
        rows.append(row)
    weights = [Fraction(rng.randint(0, 9), rng.randint(1, 9)) for _ in rows]
    if negative:
        weights[rng.randrange(rank)] = Fraction(-rng.randint(1, 9), rng.randint(1, 9))
    order = list(range(size))
    rng.shuffle(order)
    rows = [[row[k] for k in order] for row in rows]
    return arity, basis, congruence(rows, weights), weights


class GramEvidence(unittest.TestCase):
    def check(self, names, basis, matrix, target=None):
        target = quadratic_form(basis, matrix) if target is None else target
        return check_gram(problem(names, terms(target)), [list(b) for b in basis],
                          encoded(matrix))

    def test_motzkin_times_radius_from_rounded_sdp(self):
        item = load("motzkin_s2")
        self.assertEqual(len(item["evidence"]["basis"]), 9)
        result = check_request(item)
        self.assertEqual((result["verdict"], result["rule"]), ("PROVED", "gram.exact_identity"))

    def test_dense_21_by_21_gram_passes_where_its_ldl_squares_hit_the_input_limit(self):
        item = load("dense_n6")
        basis = [tuple(b) for b in item["evidence"]["basis"]]
        matrix = [decoded(row) for row in item["evidence"]["matrix"]]
        self.assertEqual(len(basis), 21)
        result = check_request(item)
        self.assertEqual((result["verdict"], result["rule"]), ("PROVED", "gram.exact_identity"))
        squares = Gram(tuple(basis), tuple(map(tuple, matrix))).decompose(Budget())
        widest = max(max(c.numerator.bit_length(), c.denominator.bit_length())
                     for weight, factor in squares for c in (weight, *factor.values()))
        self.assertGreater(widest, 256)
        flat = check_candidate(item["problem"], [{"weight": pair(w), "terms": terms(f)}
                                                 for w, f in squares])
        self.assertEqual((flat["verdict"], flat["status"]), ("UNKNOWN", "RESOURCE_LIMIT"))

    def test_random_psd_matrices_are_accepted(self):
        rng = random.Random(1729)
        singular = 0
        for _ in range(300):
            arity, basis, matrix, weights = random_case(rng, negative=False)
            singular += len(weights) < len(basis) or 0 in weights
            result = self.check([f"x{i}" for i in range(arity)], basis, matrix)
            self.assertEqual(result["verdict"], "PROVED", (basis, matrix, result))
        self.assertGreater(singular, 100)

    def test_singular_psd_with_zero_rows_and_zero_matrix(self):
        basis = [(0,), (1,), (2,)]
        self.assertEqual(self.check(["x"], basis, [[0, 0, 0], [0, 0, 0], [0, 0, 0]])["verdict"],
                         "PROVED")
        self.assertEqual(self.check(["x"], basis, [[1, 0, 1], [0, 0, 0], [1, 0, 1]])["verdict"],
                         "PROVED")

    def test_indefinite_matrices_are_rejected_with_a_checkable_witness(self):
        rng = random.Random(2024)
        for _ in range(300):
            arity, basis, matrix, _ = random_case(rng, negative=True)
            result = self.check([f"x{i}" for i in range(arity)], basis, matrix)
            self.assertEqual((result["status"], result["rule"]), ("INVALID", "gram.not_psd"))
            witness = decoded(result["witness"])
            self.assertEqual(len(witness), len(basis))
            value = form_value(witness, matrix)
            self.assertLess(value, 0)
            self.assertEqual(Fraction(*result["value"]), value)

    def test_zero_diagonal_with_nonzero_row_is_not_psd(self):
        for matrix in ([[0, 1], [1, 0]], [[0, 1], [1, 5]], [[3, 0, 0], [0, 0, -2], [0, -2, 7]]):
            basis = [(i,) for i in range(len(matrix))]
            result = self.check(["x"], basis, matrix)
            self.assertEqual(result["rule"], "gram.not_psd", matrix)
            self.assertLess(form_value(decoded(result["witness"]), matrix), 0)

    def test_identity_mismatch_returns_the_exact_residual(self):
        basis, matrix = [(0,), (1,)], [[1, 0], [0, 1]]
        target = {(0,): Fraction(1), (2,): Fraction(1), (1,): Fraction(1, 3)}
        result = self.check(["x"], basis, matrix, target)
        self.assertEqual((result["status"], result["rule"]), ("INVALID", "gram.identity_mismatch"))
        self.assertEqual(result["residual"], [[[1], [1, 3]]])

    def test_malformed_gram_evidence(self):
        goal = problem(["x"], [[[2], [1, 1]]])
        cases = [
            ([[1], [0]], [[[1, 1], [1, 2]], [[1, 3], [0, 1]]]),
            ([[1], [1]], [[[1, 1], [0, 1]], [[0, 1], [0, 1]]]),
            ([[1]], [[[1, 1], [0, 1]]]),
            ([[1, 0]], [[[1, 1]]]),
            ([[-1]], [[[1, 1]]]),
            ([], []),
            ([[1]], [[[1, 0]]]),
            ([[1]], [[1.0]]),
            ([[1]], "Q"),
        ]
        for basis, matrix in cases:
            result = check_gram(goal, basis, matrix)
            self.assertEqual(result["status"], "MALFORMED", (basis, matrix))
        extra = {"version": VERSION, "problem": goal,
                 "evidence": {"kind": "gram", "basis": [[1]], "matrix": [[[1, 1]]], "note": 1}}
        self.assertEqual(check_request(extra)["status"], "MALFORMED")

    def test_inputs_over_the_bit_limit_abstain(self):
        result = check_gram(problem(["x"], [[[2], [1, 1]]]), [[1]], [[[1 << 300, 1]]])
        self.assertEqual((result["verdict"], result["status"]), ("UNKNOWN", "RESOURCE_LIMIT"))

    def test_intermediate_growth_abstains_instead_of_crashing(self):
        rng = random.Random(5)
        size = 16
        matrix = [[Fraction(0)] * size for _ in range(size)]
        for i in range(size):
            matrix[i][i] = Fraction(size)
            for j in range(i):
                matrix[i][j] = matrix[j][i] = Fraction(1, rng.getrandbits(250) | 1 << 249)
        basis = [tuple(int(k == i) for k in range(size)) for i in range(size)]
        result = self.check([f"x{i}" for i in range(size)], basis, matrix)
        self.assertEqual((result["verdict"], result["status"]), ("UNKNOWN", "RESOURCE_LIMIT"))

    def test_basis_size_is_bounded(self):
        basis = [[i, j, k] for i in range(8) for j in range(8) for k in range(8)][:200]
        matrix = [[[0, 1]] * len(basis) for _ in basis]
        result = check_gram(problem(["x", "y", "z"], []), basis, matrix)
        self.assertEqual(result["status"], "RESOURCE_LIMIT")

    def test_cli_accepts_gram_requests(self):
        item = load("dense_n6")
        proc = subprocess.run([sys.executable, "-B", "-m", "ananta.rls"], input=json.dumps(item),
                              capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(json.loads(proc.stdout)["verdict"], "PROVED")


class GramInProofTrees(unittest.TestCase):
    def test_gram_child_of_cancel_proves_motzkin(self):
        basis, matrix = from_squares(MOTZKIN_SQUARES)
        tree = {"rule": "cancel", "multiplier": RADIUS, "of": gram_node(basis, matrix),
                "quotient": MOTZKIN}
        result = check_proof(problem(["x", "y"], MOTZKIN), tree)
        self.assertEqual(result["verdict"], "PROVED", result)

    def test_gram_node_composes_with_other_rules(self):
        basis, matrix = [(0,), (1,)], [[1, -1], [-1, 1]]
        tree = {"rule": "add", "of": [{"rule": "scale", "weight": [2, 1],
                                       "of": gram_node(basis, matrix)},
                                      {"rule": "const", "value": [1, 1]}]}
        goal = problem(["x"], [[[0], [3, 1]], [[1], [-4, 1]], [[2], [2, 1]]])
        self.assertEqual(check_proof(goal, tree)["verdict"], "PROVED")

    def test_indefinite_gram_node_names_its_path(self):
        basis, matrix = [(0,), (1,)], [[1, 2], [2, 1]]
        tree = {"rule": "add", "of": [{"rule": "const", "value": [1, 1]},
                                      gram_node(basis, matrix)]}
        goal = problem(["x"], [[[0], [2, 1]], [[1], [4, 1]], [[2], [1, 1]]])
        result = check_proof(goal, tree)
        self.assertEqual((result["rule"], result["path"]), ("gram.not_psd", "tree.of[1]"))
        self.assertLess(form_value(decoded(result["witness"]), matrix), 0)


if __name__ == "__main__":
    unittest.main()
