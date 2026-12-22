"""Recursive positivity proofs: rule semantics, lemma replay and exact algebra."""

import json
import random
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

from ananta.rls import VERSION, check_proof, check_request, lemma_id


def problem(variables, terms):
    return {"kind": "forall_real_nonnegative", "variables": variables, "terms": terms}


def sq(terms):
    return {"rule": "sq", "factor": terms}


def const(value):
    return {"rule": "const", "value": list(value)}


def scale(weight, of):
    return {"rule": "scale", "weight": list(weight), "of": of}


def add(*of):
    return {"rule": "add", "of": list(of)}


def mul(*of):
    return {"rule": "mul", "of": list(of)}


def lemma(identifier, mapping):
    return {"rule": "lemma", "id": identifier, "map": mapping}


def cancel(multiplier, of, quotient):
    return {"rule": "cancel", "multiplier": multiplier, "of": of, "quotient": quotient}


X = [[[1, 0], [1, 1]]]
Y = [[[0, 1], [1, 1]]]
AMGM = problem(["a", "b"], [[[2, 0], [1, 1]], [[1, 1], [-2, 1]], [[0, 2], [1, 1]]])
AMGM_PROOF = sq([[[1, 0], [1, 1]], [[0, 1], [-1, 1]]])
AMGM_ID = lemma_id(AMGM)
QUARTIC_AMGM = problem(["x", "y"], [[[4, 0], [1, 1]], [[2, 2], [-2, 1]], [[0, 4], [1, 1]]])
TO_SQUARES = {"a": [[[2, 0], [1, 1]]], "b": [[[0, 2], [1, 1]]]}
MOTZKIN = problem(["x", "y"], [[[4, 2], [1, 1]], [[2, 4], [1, 1]], [[2, 2], [-3, 1]],
                               [[0, 0], [1, 1]]])
MOTZKIN_TIMES_RADIUS = add(
    sq([[[2, 1], [1, 1]], [[0, 1], [-1, 1]]]),
    sq([[[1, 2], [1, 1]], [[1, 0], [-1, 1]]]),
    sq([[[2, 2], [1, 1]], [[0, 0], [-1, 1]]]),
    scale((1, 4), sq([[[1, 3], [1, 1]], [[3, 1], [-1, 1]]])),
    scale((3, 4), sq([[[1, 3], [1, 1]], [[3, 1], [1, 1]], [[1, 1], [-2, 1]]])),
)
RADIUS = add(const((1, 1)), sq(X), sq(Y))


def verdict(result):
    return result["verdict"], result["status"], result["rule"]


class ProofRules(unittest.TestCase):
    def test_flat_certificate_is_a_tree(self):
        goal = problem(["x"], [[[2], [1, 2]], [[1], [-1, 1]], [[0], [1, 2]]])
        tree = scale((1, 2), sq([[[1], [1, 1]], [[0], [-1, 1]]]))
        self.assertEqual(verdict(check_proof(goal, tree)),
                         ("PROVED", "CHECKED", "proof.exact_identity"))

    def test_products_and_constants(self):
        goal = problem(["x", "y"], [[[2, 2], [1, 1]], [[0, 0], [3, 1]]])
        result = check_proof(goal, add(mul(sq(X), sq(Y)), const((3, 1))))
        self.assertEqual((result["verdict"], result["dependencies"]), ("PROVED", []))

    def test_lemma_instance_reports_its_dependency(self):
        bundle = [{"id": AMGM_ID, "statement": AMGM, "proof": AMGM_PROOF}]
        result = check_proof(QUARTIC_AMGM, lemma(AMGM_ID, TO_SQUARES), bundle)
        self.assertEqual((result["verdict"], result["dependencies"]), ("PROVED", [AMGM_ID]))

    def test_dependencies_are_transitive(self):
        quartic_id = lemma_id(QUARTIC_AMGM)
        bundle = [{"id": AMGM_ID, "statement": AMGM, "proof": AMGM_PROOF},
                  {"id": quartic_id, "statement": QUARTIC_AMGM,
                   "proof": lemma(AMGM_ID, TO_SQUARES)}]
        goal = problem(["t"], [[[4], [1, 1]], [[2], [-2, 1]], [[0], [1, 1]]])
        tree = lemma(quartic_id, {"x": [[[1], [1, 1]]], "y": [[[0], [1, 1]]]})
        result = check_proof(goal, tree, bundle)
        self.assertEqual(result["verdict"], "PROVED")
        self.assertEqual(sorted(result["dependencies"]), sorted([AMGM_ID, quartic_id]))

    def test_positive_multiplier_proves_motzkin(self):
        tree = cancel(RADIUS, MOTZKIN_TIMES_RADIUS, MOTZKIN["terms"])
        self.assertEqual(verdict(check_proof(MOTZKIN, tree)),
                         ("PROVED", "CHECKED", "proof.exact_identity"))


class ProofRejections(unittest.TestCase):
    def test_negative_weight_and_constant_name_their_node(self):
        goal = problem(["x", "y"], [])
        for tree, rule, path in (
            (add(sq(X), scale((-1, 1), sq(X))), "proof.negative_weight", "tree.of[1]"),
            (add(const((1, 1)), const((-1, 1))), "proof.negative_constant", "tree.of[1]"),
        ):
            result = check_proof(goal, tree)
            self.assertEqual(verdict(result), ("UNKNOWN", "INVALID", rule))
            self.assertEqual(result["path"], path)

    def test_identity_mismatch_returns_exact_residual(self):
        goal = problem(["x", "y"], [[[2, 0], [1, 1]], [[0, 2], [1, 1]]])
        result = check_proof(goal, sq(X))
        self.assertEqual(verdict(result), ("UNKNOWN", "INVALID", "proof.identity_mismatch"))
        self.assertEqual((result["path"], result["residual"]), ("tree", [[[0, 2], [1, 1]]]))

    def test_false_lemma_cannot_be_used(self):
        false = problem(["a", "b"], [[[1, 1], [1, 1]]])
        bundle = [{"id": lemma_id(false), "statement": false, "proof": AMGM_PROOF}]
        goal = problem(["x", "y"], [[[2, 2], [1, 1]]])
        result = check_proof(goal, lemma(lemma_id(false), TO_SQUARES), bundle)
        self.assertEqual(verdict(result), ("UNKNOWN", "INVALID", "proof.identity_mismatch"))
        self.assertEqual(result["path"], "lemmas[0].proof")

    def test_lemmas_only_see_earlier_lemmas(self):
        circular = [{"id": AMGM_ID, "statement": AMGM, "proof": lemma(AMGM_ID, {
            "a": [[[1, 0], [1, 1]]], "b": [[[0, 1], [1, 1]]]})}]
        result = check_proof(QUARTIC_AMGM, lemma(AMGM_ID, TO_SQUARES), circular)
        self.assertEqual(verdict(result), ("UNKNOWN", "INVALID", "proof.unknown_lemma"))
        self.assertEqual(check_proof(QUARTIC_AMGM, lemma(AMGM_ID, TO_SQUARES))["rule"],
                         "proof.unknown_lemma")

    def test_lemma_ids_bind_statements(self):
        tampered = dict(AMGM, terms=AMGM["terms"][:2])
        bundle = [{"id": AMGM_ID, "statement": tampered, "proof": AMGM_PROOF}]
        result = check_proof(QUARTIC_AMGM, lemma(AMGM_ID, TO_SQUARES), bundle)
        self.assertEqual(result["status"], "MALFORMED")
        duplicate = [{"id": AMGM_ID, "statement": AMGM, "proof": AMGM_PROOF}] * 2
        self.assertEqual(check_proof(QUARTIC_AMGM, lemma(AMGM_ID, TO_SQUARES), duplicate)["status"],
                         "MALFORMED")

    def test_substitution_maps_each_lemma_variable_once(self):
        bundle = [{"id": AMGM_ID, "statement": AMGM, "proof": AMGM_PROOF}]
        for mapping in ({"a": TO_SQUARES["a"]}, dict(TO_SQUARES, c=X)):
            result = check_proof(QUARTIC_AMGM, lemma(AMGM_ID, mapping), bundle)
            self.assertEqual(verdict(result), ("UNKNOWN", "INVALID", "proof.bad_substitution"))

    def test_cancel_needs_strict_multiplier_and_exact_quotient(self):
        loose = cancel(add(sq(X), sq(Y)), MOTZKIN_TIMES_RADIUS, MOTZKIN["terms"])
        result = check_proof(MOTZKIN, loose)
        self.assertEqual(verdict(result), ("UNKNOWN", "INVALID", "proof.multiplier_not_strict"))
        self.assertEqual(result["path"], "tree.multiplier")
        wrong = cancel(RADIUS, MOTZKIN_TIMES_RADIUS, MOTZKIN["terms"][:3])
        result = check_proof(MOTZKIN, wrong)
        self.assertEqual(verdict(result), ("UNKNOWN", "INVALID", "proof.quotient_mismatch"))

    def test_malformed_trees(self):
        goal = problem(["x"], [])
        for tree in ({"rule": "sq"}, {"rule": "cube", "factor": []}, [], {"rule": "add", "of": []},
                     {"rule": "sq", "factor": [], "extra": 1},
                     {"rule": "lemma", "id": "abc", "map": {}},
                     scale((1, 0), sq([]))):
            with self.subTest(tree=tree):
                self.assertEqual(check_proof(goal, tree)["status"], "MALFORMED")

    def test_resource_limits_abstain(self):
        goal = problem(["x"], [])
        deep = sq([])
        for _ in range(40):
            deep = scale((1, 1), deep)
        power = problem(["a"], [[[64], [1, 1]]])
        power_id = lemma_id(power)
        spread = [[[int(i == k) for i in range(4)], [1, 1]] for k in range(4)]
        bundle = [{"id": power_id, "statement": power,
                   "proof": sq([[[32], [1, 1]]])}]
        wide = problem(["p", "q", "r", "s"], [])
        for request_goal, tree, lemmas in ((goal, deep, ()),
                                           (wide, lemma(power_id, {"a": spread}), bundle),
                                           (goal, sq([]), bundle * 65)):
            result = check_proof(request_goal, tree, lemmas)
            self.assertEqual((result["verdict"], result["status"]), ("UNKNOWN", "RESOURCE_LIMIT"))


def poly(terms, at):
    total = Fraction(0)
    for powers, (num, den) in terms:
        value = Fraction(num, den)
        for x, p in zip(at, powers, strict=True):
            value *= x ** p
        total += value
    return total


def value_at(node, point, statements):
    """Evaluate the polynomial a proof node concludes at an exact point, without expansion."""
    rule = node["rule"]
    if rule == "sq":
        return poly(node["factor"], point) ** 2
    if rule == "const":
        return Fraction(*node["value"])
    if rule == "scale":
        return Fraction(*node["weight"]) * value_at(node["of"], point, statements)
    if rule == "add":
        return sum(value_at(child, point, statements) for child in node["of"])
    if rule == "mul":
        result = Fraction(1)
        for child in node["of"]:
            result *= value_at(child, point, statements)
        return result
    if rule == "lemma":
        statement = statements[node["id"]]
        inner = [poly(node["map"][name], point) for name in statement["variables"]]
        return poly(statement["terms"], inner)
    raise AssertionError(rule)


class ProofAlgebra(unittest.TestCase):
    def test_expansion_agrees_with_pointwise_semantics(self):
        rng = random.Random(2718)
        names = ["x", "y", "z"]
        statements = {AMGM_ID: AMGM}
        bundle = [{"id": AMGM_ID, "statement": AMGM, "proof": AMGM_PROOF}]

        monomials = [[i, j, k] for i in range(3) for j in range(3) for k in range(3)]

        def factor():
            return [[powers, [rng.randint(-3, 3) or 1, rng.randint(1, 3)]]
                    for powers in rng.sample(monomials, rng.randint(1, 3))]

        def leaf():
            kind = rng.choice(["sq", "const", "lemma"])
            if kind == "sq":
                return sq(factor())
            if kind == "const":
                return const((rng.randint(0, 5), rng.randint(1, 4)))
            return lemma(AMGM_ID, {"a": factor(), "b": factor()})

        def tree(depth):
            kind = rng.choice(["leaf", "scale", "add", "mul"]) if depth else "leaf"
            if kind == "leaf":
                return leaf()
            if kind == "scale":
                return scale((rng.randint(0, 5), rng.randint(1, 4)), tree(depth - 1))
            if kind == "add":
                return add(*(tree(depth - 1) for _ in range(rng.randint(2, 3))))
            return mul(leaf(), leaf())

        for _ in range(150):
            node = tree(3)
            mismatch = check_proof(problem(names, []), node, bundle)
            self.assertIn(mismatch["rule"], ("proof.identity_mismatch", "proof.exact_identity"))
            concluded = [[powers, [-num, den]]
                         for powers, (num, den) in mismatch.get("residual", [])]
            for _ in range(3):
                point = [Fraction(rng.randint(-4, 4), rng.randint(1, 3)) for _ in names]
                self.assertEqual(poly(concluded, point), value_at(node, point, statements))
            self.assertEqual(check_proof(problem(names, concluded), node, bundle)["verdict"],
                             "PROVED")


class ProofProtocol(unittest.TestCase):
    def test_cli_agrees_with_api(self):
        bundle = [{"id": AMGM_ID, "statement": AMGM, "proof": AMGM_PROOF}]
        request = {"version": VERSION, "problem": QUARTIC_AMGM,
                   "evidence": {"kind": "proof", "lemmas": bundle,
                                "tree": lemma(AMGM_ID, TO_SQUARES)}}
        proc = subprocess.run([sys.executable, "-B", "-m", "ananta.rls"],
                              input=json.dumps(request).encode(), capture_output=True,
                              cwd=Path(__file__).resolve().parents[1])
        self.assertEqual((proc.returncode, proc.stderr), (0, b""))
        self.assertEqual(json.loads(proc.stdout), check_request(request))


if __name__ == "__main__":
    unittest.main()
