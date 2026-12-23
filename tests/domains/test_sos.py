"""RLS-Hard generators: determinism, kernel-checked ground truth and leak-free splits."""

import copy
import hashlib
import json
import random
import unittest
from fractions import Fraction

from ananta.domains import sos
from ananta.domains.algebra import evaluate, from_terms, monomials

FROM_BASES = ("A.proj", "A.affine", "B.sum", "B.product", "B.substitution", "C.robinson_proj",
              "C.robinson_affine", "D.near_boundary", "E.broken")


def rules(node):
    if isinstance(node, dict):
        found = {node["rule"]} if isinstance(node.get("rule"), str) else set()
        for value in node.values():
            found |= rules(value)
        return found
    if isinstance(node, list):
        return set().union(*map(rules, node)) if node else set()
    return set()


def cubes() -> sos.Base:
    """u^6 + v^6 + w^6, which is not a stored base. (u^2 + v^2 + w^2) times it is the sum of the
    squares of the nine quartic monomials that have an exponent of 3 or more."""
    basis = [m for m in monomials(3, 4) if sum(m) == 4]
    gram = [[Fraction(int(i == j and max(m) >= 3)) for j in range(len(basis))]
            for i, m in enumerate(basis)]
    form = {tuple(6 * (i == j) for j in range(3)): Fraction(1) for i in range(3)}
    return sos.Base.from_gram(form, basis, gram)


def difference() -> sos.Base:
    """(u^3 - v^3)^2, which is zero wherever u = v. (u^2 + v^2 + w^2) times it is the sum of the
    squares of u^3 - v^3 times each variable."""
    basis = [m for m in monomials(3, 4) if sum(m) == 4]
    slot = {m: i for i, m in enumerate(basis)}
    gram = [[Fraction(0)] * len(basis) for _ in basis]
    for i in range(3):
        signed = [(tuple(3 * (j == k) + (j == i) for j in range(3)), sign)
                  for k, sign in ((0, 1), (1, -1))]
        for left, a in signed:
            for right, b in signed:
                gram[slot[left]][slot[right]] += a * b
    form = {(6, 0, 0): Fraction(1), (3, 3, 0): Fraction(-2), (0, 6, 0): Fraction(1)}
    return sos.Base.from_gram(form, basis, gram)


def built(family, knobs, bases):
    """The first draw of `family` at `knobs` that its builder does not reject."""
    for attempt in range(sos.MAX_DRAWS):
        try:
            return sos.build(family, random.Random(f"{family}:{attempt}"), knobs, bases)
        except sos.Reject:
            continue
    raise AssertionError(f"{family} rejected every draw")


class Bases(unittest.TestCase):
    def test_builders_take_their_bases_from_the_mapping(self):
        base = cubes()
        given = dict.fromkeys(sos.BASES, base)
        own = (base.multiplied.statement, base.affine.statement)
        for name in FROM_BASES:
            with self.subTest(family=name):
                family = sos.FAMILIES[name]
                knobs = dict(family.knobs[0])
                problem, evidence, expect = built(name, knobs, given)
                stated = [record["statement"] for record in evidence["lemmas"]]
                self.assertTrue(stated and all(statement in own for statement in stated))
                item = sos.Item(family.tier, name, knobs, problem, evidence, expect)
                self.assertTrue(sos.verify(item))

    def test_a_false_shift_rejects_a_base_that_is_positive_at_its_planted_zero(self):
        given = dict.fromkeys(sos.BASES, cubes())
        knobs = sos.FAMILIES["E.false_shift"].knobs[0]
        for attempt in range(8):
            with self.subTest(attempt=attempt), self.assertRaises(sos.Reject):
                sos.build("E.false_shift", random.Random(attempt), dict(knobs), given)

    def test_a_draw_that_would_state_the_zero_polynomial_is_rejected(self):
        """A substitution that draws its two maps equal sends (u^3 - v^3)^2 to zero."""
        given = dict.fromkeys(sos.BASES, difference())
        knobs = sos.train_knobs("B.substitution")[0]
        zeros = 0
        for seed in range(600):
            try:
                problem, _, _ = sos.build("B.substitution", random.Random(seed), dict(knobs), given)
            except sos.Reject as reject:
                zeros += "zero" in str(reject)
            else:
                self.assertTrue(problem["terms"], seed)
        self.assertGreater(zeros, 0)

    def test_the_stored_bases_cannot_be_added_to(self):
        with self.assertRaises(TypeError):
            sos.BASES["cubes"] = cubes()

    def test_broken_trees_leave_the_stored_bases_as_they_were(self):
        before = copy.deepcopy(dict(sos.BASES))
        sos.generate(seed=0, per_family=len(sos.CORRUPTIONS), families=["E.broken"])
        self.assertEqual(dict(sos.BASES), before)


class Independence(unittest.TestCase):
    def test_an_edit_to_a_returned_item_changes_no_later_item(self):
        first, = sos.generate(seed=0, per_family=1, families=["A.affine"])
        kept = copy.deepcopy(first)
        for lemma in first.evidence["lemmas"]:
            lemma["statement"]["terms"].clear()
            lemma["proof"].clear()
        again, = sos.generate(seed=0, per_family=1, families=["A.affine"])
        self.assertEqual(again, kept)


class Generators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = sos.generate(seed=0, per_family=3)

    def test_same_seed_same_items_and_other_seed_differs(self):
        again = sos.generate(seed=0, per_family=3)
        self.assertEqual([i.record() for i in self.items], [i.record() for i in again])
        other = {i.id for i in sos.generate(seed=1, per_family=3)}
        self.assertLess(len(other & {i.id for i in self.items}), len(self.items) // 2)

    def test_items_serialize_and_round_trip(self):
        for item in self.items:
            record = json.loads(json.dumps(item.record()))
            self.assertEqual(sos.Item.parse(record), item)
        record = self.items[0].record()
        record["knobs"] = {**record["knobs"], "note": "edited"}
        with self.assertRaises(ValueError):
            sos.Item.parse(record)

    def test_every_tier_and_family_is_present(self):
        self.assertEqual({i.tier for i in self.items}, set("ABCDE"))
        self.assertEqual({i.family for i in self.items}, set(sos.FAMILIES))
        for item in self.items:
            self.assertTrue(item.knobs)

    def test_ground_truth_is_rechecked_by_the_kernel(self):
        for item in self.items:
            with self.subTest(item=item.id, family=item.family):
                self.assertTrue(sos.verify(item))

    def test_verify_rejects_tampered_problems(self):
        proved = [i for i in self.items if i.expect["verdict"] == "PROVED"]
        refuted = [i for i in self.items if i.expect["verdict"] == "REFUTED"]
        for item in proved[:5] + refuted[:5]:
            record = copy.deepcopy(item.record())
            del record["id"]
            terms = record["problem"]["terms"]
            origin = [0] * len(record["problem"]["variables"])
            constant = [t for t in terms if t[0] == origin]
            if constant:
                numerator, denominator = constant[0][1]
                constant[0][1] = [numerator + denominator * 1000, denominator]
            else:
                terms.insert(0, [origin, [1000, 1]])
            self.assertFalse(sos.verify(sos.Item.parse(record)))

    def test_multiplier_tiers_need_cancel(self):
        for item in self.items:
            if item.family in ("A.proj", "A.affine", "C.robinson_proj", "C.robinson_affine"):
                self.assertIn("cancel", rules(item.evidence), item.family)

    def test_tier_e_covers_refutations_and_rejected_trees(self):
        tier_e = [i for i in self.items if i.tier == "E"]
        refuted = [i for i in tier_e if i.expect["verdict"] == "REFUTED"]
        broken = [i for i in tier_e if i.expect["verdict"] == "UNKNOWN"]
        self.assertTrue(refuted and broken)
        for item in refuted:
            self.assertEqual(item.evidence["kind"], "counterexample")
        for item in broken:
            self.assertIn(item.expect["status"], {"INVALID", "MALFORMED", "RESOURCE_LIMIT"})

    def test_broken_trees_cover_every_corruption(self):
        broken = sos.generate(seed=0, per_family=len(sos.CORRUPTIONS), families=["E.broken"])
        self.assertEqual({i.knobs["corruption"] for i in broken}, set(sos.CORRUPTIONS))
        statuses = {i.expect["status"] for i in broken}
        self.assertEqual(statuses, {"INVALID", "MALFORMED", "RESOURCE_LIMIT"})

    def test_real_zero_traps_vanish_at_their_recorded_zeros(self):
        traps = [i for i in self.items if i.family == "D.real_zeros"]
        self.assertTrue(traps)
        for item in traps:
            target = from_terms(item.problem["terms"])
            for zero in item.knobs["zeros_at"]:
                self.assertEqual(evaluate(target, [Fraction(x) for x in zero]), 0)

    def test_near_boundary_eps_is_rational_and_ratio_recorded(self):
        for item in self.items:
            if item.family == "D.near_boundary":
                self.assertIsInstance(Fraction(item.knobs["eps"]), Fraction)
                self.assertIn("eps_ratio", item.knobs)


RECORDED_SEEDS = (0, 1, 2, 1000, 1001, 1002)
RECORDED = {
    "A.proj": "61fbec36cf06b31db42355c84516b962027f9c6c657d1cdd3e06d551b99e3aee",
    "A.affine": "1c0c765f8fbe6546376889b2d8812009f9dfa65d3943ff2c03b39e7094c06b20",
    "B.sum": "39bf3a2a519ed1a9d16121922d07fc38acc1bb829e761b112e5b3e73ed11d12c",
    "B.product": "2d447ec1cce7a03e5bb68dee760219c41e85d42a263640233df5209ab0ac0c14",
    "B.substitution": "36a49eb24535d5301322cc0b9e578de9a37baeabf621a8d19e683eb0b27976e2",
    "C.robinson_proj": "b03eddb71eb6f9695231be7cd0cd075a1f0baa253dba8df4d58391eb2e9377ff",
    "C.robinson_affine": "8be4b775e3a325df0b7fdfc74d22e87ca0efd84393946a4bd9f1c600a39c7faa",
    "C.planted_sparse": "590eabfaabefd79f9687263be8aa450a72a1dc2a8d62518161778d6dcbcfa984",
    "D.near_boundary": "32b18ecd6500cdfbe59a56c35ae2a1d2625a3db77db0bf0a5dcc9405ef00ccd4",
    "D.rational_weights": "985f406b4ce888d86b7c848a7a62beb2c3b03226ea88080cf592021914901fcd",
    "D.real_zeros": "59bfca662658b8d8b14344ba5fd647188e33a8c92bf62ddfb00085d564e1f7df",
    "E.false_shift": "22a2e5f91bc2266694465f70f62fa890b30ddbc42be3980e8f5a1b0e99b1b7c9",
    "E.broken": "e41384afa82ec0c34b62d4ff1d24ce234e4e51022f1061abd86616538c9b5609",
}


class Recorded(unittest.TestCase):
    def test_generate_returns_the_recorded_items_of_every_family(self):
        digests = {name: hashlib.sha256() for name in sos.FAMILIES}
        for seed in RECORDED_SEEDS:
            for item in sos.generate(seed, per_family=8):
                digests[item.family].update(item.id.encode())
        actual = {name: digest.hexdigest() for name, digest in digests.items()}
        changed = sorted(name for name in actual.keys() | RECORDED.keys()
                         if actual.get(name) != RECORDED.get(name))
        self.assertEqual(changed, [], "families whose items differ from the RLS-Hard records")


class Splits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = sos.generate(seed=0, per_family=4)
        cls.splits = sos.split(cls.items)

    def test_every_item_in_exactly_one_split(self):
        ids = [i.id for part in self.splits.values() for i in part]
        self.assertEqual(sorted(ids), sorted(i.id for i in self.items))
        self.assertEqual(len(ids), len(set(ids)))

    def test_held_out_families_never_appear_in_train(self):
        train = {i.family for i in self.splits["train"]}
        held = {i.family for i in self.splits["test_family"]}
        self.assertTrue(held)
        self.assertFalse(train & held)
        self.assertEqual(held, set(sos.HELD_OUT_FAMILIES))

    def test_knob_holdout_is_outside_train_range(self):
        knob, threshold = sos.KNOB_HOLDOUT
        train = [i.knobs[knob] for i in self.splits["train"] if knob in i.knobs]
        held = [i.knobs[knob] for i in self.splits["test_knob"]]
        self.assertTrue(held)
        self.assertLess(max(train), threshold)
        self.assertGreaterEqual(min(held), threshold)

    def test_train_knobs_are_the_knob_sets_split_keeps_in_train(self):
        for name, family in sos.FAMILIES.items():
            items = [sos.Item(family.tier, name, knobs, {}, {}, {}) for knobs in family.knobs]
            kept = [item.knobs for item in sos.split(items)["train"]]
            self.assertEqual(sos.train_knobs(name), kept, name)
        self.assertEqual(sos.train_knobs("C.robinson_affine"), [])
        self.assertEqual({knobs["vars"] for knobs in sos.train_knobs("A.affine")}, {2, 3})

    def test_a_train_knob_set_is_the_callers_to_change(self):
        sos.train_knobs("D.real_zeros")[0]["zeros_at"] = []
        self.assertNotIn("zeros_at", sos.train_knobs("D.real_zeros")[0])
        self.assertNotIn("zeros_at", sos.FAMILIES["D.real_zeros"].knobs[0])

    def test_manifest_hash_tracks_content(self):
        manifest = sos.manifest(self.items)
        self.assertEqual(manifest, sos.manifest(list(reversed(self.items))))
        changed = copy.deepcopy(self.items[0].record())
        del changed["id"]
        changed["knobs"]["note"] = "edited"
        edited = [sos.Item.parse(changed), *self.items[1:]]
        before = {k: v["sha256"] for k, v in manifest["splits"].items()}
        after = {k: v["sha256"] for k, v in sos.manifest(edited)["splits"].items()}
        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
