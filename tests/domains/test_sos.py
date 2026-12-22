"""RLS-Hard generators: determinism, kernel-checked ground truth and leak-free splits."""

import copy
import json
import unittest
from fractions import Fraction

from ananta.domains import sos
from ananta.domains.algebra import evaluate, from_terms


def rules(node):
    if isinstance(node, dict):
        found = {node["rule"]} if isinstance(node.get("rule"), str) else set()
        for value in node.values():
            found |= rules(value)
        return found
    if isinstance(node, list):
        return set().union(*map(rules, node)) if node else set()
    return set()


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
