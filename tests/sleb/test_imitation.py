"""S0: generator certificates as v0 action paths, through tokens, back to kernel proofs."""

import unittest
from collections import Counter

from ananta.domains import sos
from ananta.rls import VERSION, check_request
from ananta.rls.statement import statement
from ananta.sleb import tokens
from ananta.sleb.actions import Divide, Step, Use, UseCancel, diagnose, evidence, replay
from ananta.sleb.imitation import FAMILIES, Unsupported, path
from ananta.sleb.library import Library, standard

SHAPES = {"A.proj": [UseCancel], "A.affine": [Use], "B.substitution": [Use],
          "B.product": [Divide, Use], "C.robinson_proj": [UseCancel], "C.robinson_affine": [Use]}


class RoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = standard()
        cls.items = sos.generate(seed=0, per_family=8, families=FAMILIES)

    def test_every_v0_certificate_rebuilds_a_proof_the_kernel_proves(self):
        for item in self.items:
            with self.subTest(family=item.family, id=item.id):
                claim = statement(item.problem)
                arity, goal = len(claim.variables), claim.target
                actions = path(item.evidence["tree"], arity, self.library)
                outcomes = replay(goal, arity, actions, self.library)
                self.assertEqual(len(outcomes), len(actions))
                self.assertTrue(all(isinstance(o, Step) and not o.dead for o in outcomes))
                diagnostic = None
                for action, outcome in zip(actions, outcomes, strict=True):
                    tokens.encode_state(self.library, goal, arity, diagnostic)
                    encoded = tokens.encode_action(action, arity)
                    self.assertEqual(tokens.decode_action(encoded, arity), action)
                    goal, diagnostic = outcome.rest, diagnose(outcome)
                request = {"version": VERSION, "problem": item.problem,
                           "evidence": evidence(outcomes, self.library)}
                self.assertEqual(check_request(request)["verdict"], "PROVED")

    def test_each_family_has_its_path_shape(self):
        for item in self.items:
            arity = len(item.problem["variables"])
            shape = [type(a) for a in path(item.evidence["tree"], arity, self.library)]
            expected = SHAPES.get(item.family, [Use] * len(item.knobs.get("bases", ())))
            self.assertEqual(shape, expected, item.family)
        self.assertEqual(Counter(i.family for i in self.items), Counter(dict.fromkeys(FAMILIES, 8)))

    def test_certificates_outside_the_action_language_are_unsupported(self):
        for family in ("C.planted_sparse", "D.near_boundary", "D.rational_weights"):
            item = sos.generate(seed=0, per_family=1, families=[family])[0]
            with self.subTest(family=family), self.assertRaises(Unsupported):
                path(item.evidence["tree"], len(item.problem["variables"]), self.library)

    def test_a_lemma_outside_the_library_is_unsupported(self):
        motzkin_only = Library(self.library.entries[:2])
        item = next(i for i in self.items
                    if i.family == "A.affine" and i.knobs["base"] == "choilam")
        with self.assertRaises(Unsupported):
            path(item.evidence["tree"], len(item.problem["variables"]), motzkin_only)
