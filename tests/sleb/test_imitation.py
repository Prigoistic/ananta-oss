"""S0: generator certificates as v0 action paths, through tokens, back to kernel proofs."""

import itertools
import unittest
from collections import Counter
from fractions import Fraction

from ananta.domains import sos
from ananta.domains.algebra import add_node, const_node, lemma_node, linear, mul_node, sq
from ananta.rls import VERSION, check_request
from ananta.rls.polynomial import Budget, compose, scale
from ananta.rls.statement import Statement, statement
from ananta.sleb import tokens
from ananta.sleb.actions import Divide, Step, Use, UseCancel, diagnose, evidence, replay
from ananta.sleb.imitation import FAMILIES, Unsupported, path
from ananta.sleb.library import Library, entry, graded, standard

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
                outcomes = replay(claim, actions, self.library)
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


def form(terms: dict) -> dict:
    return {power: Fraction(coefficient) for power, coefficient in terms.items()}


COUPLED = {
    "signs flip only together": form({(2, 0): 1, (1, 1): 2, (0, 2): 1}),
    "a quarter turn, x to -y and y to x": form({(4, 0): 1, (3, 1): 1, (1, 3): -1, (0, 4): 1}),
    "x to -y, y to z and z to x": form({(4, 0, 0): 1, (0, 4, 0): 1, (0, 0, 4): 1,
                                           (3, 1, 0): 1, (0, 3, 1): -1, (1, 0, 3): -1}),
}


class OneLabelPerGoal(unittest.TestCase):
    """Certificates that differ by a symmetry of the lemma prove one goal, so they are one path."""

    def setUp(self):
        self.library = standard()

    def assert_one_label_per_goal(self, lemma, library, every_maps, arity):
        goals, labels = set(), set()
        for maps in every_maps:
            tree = lemma_node(lemma.id, dict(zip(lemma.variables, maps, strict=True)))
            [action] = path(tree, arity, library)
            goal = compose(lemma.target, list(maps), arity, Budget())
            self.assertEqual(compose(lemma.target, list(action.maps), arity, Budget()), goal)
            goals.add(tuple(sorted(goal.items())))
            labels.add(str(action))
        self.assertEqual(len(labels), len(goals))

    def test_every_small_affine_goal_of_the_named_lemmas(self):
        rows = [linear(row, 2) for row in itertools.product((-1, 0, 1), repeat=3) if any(row[:2])]
        for slot in (1, 3, 5):
            with self.subTest(slot=slot):
                self.assert_one_label_per_goal(self.library.entries[slot], self.library,
                                               itertools.product(rows, repeat=2), 2)

    def test_every_signed_reordering_of_any_form(self):
        images = [linear(row, 3) for row in ([1, -2, 0, 1], [-1, 0, 1, 2], [0, 1, 1, -1])]
        coupled = [entry({"id": name, "proof": {}, "statement": Statement(
            ("x", "y", "z")[:len(next(iter(target)))], target).record()})
            for name, target in COUPLED.items()]
        for lemma in (*self.library.entries, *coupled):
            size = len(lemma.variables)
            turns = [tuple(scale(images[i], Fraction(sign)) for i, sign in zip(order, signs,
                                                                               strict=True))
                     for order in itertools.permutations(range(size))
                     for signs in itertools.product((1, -1), repeat=size)]
            with self.subTest(lemma=lemma.id):
                self.assert_one_label_per_goal(lemma, Library((lemma,)) if lemma in coupled
                                               else self.library, turns, 3)

    def test_a_product_does_not_depend_on_how_its_squares_are_written(self):
        one, other = linear([1, -2, 1], 2), linear([-1, 0, 2], 2)
        maps = {"a": linear([1, 1, 0], 2), "b": linear([0, 1, 1], 2)}
        image = lemma_node(self.library.entries[1].id, maps)
        products = [mul_node(image, add_node(const_node(1), sq(scale(first, Fraction(s))),
                                             sq(scale(second, Fraction(t)))))
                    for first, second in ((one, other), (other, one)) for s in (1, -1)
                    for t in (1, -1)]
        found = [path(tree, 2, self.library) for tree in products]
        self.assertEqual(found, found[:1] * 8)

    def test_every_free_sign_makes_the_first_term_positive(self):
        for item in sos.generate(seed=1, per_family=8, families=FAMILIES):
            for action in path(item.evidence["tree"], len(item.problem["variables"]), self.library):
                for poly in action.squares if isinstance(action, Divide) else action.maps:
                    self.assertGreater(poly[max(poly, key=graded)], 0, item.family)
