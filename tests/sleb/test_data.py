"""Training data: every example is checked against what its own tokens show."""

import hashlib
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
from unittest import mock

from ananta.domains import sos
from ananta.domains.algebra import add_node, cancel_node, const_node, lemma_node, mul_node, sq
from ananta.rls import check_request
from ananta.rls.polynomial import add, scale
from ananta.rls.statement import KIND, Statement, statement
from ananta.sleb import actions, data, imitation, synthetic, tokens
from ananta.sleb.actions import Divide, Step, Use, UseCancel, diagnose, extend
from ananta.sleb.library import Library, entry
from ananta.sleb.steps import Fill, Open, Partial, Walk

TRAIN_FAMILIES = ("A.proj", "A.affine", "B.sum", "B.product", "B.substitution")
ARM_FAMILIES = ("A.affine", "A.proj")
ARMS = ("T", "H", "F")
NONE: frozenset[str] = frozenset()
SHAPES = {(UseCancel,): "A.proj", (Divide, Use): "B.product", (Use, Use): "B.sum",
          (Use, Use, Use): "B.sum"}


def lemma_ids(*names) -> set[str]:
    return {lemma.id for name in names
            for lemma in (sos.BASES[name].multiplied, sos.BASES[name].affine)}


NAMED = lemma_ids(*sos.TRAIN_FORMS)
ROBINSON = lemma_ids("robinson")


def claim_of(spelled: list[str]) -> Statement:
    colon = spelled.index(":")
    names = tuple(spelled[:colon])
    return Statement(names, tokens.decode_poly(spelled[colon + 1:], names))


def opening(example: data.Example) -> tuple[str, ...]:
    """The library and the goal, which the rows of every stream and arm start with."""
    end = next(at for at, token in enumerate(example.tokens) if token in ("[DIAG]", "[OBL]"))
    return example.tokens[:end]


@cache
def problem_of(opening: tuple[str, ...]) -> tuple[Library, Statement]:
    """The library, which holds its lemmas' statements and no proofs, and the goal as a claim."""
    lib, goal = opening.index("[LIB]"), opening.index("[GOAL]")
    lemmas: list[list[str]] = []
    for token in opening[lib + 1:goal]:
        if token in tokens.SLOTS:
            lemmas.append([])
        else:
            lemmas[-1].append(token)
    stated = [claim_of(spelled) for spelled in lemmas]
    library = Library(tuple(entry({"id": claim.identifier(), "statement": claim.record(),
                                   "proof": {}}) for claim in stated))
    return library, claim_of(list(opening[goal + 1:]))


def state_of(example: data.Example) -> tuple[str, ...]:
    """The tokens before the only action of an example."""
    ((start, _),) = example.spans
    return example.tokens[:start]


@cache
def read(example: data.Example):
    """What the tokens of an example with one action say: the library and the goal as
    `problem_of` has them, the diagnostic's tokens and the action."""
    library, claim = problem_of(opening(example))
    ((start, end),) = example.spans
    shown = example.tokens[example.tokens.index("[DIAG]") + 1:start - 1]
    action = tokens.decode_action(list(example.tokens[start:end]), len(claim.variables))
    return library, claim, list(shown), action


def steps_of(example: data.Example) -> list[Open | Fill]:
    """The steps that a transcript holds."""
    arity = len(problem_of(opening(example))[1].variables)
    return [tokens.decode_step(list(example.tokens[start:end]), arity)
            for start, end in example.spans]


def transcript(whole: data.Example, visible: bool) -> data.Example:
    """The small steps that add up to a flat example's action, each after its obligation, in the
    spelling that data and search share."""
    library, claim, _, action = read(whole)
    arity = len(claim.variables)
    walk = Walk(claim, library)
    spelled = tokens.encode_problem(library, claim.target, arity)
    for filled, step in enumerate(imitation.steps(certificate([action], library), arity, library,
                                                  walk.order)):
        spelled += tokens.encode_obligation(walk.shown(filled), arity, visible)
        spelled += tokens.encode_action(step, arity)
    return data.Example(whole.family, tuple(spelled))


def items(examples) -> list[list[data.Example]]:
    """Examples grouped by item: an item's first state is the one that shows no diagnostic."""
    grouped: list[list[data.Example]] = []
    for example in examples:
        if read(example)[2] == ["none"]:
            grouped.append([])
        grouped[-1].append(example)
    return grouped


def goal(example) -> str:
    """The key of the goal that an example's state shows."""
    return data.problem_key(read(example)[1].record())


def key(item) -> str:
    return goal(item[0])


def stated(variables, terms) -> dict:
    """A problem record from (power, integer coefficient) pairs."""
    return {"kind": KIND, "variables": list(variables),
            "terms": [[list(power), [value, 1]] for power, value in terms]}


def disguised(claim: Statement) -> dict:
    """The problem of `claim` as another statement: its variables in reverse order, the first of
    them negated, after one more that the polynomial never uses."""
    record = claim.record()
    return {**record, "variables": [f"y{place}" for place in range(len(claim.variables) + 1)],
            "terms": [[[0, *reversed(power)], [(-1) ** power[0] * numerator, denominator]]
                      for power, (numerator, denominator) in record["terms"]]}


def outline(item) -> tuple[str, int, int]:
    """What an item shows of the family and knob set it was drawn with: its family, its goal's
    number of variables and its number of steps."""
    return item[0].family, len(read(item[0])[1].variables), len(item)


def cited(item) -> set[int]:
    """The lemma pairs, by position in the library, that an item's actions cite."""
    path = [read(example)[3] for example in item]
    return {action.slot // 2 for action in path if not isinstance(action, Divide)}


def named(item) -> list[bool]:
    """Whether each lemma pair of an item's library is a named one."""
    entries = read(item[0])[0].entries
    return [multiplied.id in NAMED for multiplied in entries[::2]]


def shaped(item) -> str:
    """The train family whose certificates have the shape of an item's path: its kinds of step,
    and for a lone use whether its maps are affine."""
    path = [read(example)[3] for example in item]
    kinds = tuple(map(type, path))
    if kinds != (Use,):
        return SHAPES[kinds]
    affine = all(sum(power) <= 1 for poly in path[0].maps for power in poly)
    return "A.affine" if affine else "B.substitution"


def certificate(path, library) -> dict:
    """A proof tree in the shape the generators write, for the actions of one item."""
    factor, images = None, []
    for action in path:
        if isinstance(action, Divide):
            factor = add_node(const_node(1), *map(sq, action.squares))
            continue
        lemma = library.entries[action.slot]
        image = lemma_node(lemma.id, dict(zip(lemma.variables, action.maps, strict=True)))
        images.append(cancel_node(const_node(1), image, {}) if isinstance(action, UseCancel)
                      else image)
    tree = add_node(*images)
    return mul_node(tree, factor) if factor else tree


def flat(seed: int, index: int, items: int, exclude=NONE, banned=NONE) -> list[data.Example]:
    return data.arm_chunk("F", seed, index, items, exclude, banned)


def typed(seed: int, index: int, items: int, exclude=NONE, banned=NONE) -> list[data.Example]:
    return data.arm_chunk("T", seed, index, items, exclude, banned)


class WholeActions:
    """What S1's stream and the redesign's flat arm share: examples of one whole action each."""

    draw: staticmethod
    families: tuple[str, ...]

    @classmethod
    def setUpClass(cls):
        cls.examples = cls.draw(0, 0, 60)
        cls.items = items(cls.examples)
        cls.sample = [*cls.items, *items(cls.draw(0, 1, 60))]

    def test_a_chunk_holds_every_step_of_as_many_items_as_asked(self):
        self.assertEqual(len(self.items), 60)
        self.assertEqual(self.draw(0, 0, 0), [])
        for example in self.examples:
            self.assertLessEqual(len(example.tokens), tokens.CONTEXT)
            ((start, end),) = example.spans
            self.assertEqual(example.tokens[start - 1], "[ACT]")
            self.assertEqual(end, len(example.tokens))

    def test_every_action_does_to_its_goal_what_the_next_state_shows(self):
        """A closing step needs the lemmas' proofs, which tokens do not hold. So an item's last
        action is applied to its goal plus one, of which it must leave exactly one."""
        for item in self.items:
            library, claim, _, _ = read(item[0])
            arity = len(claim.variables)
            first = tokens.encode_state(library, claim.target, arity)
            self.assertEqual(tuple(first), state_of(item[0]))
            for example, following in zip(item, [*item[1:], None], strict=True):
                _, claim, _, action = read(example)
                if following is None:
                    one = {(0,) * arity: Fraction(1)}
                    raised = Statement(claim.variables, add(claim.target, one))
                    step = extend(raised, [], action, library)
                    self.assertIsInstance(step, Step)
                    self.assertEqual(step.rest, one)
                else:
                    step = extend(claim, [], action, library)
                    self.assertIsInstance(step, Step)
                    shown = tokens.encode_state(library, step.rest, arity, diagnose(step))
                    self.assertEqual(tuple(shown), state_of(following))

    def test_every_label_is_the_one_imitation_gives_its_goal(self):
        for item in self.items:
            library, claim, _, _ = read(item[0])
            path = [read(example)[3] for example in item]
            tree = certificate(path, library)
            self.assertEqual(imitation.path(tree, len(claim.variables), library), path)

    def test_a_library_holds_three_pairs_each_multiplied_then_affine(self):
        for item in self.items:
            entries = read(item[0])[0].entries
            self.assertEqual([lemma.variables for lemma in entries],
                             [sos.HOMOGENEOUS, sos.AFFINE] * 3)
            for multiplied, affine in zip(entries[::2], entries[1::2], strict=True):
                self.assertEqual(sos.dehomogenized(multiplied.base), affine.target)

    def test_every_example_carries_the_family_its_items_path_has_the_shape_of(self):
        for item in self.items:
            self.assertEqual({example.family for example in item}, {shaped(item)})

    def test_each_family_has_goals_of_its_train_sizes_and_of_no_held_out_size(self):
        for family in self.families:
            sizes = {len(read(item[0])[1].variables) for item in self.sample
                     if item[0].family == family}
            self.assertEqual(sizes, {2} if family == "A.proj" else {2, 3}, family)

    def test_no_library_holds_a_robinson_lemma(self):
        for example in self.examples:
            self.assertFalse({lemma.id for lemma in read(example)[0].entries} & ROBINSON)

    def test_every_family_appears_on_named_and_on_synthetic_bases(self):
        self.assertEqual({item[0].family for item in self.sample}, set(self.families))
        for family in self.families:
            mine = [item for item in self.sample if item[0].family == family]
            kinds = {named(item)[pair] for item in mine for pair in cited(item)}
            self.assertEqual(kinds, {True, False}, family)

    def test_a_cited_base_is_a_named_one_about_half_of_the_time(self):
        """A fair coin leaves these bounds once in 3,000 samples of 120 cited bases, the fewest
        here, and a coin that lands on named three times in four stays inside them once in 64."""
        kinds = [named(item)[pair] for item in self.sample for pair in cited(item)]
        self.assertGreaterEqual(len(kinds), 120)
        self.assertLess(len(kinds) / 3, sum(kinds))
        self.assertLess(sum(kinds), 2 * len(kinds) / 3)

    def test_distractors_are_named_and_synthetic_and_any_pair_may_be_the_cited_one(self):
        spare = {named(item)[pair] for item in self.items
                 for pair in range(3) if pair not in cited(item)}
        self.assertEqual(spare, {True, False})
        self.assertEqual(set().union(*map(cited, self.items)), {0, 1, 2})


class S1Stream(WholeActions, unittest.TestCase):
    draw, families = staticmethod(data.chunk), TRAIN_FAMILIES

    def test_the_families_are_the_registered_ones_in_their_order(self):
        self.assertEqual(data.FAMILIES, TRAIN_FAMILIES)

    def test_a_sum_repeats_a_lemma_pair_just_where_its_knob_set_repeats_a_name(self):
        written = {tuple(map(knobs["bases"].index, knobs["bases"]))
                   for knobs in sos.train_knobs("B.sum")}
        drawn = set()
        for item in self.sample:
            if item[0].family == "B.sum":
                pairs = [read(example)[3].slot // 2 for example in item]
                drawn.add(tuple(map(pairs.index, pairs)))
        self.assertEqual(drawn, written)

    def test_the_stream_is_still_the_one_that_s1_trained_on(self):
        """The registered run can be drawn again only while every item, token and action of its
        chunks stays as it was. This is what its own revision gives for these two."""
        rows = [[example.family, example.tokens, example.spans]
                for index in (0, 177) for example in data.chunk(0, index, 12)]
        self.assertEqual(hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
                         "c493b1f26c97ceacf770c67ed0d49848fb863443dceb51ca83fe99c2d1f3b8ff")


class FlatArm(WholeActions, unittest.TestCase):
    draw, families = staticmethod(flat), ARM_FAMILIES

    def test_each_item_is_one_example_and_each_family_has_about_half_of_the_items(self):
        self.assertEqual(set(map(len, self.sample)), {1})
        affine = sum(item[0].family == "A.affine" for item in self.sample)
        self.assertTrue(len(self.sample) / 3 < affine < 2 * len(self.sample) / 3, affine)


class Purity:
    """What makes a chunk a function of its arguments, for either stream."""

    draw: staticmethod
    source: str

    def test_same_arguments_same_list_and_other_chunks_share_no_example(self):
        first = self.draw(3, 0, 8)
        self.assertEqual(self.draw(3, 0, 8), first)
        for other in (self.draw(3, 1, 8), self.draw(4, 0, 8)):
            self.assertFalse(set(other) & set(first))

    def test_chunks_at_other_seeds_or_indices_share_no_example(self):
        drawn_at: dict[data.Example, tuple[int, int]] = {}
        for place in (*product(range(3), repeat=2), (1, 23), (12, 3)):
            for example in self.draw(*place, 2):
                self.assertEqual(drawn_at.setdefault(example, place), place)

    def test_a_new_process_with_another_hash_seed_draws_the_same_chunk(self):
        """This process has drawn another chunk first, and the new process has drawn none."""
        draw = f"from ananta.sleb import data; print({self.source})"
        self.draw(2, 1, 2)
        here = f"{self.draw(2, 0, 12)}\n"
        for hash_seed in ("1", "2"):
            proc = subprocess.run([sys.executable, "-B", "-c", draw], capture_output=True,
                                  text=True, cwd=Path(__file__).resolve().parents[2],
                                  env={**os.environ, "PYTHONHASHSEED": hash_seed})
            self.assertEqual((proc.returncode, proc.stderr), (0, ""))
            self.assertEqual(proc.stdout, here, hash_seed)

    def test_chunk_neither_moves_nor_reads_the_global_generator(self):
        self.addCleanup(random.setstate, random.getstate())
        random.seed(1)
        state = random.getstate()
        first = self.draw(3, 0, 4)
        self.assertEqual(random.getstate(), state)
        random.seed(2)
        self.assertEqual(self.draw(3, 0, 4), first)

    def test_chunks_drawn_together_on_threads_are_the_chunks_drawn_alone(self):
        alone = [self.draw(5, index, 6) for index in range(4)]
        with ThreadPoolExecutor(4) as pool:
            together = list(pool.map(lambda index: self.draw(5, index, 6), range(4)))
        self.assertEqual(together, alone)


class S1Purity(Purity, unittest.TestCase):
    draw, source = staticmethod(data.chunk), "data.chunk(2, 0, 12)"


class ArmPurity(Purity, unittest.TestCase):
    draw = staticmethod(typed)
    source = "data.arm_chunk('T', 2, 0, 12, frozenset(), frozenset())"


class Redraws(unittest.TestCase):
    """A fault, once, on the draw that gives a chunk its first item. The item is drawn again and
    no other item changes."""

    @classmethod
    def setUpClass(cls):
        cls.plain = items(data.chunk(6, 0, 3))
        cls.stated = key(cls.plain[0])

    def assert_only_the_first_item_is_redrawn(self, module, name, fault):
        with mock.patch.object(module, name, fault):
            found = items(data.chunk(6, 0, 3))
        self.assertEqual(len(found), 3)
        self.assertFalse(set(found[0]) & set(self.plain[0]))
        self.assertEqual(found[1:], self.plain[1:])
        return found

    def test_a_path_the_kernel_has_no_room_to_prove_gives_no_examples(self):
        refused = []

        def no_room_once(request):
            if not refused and data.problem_key(request["problem"]) == self.stated:
                refused.append(request)
                return {"verdict": "UNKNOWN", "status": "RESOURCE_LIMIT", "rule": "request.limit"}
            return check_request(request)

        self.assert_only_the_first_item_is_redrawn(actions, "check_request", no_room_once)

    def test_an_action_past_its_room_gives_no_examples(self):
        first, encode_action = read(self.plain[0][0])[3], tokens.encode_action
        refused = []

        def overflow_once(action, arity):
            if not refused and action == first:
                refused.append(action)
                raise tokens.Overflow("the action takes 65 tokens and 64 fit")
            return encode_action(action, arity)

        self.assert_only_the_first_item_is_redrawn(tokens, "encode_action", overflow_once)

    def assert_a_shifted_problem_is_redrawn(self, shift):
        """`sos.build` hands out the first item's certificate with its problem plus `shift`. No
        item may state that problem."""
        shifted, build = [], sos.build

        def shifted_once(family, rng, knobs, bases):
            problem, evidence, expect = build(family, rng, knobs, bases)
            if not shifted and data.problem_key(problem) == self.stated:
                claim = statement(problem)
                constant = {(0,) * len(claim.variables): Fraction(shift)}
                problem = Statement(claim.variables, add(claim.target, constant)).record()
                shifted.append(data.problem_key(problem))
            return problem, evidence, expect

        found = self.assert_only_the_first_item_is_redrawn(sos, "build", shifted_once)
        self.assertNotIn(shifted[0], set(map(key, found)))

    def test_a_certificate_that_leaves_some_of_its_problem_gives_no_examples(self):
        self.assert_a_shifted_problem_is_redrawn(1)

    def test_a_certificate_that_takes_more_than_its_problem_gives_no_examples(self):
        self.assert_a_shifted_problem_is_redrawn(-1)


class Separation(unittest.TestCase):
    def test_excluded_problems_never_appear_and_their_items_keep_family_and_knob_set(self):
        first = items(data.chunk(1, 0, 30))
        keys = frozenset(map(key, first))
        again = items(data.chunk(1, 0, 30, keys))
        self.assertFalse(keys & set(map(key, again)))
        self.assertEqual(list(map(outline, again)), list(map(outline, first)))

    def test_problems_excluded_round_after_round_never_come_back(self):
        excluded: frozenset[str] = frozenset()
        for _ in range(3):
            stated = set(map(key, items(data.chunk(2, 1, 10, excluded))))
            self.assertFalse(stated & excluded)
            excluded |= stated

    def test_a_key_names_the_statement_however_its_record_is_written(self):
        problem = sos.generate(seed=0, per_family=1, families=["A.affine"])[0].problem
        arity = len(problem["variables"])
        unreduced = [[power, [3 * numerator, 3 * denominator]]
                     for power, (numerator, denominator) in reversed(problem["terms"])]
        rewritten = {**problem, "terms": [*unreduced, [[9] * arity, [0, 1]]]}
        self.assertEqual(data.problem_key(rewritten), data.problem_key(problem))
        (power, (numerator, denominator)), *rest = problem["terms"]
        for terms in (rest, [[power, [2 * numerator, denominator]], *rest]):
            self.assertNotEqual(data.problem_key({**problem, "terms": terms}),
                                data.problem_key(problem))

    def test_a_key_does_not_read_what_the_variables_are_called_or_their_order(self):
        plain = stated(["x0", "x1"], [((2, 1), 1), ((0, 2), 2), ((0, 0), 3)])
        swapped = stated(["x0", "x1"], [((1, 2), 1), ((2, 0), 2), ((0, 0), 3)])
        self.assertEqual(data.problem_key({**plain, "variables": ["u", "t"]}),
                         data.problem_key(plain))
        self.assertEqual(data.problem_key(swapped), data.problem_key(plain))

    def test_an_order_that_only_moves_signs_does_not_change_the_key(self):
        plain = stated(["x0", "x1"], [((2, 0), 1), ((0, 2), -1)])
        swapped = stated(["x0", "x1"], [((2, 0), -1), ((0, 2), 1)])
        self.assertEqual(data.problem_key(swapped), data.problem_key(plain))

    def test_a_variable_s_sign_does_not_change_the_key(self):
        plain = stated(["x0", "x1"], [((3, 0), 1), ((1, 1), 2), ((0, 1), -5), ((0, 0), 3)])
        flipped = [stated(["x0", "x1"], terms) for terms in (
            [((3, 0), -1), ((1, 1), -2), ((0, 1), -5), ((0, 0), 3)],
            [((3, 0), 1), ((1, 1), -2), ((0, 1), 5), ((0, 0), 3)],
            [((3, 0), -1), ((1, 1), 2), ((0, 1), 5), ((0, 0), 3)])]
        self.assertEqual({data.problem_key(record) for record in flipped},
                         {data.problem_key(plain)})

    def test_signs_that_no_change_of_variables_explains_change_the_key(self):
        """x0 x1, x0 and x1 take three signs from two variables: their product is fixed."""
        plain = stated(["x0", "x1"], [((1, 1), 1), ((1, 0), 2), ((0, 1), 3), ((2, 2), 1)])
        others = [stated(["x0", "x1"], terms) for terms in (
            [((1, 1), -1), ((1, 0), 2), ((0, 1), 3), ((2, 2), 1)],
            [((1, 1), 1), ((1, 0), 2), ((0, 1), 3), ((2, 2), -1)])]
        self.assertEqual(len({data.problem_key(record) for record in (plain, *others)}), 3)

    def test_the_key_agrees_with_trying_every_order_and_sign(self):
        """Two small random polynomials share a key just when some order and signs of the
        variables turn one into the other."""
        rng = random.Random(1)
        orders = list(itertools.permutations(range(3)))
        signs = list(itertools.product((1, -1), repeat=3))
        seen = {}
        for _ in range(1_500):
            powers = rng.sample([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (2, 1, 0)],
                                3)
            goal = {power: Fraction(rng.choice((-2, -1, 1, 2))) for power in powers}
            least = min(sorted((tuple(power[place] for place in order),
                                value * math.prod(s ** e for s, e in zip(flip, power, strict=True)))
                               for power, value in goal.items())
                        for order in orders for flip in signs)
            key = data.goal_key(goal)
            self.assertEqual(seen.setdefault(key, least), least)
        self.assertEqual(len(set(map(tuple, seen.values()))), len(seen))
        self.assertGreater(len(seen), 50)

    def test_a_variable_the_polynomial_never_uses_does_not_change_the_key(self):
        plain = stated(["x0", "x1"], [((2, 1), 1), ((0, 2), 2), ((0, 0), 3)])
        padded = [stated(["x0", "x1", "x2"], terms) for terms in (
            [((2, 1, 0), 1), ((0, 2, 0), 2), ((0, 0, 0), 3)],
            [((0, 2, 1), 1), ((0, 0, 2), 2), ((0, 0, 0), 3)],
            [((1, 0, 2), 1), ((2, 0, 0), 2), ((0, 0, 0), 3)])]
        self.assertEqual({data.problem_key(record) for record in padded},
                         {data.problem_key(plain)})

    def test_another_polynomial_has_another_key(self):
        plain = stated(["x0", "x1"], [((2, 1), 1), ((0, 2), 2), ((0, 0), 3)])
        others = [stated(["x0", "x1"], [((2, 1), 1), ((0, 2), 2), ((0, 0), 4)]),
                  stated(["x0", "x1"], [((2, 1), 1), ((0, 2), -2), ((0, 0), 3)]),
                  stated(["x0", "x1"], [((1, 2), 1), ((0, 2), 2), ((0, 0), 3)]),
                  stated(["x0", "x1"], [((2, 1), 1), ((0, 2), 2)]),
                  stated(["x0"], [((3,), 1), ((2,), 2), ((0,), 3)]),
                  stated(["x0", "x1", "x2"], [((2, 1, 0), 1), ((0, 2, 0), 2), ((0, 0, 1), 3)])]
        keys = {data.problem_key(other) for other in others}
        self.assertEqual(len(keys), len(others))
        self.assertNotIn(data.problem_key(plain), keys)

    def test_a_rewritten_random_polynomial_keeps_its_key_and_a_changed_one_does_not(self):
        rng = random.Random(0)
        for _ in range(200):
            arity = rng.randint(1, 4)
            powers = sorted({tuple(rng.randint(0, 3) for _ in range(arity))
                             for _ in range(rng.randint(1, 6))})
            terms = [(power, rng.choice((-3, -2, -1, 1, 2, 3))) for power in powers]
            names = [f"x{place}" for place in range(arity)]
            key = data.problem_key(stated(names, terms))
            order, spare = rng.sample(range(arity), arity), rng.randint(0, arity)
            moved = []
            for power, value in terms:
                shuffled = [power[place] for place in order]
                shuffled.insert(spare, 0)
                moved.append((shuffled, value * (-1) ** power[order[0]]))
            rng.shuffle(moved)
            self.assertEqual(data.problem_key(stated([*names, "spare"], moved)), key)
            (power, value), *rest = terms
            changed = stated(names, [(power, value + 1 or 2), *rest])
            self.assertNotEqual(data.problem_key(changed), key)

    def test_an_excluded_goal_appears_at_no_step_of_any_item(self):
        first = data.chunk(1, 0, 30)
        later = frozenset(goal(example) for item in items(first) for example in item[1:])
        self.assertTrue(later)
        again = data.chunk(1, 0, 30, later)
        self.assertFalse(later & set(map(goal, again)))

    def test_a_problem_excluded_in_disguise_never_appears(self):
        claims = [read(item[0])[1] for item in items(data.chunk(1, 0, 30))]
        exclude = frozenset(data.problem_key(disguised(claim)) for claim in claims)
        again = [read(item[0])[1] for item in items(data.chunk(1, 0, 30, exclude))]
        self.assertFalse({claim.identifier() for claim in claims}
                         & {claim.identifier() for claim in again})


def applied(example: data.Example) -> dict:
    """The kernel's `lemma` node for the application that an example of any arm teaches."""
    library, claim = problem_of(opening(example))
    if len(example.spans) == 1:
        use = read(example)[3]
    else:
        first, *fills = steps_of(example)
        use = first.use
        for fill in fills:
            use = replace(use, maps=tuple(map(add, use.maps, fill.parts)))
    lemma = library.entries[use.slot]
    return lemma_node(lemma.id, dict(zip(lemma.variables, use.maps, strict=True)))


class Arms(unittest.TestCase):
    """The three arms spell one stream of items. `FlatArm` checks the flat rows on their own, so
    here they say what the rows of the other two must be."""

    @classmethod
    def setUpClass(cls):
        cls.rows = {arm: data.arm_chunk(arm, 0, 0, 40, NONE, NONE) for arm in ARMS}

    def test_the_typed_and_hidden_rows_are_the_transcripts_of_the_flat_rows_items(self):
        for arm, visible in (("T", True), ("H", False)):
            for example, whole in zip(self.rows[arm], self.rows["F"], strict=True):
                self.assertEqual(example, transcript(whole, visible))

    def test_a_hidden_row_is_a_typed_row_without_the_obligations_polynomials(self):
        for shown, hidden in zip(self.rows["T"], self.rows["H"], strict=True):
            blanked, count = re.subn(r"(\[OBL\] x\d) : [^\[]+ (\[ACT\])", r"\1 \2",
                                     " ".join(shown.tokens))
            self.assertEqual(blanked, " ".join(hidden.tokens))
            self.assertEqual(count, len(hidden.spans))

    def test_every_step_meets_its_obligation_and_the_last_one_leaves_nothing(self):
        """A closing step needs the lemmas' proofs, which tokens do not hold. So the last step is
        taken on the goal plus one, of which it must leave exactly one."""
        for example in (*self.rows["T"], *self.rows["H"]):
            library, claim = problem_of(opening(example))
            *steps, last = steps_of(example)
            self.assertEqual(len(steps) + 1, len(claim.variables))
            walk, filled = Walk(claim, library), None
            for step in steps:
                filled = walk.take(filled, step)
                self.assertEqual(filled.code, "met")
            one = {(0,) * len(claim.variables): Fraction(1)}
            raised = Walk(Statement(claim.variables, add(claim.target, one)), library)
            self.assertEqual(raised.take(filled, last).rest, one)

    def test_the_kernel_proved_each_goal_by_the_very_label_that_each_arm_shows(self):
        proved, examples = [], []

        def recorded(request):
            result = check_request(request)
            if result["verdict"] == "PROVED":
                tree = request["evidence"]["tree"]
                proved.append((statement(request["problem"]), tree.get("of", tree)))
            return result

        with mock.patch.object(actions, "check_request", recorded):
            for arm in ARMS:
                examples += data.arm_chunk(arm, 0, 0, 12, NONE, NONE)
        for example in examples:
            self.assertIn((problem_of(opening(example))[1], applied(example)), proved)


def faulty(function, fault, when=lambda *_: True, after=0):
    """`function`, except that one call goes to `fault`: of those that `when` accepts, the one
    that follows `after` others."""
    calls = itertools.count()
    return lambda *args: (fault if when(*args) and next(calls) == after else function)(*args)


def overflow(*_):
    raise tokens.Overflow("the tokens do not fit")


def no_room(_):
    return {"verdict": "UNKNOWN", "status": "RESOURCE_LIMIT", "rule": "request.limit"}


def heavy(rng, base=synthetic.base):
    """A synthetic base times a large constant, whose lemmas take several times the tokens."""
    light, weight = base(rng), Fraction(10 ** 24)
    gram = light.multiplied.proof
    return sos.Base.from_gram(scale(light.form, weight), [tuple(power) for power in gram["basis"]],
                              [[weight * Fraction(*value) for value in row]
                               for row in gram["matrix"]])


def fits_flat(claim: Statement, library: Library) -> bool:
    try:
        tokens.encode_state(library, claim.target, len(claim.variables))
    except tokens.Overflow:
        return False
    return True


class ArmRedraws(unittest.TestCase):
    """An item that one arm cannot use is drawn again in all three."""

    def test_a_fault_in_one_arm_s_row_or_proof_redraws_that_item_in_every_arm(self):
        """Only the flat arm spells one of S1's states or a whole action, and only the others
        spell a fill. The kernel proves the steps and the whole action, one after the other."""
        faults = {
            "the flat state": (tokens, "encode_state", overflow, {}),
            "the whole action": (tokens, "encode_action", overflow,
                                 {"when": lambda action, _: isinstance(action, Use | UseCancel)}),
            "a fill": (tokens, "encode_action", overflow,
                       {"when": lambda action, _: isinstance(action, Fill)}),
            "the first proof": (actions, "check_request", no_room, {}),
            "the second proof": (actions, "check_request", no_room, {"after": 1})}
        plain = {arm: data.arm_chunk(arm, 6, 0, 3, NONE, NONE) for arm in ARMS}
        for name, (module, attribute, fault, choice) in faults.items():
            redrawn = set()
            for arm in ARMS:
                function = getattr(module, attribute)
                with (self.subTest(fault=name, arm=arm),
                      mock.patch.object(module, attribute, faulty(function, fault, **choice))):
                    first, *others = data.arm_chunk(arm, 6, 0, 3, NONE, NONE)
                    self.assertNotEqual(opening(first), opening(plain[arm][0]))
                    self.assertEqual(others, plain[arm][1:])
                    redrawn.add(opening(first))
            self.assertEqual(len(redrawn), 1, name)

    def test_an_item_too_long_for_one_arm_alone_is_drawn_again_in_every_arm(self):
        """With heavier lemmas some items fit the context as a flat row and not as a typed one.
        Every arm still makes the same draws and keeps the same items. In this chunk the longest
        typed state that is kept leaves an action's room and no more, and one of those that only
        the flat arm could keep is six tokens longer."""
        draws, rows = {}, {}
        for arm in ARMS:
            with (mock.patch.object(synthetic, "base", heavy),
                  mock.patch.object(data, "Walk", side_effect=Walk) as walk):
                rows[arm] = data.arm_chunk(arm, 407, 0, 12, NONE, NONE)
            draws[arm] = [call.args for call in walk.call_args_list]
        kept = {arm: list(map(opening, rows[arm])) for arm in ARMS}
        for arm in ("T", "H"):
            self.assertEqual(draws[arm], draws["F"])
            self.assertEqual(kept[arm], kept["F"])
        self.assertTrue([claim for claim, library in draws["F"] if fits_flat(claim, library)
                         and tuple(tokens.encode_problem(library, claim.target,
                                                         len(claim.variables))) not in kept["F"]])
        self.assertEqual(max(row.spans[-1][0] for row in rows["T"]),
                         tokens.CONTEXT - tokens.ACTION_ROOM)

    def test_an_item_that_no_draw_gives_stops_the_stream(self):
        def rejected(*_):
            raise sos.Reject("never good enough")

        with (mock.patch.object(sos, "build", rejected),
              self.assertRaisesRegex(RuntimeError, "rejected 1000 draws")):
            typed(0, 0, 1)

    def test_a_label_that_does_not_replay_stops_every_arm(self):
        """Only a limit may stop a true label. Any other verdict on one is a bug in the label or in
        its judge, even one that the kernel's last word would pass over, and drawing the item
        again would hide it."""
        def shifted(by, build=sos.build):
            def built(*args):
                problem, evidence, expect = build(*args)
                claim = statement(problem)
                moved = add(claim.target, {(0,) * len(claim.variables): Fraction(by)})
                return Statement(claim.variables, moved).record(), evidence, expect
            return built

        def another_lemma(use):
            return replace(use, slot=(use.slot + 2) % 6)

        def another_action(*args, path=imitation.path):
            return [another_lemma(action) for action in path(*args)]

        def another_start(*args, steps=imitation.steps):
            first, *fills = steps(*args)
            return [Open(another_lemma(first.use)), *fills]

        def nothing_last(*args, steps=imitation.steps):
            *before, last = steps(*args)
            return [*before, Fill(({},) * len(last.parts))]

        def left_open(walk, *args, take=Walk.take):
            outcome = take(walk, *args)
            return replace(outcome, code="open") if isinstance(outcome, Partial) else outcome

        for name, (module, attribute, wrong) in {
                "a goal over its certificate": (sos, "build", shifted(1)),
                "a goal under its certificate": (sos, "build", shifted(-1)),
                "a whole action": (imitation, "path", another_action),
                "a first step": (imitation, "steps", another_start),
                "a last step": (imitation, "steps", nothing_last),
                "a verdict before the last": (Walk, "take", left_open)}.items():
            for arm in ARMS:
                with (self.subTest(wrong=name, arm=arm),
                      mock.patch.object(module, attribute, wrong),
                      self.assertRaisesRegex(RuntimeError, "label")):
                    data.arm_chunk(arm, 6, 0, 1, NONE, NONE)


def forms(example: data.Example) -> set[str]:
    """The keys of the base forms of the lemma pairs that an example's library shows."""
    return {data.goal_key(lemma.base) for lemma in problem_of(opening(example))[0].entries[::2]}


def turned(form: dict) -> dict:
    """`form` with its variables moved round by one place and the first of them negated."""
    return {(power[1], power[2], power[0]): value * (-1) ** power[1]
            for power, value in form.items()}


class ArmSeparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plain = flat(1, 0, 30)

    def assert_redraws_just(self, hit, exclude=NONE, banned=NONE):
        """The items that `hit` picks are drawn again with their family and size, until it picks
        none. The others stay, and the typed arm shows the same items."""
        again = flat(1, 0, 30, exclude, banned)
        self.assertEqual({bool(hit(example)) for example in self.plain}, {True, False})
        self.assertFalse(any(map(hit, again)))
        for before, after in zip(self.plain, again, strict=True):
            if hit(before):
                self.assertEqual(outline([after]), outline([before]))
            else:
                self.assertEqual(after, before)
        self.assertEqual(list(map(opening, typed(1, 0, 30, exclude, banned))),
                         list(map(opening, again)))

    def test_an_excluded_goal_never_appears_and_other_items_stay(self):
        exclude = frozenset(map(goal, self.plain[::3]))
        self.assert_redraws_just(lambda example: goal(example) in exclude, exclude=exclude)

    def test_a_banned_synthetic_lemma_is_in_no_library_and_other_items_stay(self):
        synthetic_only = forms(self.plain[0]) - {data.goal_key(base.form)
                                                 for base in sos.BASES.values()}
        banned = frozenset(synthetic_only)
        self.assert_redraws_just(lambda example: forms(example) & banned, banned=banned)

    def test_a_banned_named_lemma_is_neither_cited_nor_a_distractor(self):
        for name in sos.TRAIN_FORMS:
            ids = lemma_ids(name)
            self.assert_redraws_just(
                lambda example, ids=ids: ids & {lemma.id for lemma in read(example)[0].entries},
                banned=frozenset({data.goal_key(sos.BASES[name].form)}))

    def test_a_ban_holds_for_a_form_with_its_variables_reordered_and_their_signs_changed(self):
        shown = [lemma.base for lemma in read(self.plain[0])[0].entries[::2]]
        banned = frozenset(data.goal_key(turned(form)) for form in shown if turned(form) != form)
        self.assertTrue(banned)
        self.assert_redraws_just(lambda example: forms(example) & banned, banned=banned)

    def test_a_ban_does_not_hold_for_a_multiple_of_the_form(self):
        multiples = frozenset(data.goal_key(scale(lemma.base, Fraction(4)))
                              for example in self.plain
                              for lemma in read(example)[0].entries[::2])
        self.assertEqual(flat(1, 0, 30, banned=multiples - set().union(*map(forms, self.plain))),
                         self.plain)


if __name__ == "__main__":
    unittest.main()
