"""The SLEB lemma library: exact division, multiplied-lemma base forms and citation closure."""

import random
import shutil
import tempfile
import time
import unittest
from fractions import Fraction
from itertools import islice, product
from pathlib import Path
from unittest import mock

from ananta.domains import sos
from ananta.rls import standing
from ananta.rls.ontology import LeanReplay, Source, Store
from ananta.rls.polynomial import Budget, LimitExceeded, add, constant, multiply, square
from ananta.rls.statement import KIND
from ananta.sleb.library import MAX_SLOTS, Library, divide, standard


class Accepting:
    """Stands for Lean where the kernel's verdict on a constant is enough."""

    version = "none"

    def __call__(self, request):
        return True


def random_poly(rng, arity, size, degree):
    poly = {tuple(rng.randint(0, degree) for _ in range(arity)):
            Fraction(rng.randint(-9, 9), rng.choice((1, 2, 3))) for _ in range(size)}
    return {power: c for power, c in poly.items() if c}


class Division(unittest.TestCase):
    def test_divide_recovers_the_cofactor_of_any_product(self):
        rng = random.Random(0)
        for _ in range(300):
            arity = rng.randint(1, 3)
            divisor = random_poly(rng, arity, rng.randint(1, 4), 2) or {(0,) * arity: Fraction(1)}
            quotient = random_poly(rng, arity, rng.randint(0, 4), 2)
            dividend = multiply(divisor, quotient, Budget())
            self.assertEqual(divide(dividend, divisor, Budget()), quotient)

    def test_divide_returns_none_when_a_remainder_is_left(self):
        x_plus_one = {(1,): Fraction(1), (0,): Fraction(1)}
        self.assertIsNone(divide({(2,): Fraction(1), (0,): Fraction(1)}, x_plus_one, Budget()))
        self.assertIsNone(divide({(1,): Fraction(1)}, {}, Budget()))

    def test_divide_spends_the_expansion_budget(self):
        x_plus_one = {(1,): Fraction(1), (0,): Fraction(1)}
        square_of = multiply(x_plus_one, x_plus_one, Budget())
        with self.assertRaises(LimitExceeded):
            divide(square_of, x_plus_one, Budget(1))

    def test_a_division_costs_about_what_it_spends_from_the_budget(self):
        arity = 8
        line = {tuple(int(i == j) for i in range(arity)): Fraction(1) for j in range(arity)}
        divisor = add(constant(Fraction(1), arity), square(line, Budget()))
        budget = Budget()
        started = time.perf_counter()
        self.assertIsNone(divide({(8,) + (0,) * 7: Fraction(1)}, divisor, budget))
        dividing = time.perf_counter() - started
        spent = budget.limit - budget.remaining
        cofactor = dict.fromkeys(islice(product(range(12), repeat=arity), spent // len(divisor)),
                                 Fraction(1))
        started = time.perf_counter()
        multiply(divisor, cofactor, Budget())
        self.assertLess(dividing, 3 * (time.perf_counter() - started))


class StandardLibrary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = standard()

    def test_slots_hold_each_form_multiplied_then_affine(self):
        expected = [lemma.id for base in sos.BASES.values()
                    for lemma in (base.multiplied, base.affine)]
        self.assertEqual([lemma.id for lemma in self.library.entries], expected)

    def test_the_ontology_gives_the_library_that_s1_was_scored_with(self):
        self.assertEqual(self.library, Library.from_bases(sos.BASES.values()))

    def test_a_removed_lemma_takes_the_lemmas_that_cite_it_along(self):
        view = standing.view()
        multiplied, affine = (view.theorem(lemma.id) for lemma in self.library.entries[:2])
        rest = self.library.entries[2:]
        self.assertEqual(Library.from_view(view.without([multiplied])).entries, rest)
        self.assertEqual(Library.from_view(view.without([affine])).entries,
                         (self.library.entries[0], *rest))

    def test_the_standard_library_is_read_from_the_standing_view(self):
        view = standing.view()
        rest = view.without([view.theorem(self.library.entries[0].id)])
        with mock.patch.object(standing, "view", return_value=rest):
            self.assertEqual(standard().entries, self.library.entries[2:])

    def test_a_stale_lemma_takes_the_lemmas_that_cite_it_along(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(shutil.copy(standing.LOG, directory)), replay=LeanReplay())
            store.invalidate(store.view().theorem(self.library.entries[0].id), "premise changed")
            self.assertEqual(Library.from_view(store.view()).entries, self.library.entries[2:])

    def test_a_view_with_more_lemmas_than_slots_is_refused(self):
        store = Store(replay=Accepting())
        for value in range(1, MAX_SLOTS + 2):
            store.prove({"kind": KIND, "variables": ["a"], "terms": [[[0], [value, 1]]]},
                        {"rule": "const", "value": [value, 1]}, source=Source.HUMAN, round=0)
        with self.assertRaises(ValueError):
            Library.from_view(store.view())

    def test_an_edit_to_a_record_reaches_neither_the_view_nor_the_next_library(self):
        record = standard().entries[0].record
        record["statement"]["terms"].clear()
        record["proof"].clear()
        self.assertEqual(standard(), Library.from_bases(sos.BASES.values()))

    def test_a_multiplied_lemma_exposes_its_base_form(self):
        for slot, form in zip((0, 2, 4), sos.FORMS, strict=True):
            self.assertEqual(self.library.entries[slot].base, sos.FORMS[form])
            self.assertIsNone(self.library.entries[slot + 1].base)

    def test_records_close_over_citations_in_slot_order(self):
        multiplied, affine = self.library.entries[:2]
        self.assertEqual(self.library.records({1}), [multiplied.record, affine.record])
        self.assertEqual(self.library.records({0}), [multiplied.record])
        self.assertEqual(self.library.records(set()), [])

    def test_slot_finds_an_id_and_rejects_others(self):
        self.assertEqual(self.library.slot(self.library.entries[3].id), 3)
        with self.assertRaises(KeyError):
            self.library.slot("0" * 64)

    def test_a_library_is_ordered_and_without_repeats(self):
        entries = self.library.entries
        for slots in ((1, 0), (0, 0)):
            with self.subTest(slots), self.assertRaises(ValueError):
                Library(tuple(entries[slot] for slot in slots))
