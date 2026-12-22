"""The SLEB lemma library: exact division, multiplied-lemma base forms and citation closure."""

import random
import time
import unittest
from fractions import Fraction
from itertools import islice, product

from ananta.domains import sos
from ananta.rls.polynomial import Budget, LimitExceeded, add, constant, multiply, square
from ananta.sleb.library import Library, divide, standard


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
        expected = [lemma.id for form in sos.FORMS
                    for lemma in (sos.multiplied_lemma(form), sos.affine_lemma(form))]
        self.assertEqual([lemma.id for lemma in self.library.entries], expected)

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

    def test_a_library_is_small_ordered_and_without_repeats(self):
        entries = self.library.entries
        for broken in ((entries[1], entries[0]), (entries[0], entries[0]), entries * 3):
            with self.subTest(slots=len(broken)), self.assertRaises(ValueError):
                Library(broken)
