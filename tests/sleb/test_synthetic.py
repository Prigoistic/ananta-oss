"""Synthetic bases: exact certificates, determinism, size, and items in every train family."""

import random
import unittest
from itertools import combinations, combinations_with_replacement, product
from operator import add, sub

from ananta.domains import sos
from ananta.domains.algebra import monomials, mul
from ananta.rls import check_proof
from ananta.sleb import synthetic

TRAIN_FAMILIES = ("A.proj", "A.affine", "B.sum", "B.product", "B.substitution")
CUBICS = [m for m in monomials(3, 3) if sum(m) == 3]
SEXTICS = [m for m in monomials(3, 6) if sum(m) == 6]


def built(family, knobs, bases):
    """The first draw of `family` at `knobs` that its builder does not reject."""
    for attempt in range(sos.MAX_DRAWS):
        try:
            return sos.build(family, random.Random(f"{family}:{attempt}"), knobs, bases)
        except sos.Reject:
            continue
    raise AssertionError(f"{family} rejected every draw")


def row(form) -> tuple[int, ...]:
    """A ternary sextic's coefficients, one per sextic monomial in a fixed order."""
    return tuple(int(form.get(m, 0)) for m in SEXTICS)


def binomial_squares() -> set[tuple[int, ...]]:
    """The square of every cubic binomial in u, v, w with nonzero coefficients from -2 to 2."""
    return {row(mul(binomial, binomial)) for pair in combinations(CUBICS, 2)
            for coefficients in product((-2, -1, 1, 2), repeat=2)
            for binomial in [dict(zip(pair, coefficients, strict=True))]}


class Synthetic(unittest.TestCase):
    def test_the_kernel_proves_both_lemmas_of_random_bases(self):
        rng = random.Random(0)
        for index in range(50):
            base = synthetic.base(rng)
            with self.subTest(index=index):
                multiplied = check_proof(base.multiplied.statement, base.multiplied.proof)
                affine = check_proof(base.affine.statement, base.affine.proof,
                                     [base.multiplied.record()])
                self.assertEqual((multiplied["verdict"], affine["verdict"]), ("PROVED", "PROVED"))
                self.assertEqual(affine["dependencies"], [base.multiplied.id])

    def test_one_seed_gives_one_base_and_other_seeds_give_others(self):
        self.assertEqual(synthetic.base(random.Random(7)), synthetic.base(random.Random(7)))
        forms = [synthetic.base(random.Random(seed)).form for seed in range(50)]
        self.assertGreater(len({frozenset(form.items()) for form in forms}), 45)

    def test_a_base_is_a_ternary_sextic_within_the_size_of_three_binomial_squares(self):
        rng = random.Random(1)
        forms = [synthetic.base(rng).form for _ in range(200)]
        for form in forms:
            self.assertTrue(all(len(power) == 3 and sum(power) == 6 for power in form))
            self.assertTrue(all(c.denominator == 1 for c in form.values()))
            self.assertLessEqual(len(form), 9)
            self.assertLessEqual(sum(abs(c) for c in form.values()), 48)
        self.assertGreater(max(map(len, forms)), 6)

    def test_every_form_uses_all_three_of_its_variables(self):
        rng = random.Random(3)
        for _ in range(1_000):
            form = synthetic.base(rng).form
            self.assertEqual([any(power[place] for power in form) for place in range(3)],
                             [True, True, True])

    def test_a_form_is_two_or_three_squares_of_binomials_with_nonzero_coefficients_up_to_two(self):
        squares = binomial_squares()
        pairs = {tuple(map(add, one, other))
                 for one, other in combinations_with_replacement(squares, 2)}
        rng = random.Random(3)
        counts = set()
        for _ in range(200):
            form = row(synthetic.base(rng).form)
            if form in pairs:
                counts.add(2)
            else:
                self.assertTrue(any(tuple(map(sub, form, square)) in pairs for square in squares),
                                form)
                counts.add(3)
        self.assertEqual(counts, {2, 3})

    def test_cross_terms_show_coefficient_products_of_both_signs_and_every_size(self):
        rng = random.Random(4)
        seen = {c for _ in range(100) for c in synthetic.base(rng).form.values()}
        self.assertLessEqual({-8, -4, -2, 2, 4, 8}, seen)

    def test_synthetic_bases_build_kernel_proved_items_in_every_train_family(self):
        rng = random.Random(2)
        for family in TRAIN_FAMILIES:
            for knobs in sos.train_knobs(family):
                with self.subTest(family=family, knobs=knobs):
                    names = dict.fromkeys(knobs.get("bases") or [knobs["base"]])
                    bases = {name: synthetic.base(rng) for name in names}
                    problem, evidence, expect = built(family, knobs, bases)
                    own = [lemma.record() for base in bases.values()
                           for lemma in (base.multiplied, base.affine)]
                    self.assertTrue(evidence["lemmas"])
                    self.assertTrue(all(record in own for record in evidence["lemmas"]))
                    item = sos.Item(family[0], family, knobs, problem, evidence, expect)
                    self.assertEqual(expect["verdict"], "PROVED")
                    self.assertTrue(sos.verify(item))
