"""Synthetic lemmas for training: random nonnegative ternary sextics with exact certificates."""

import random
from fractions import Fraction

from ananta.domains import sos
from ananta.domains.algebra import add, monomials, mul, var

_CUBICS = [m for m in monomials(3, 3) if sum(m) == 3]
_QUARTICS = [m for m in monomials(3, 4) if sum(m) == 4]
_SLOT = {m: i for i, m in enumerate(_QUARTICS)}
_COEFFICIENTS = (-2, -1, 1, 2)


def base(rng: random.Random) -> sos.Base:
    """A sum of two or three squares of cubic binomials in u, v, w, with nonzero integer
    coefficients from -2 to 2. (u^2 + v^2 + w^2) times it is the sum of the squares of every
    binomial times every variable, which gives its Gram matrix over the quartic monomials."""
    binomials = [{m: Fraction(rng.choice(_COEFFICIENTS)) for m in rng.sample(_CUBICS, 2)}
                 for _ in range(rng.choice((2, 3)))]
    gram = [[Fraction(0)] * len(_QUARTICS) for _ in _QUARTICS]
    for binomial in binomials:
        for i in range(3):
            quartic = mul(var(i, 3), binomial)
            for left, a in quartic.items():
                for right, b in quartic.items():
                    gram[_SLOT[left]][_SLOT[right]] += a * b
    return sos.Base.from_gram(add(*(mul(q, q) for q in binomials)), _QUARTICS, gram)
