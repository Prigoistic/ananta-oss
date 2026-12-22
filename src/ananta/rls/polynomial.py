"""Bounded exact arithmetic for sparse polynomials over the rationals."""

from fractions import Fraction
from itertools import combinations_with_replacement

Polynomial = dict[tuple[int, ...], Fraction]

MAX_TERMS = 256
MAX_DEGREE = 64
MAX_INPUT_BITS = 256
MAX_RESULT_BITS = 2048
MAX_RESULT_TERMS = 65536
MAX_RESIDUAL_TERMS = 1024
MAX_PRODUCTS = 1 << 20


class LimitExceeded(Exception):
    """A configured limit prevented an arithmetic decision."""


class Budget:
    """Term products one request may spend across every expansion it triggers."""

    def __init__(self, products: int = MAX_PRODUCTS):
        self.limit = self.remaining = products

    def spend(self, products: int) -> None:
        self.remaining -= products
        if self.remaining < 0:
            raise LimitExceeded(f"expansion exceeds {self.limit} term products")


def integer(value, field):
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    if value.bit_length() > MAX_INPUT_BITS:
        raise LimitExceeded(f"{field} exceeds {MAX_INPUT_BITS} bits")
    return value


def rational(pair) -> Fraction:
    if type(pair) is not list or len(pair) != 2:
        raise ValueError("use [numerator, denominator] for every rational")
    numerator = integer(pair[0], "numerator")
    denominator = integer(pair[1], "denominator")
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    return Fraction(numerator, denominator)


def bounded(value: Fraction) -> Fraction:
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_RESULT_BITS:
        raise LimitExceeded(f"arithmetic result exceeds {MAX_RESULT_BITS} bits")
    return value


def _sized(poly: Polynomial) -> Polynomial:
    if len(poly) > MAX_RESULT_TERMS:
        raise LimitExceeded(f"intermediate polynomial exceeds {MAX_RESULT_TERMS} terms")
    return poly


def accumulate(poly: Polynomial, power: tuple[int, ...], value: Fraction) -> None:
    total = bounded(poly.get(power, 0) + value)
    if total:
        poly[power] = total
    else:
        poly.pop(power, None)


def monomial(powers, arity: int) -> tuple[int, ...]:
    if type(powers) is not list or len(powers) != arity:
        raise ValueError("exponent vector must match the ordered variables")
    if any(integer(p, "exponent") < 0 for p in powers):
        raise ValueError("exponents must be nonnegative")
    if sum(powers) > MAX_DEGREE:
        raise LimitExceeded(f"input degree exceeds {MAX_DEGREE}")
    return tuple(powers)


def polynomial(terms, arity: int) -> Polynomial:
    if type(terms) is not list:
        raise ValueError("polynomial must be a list of terms")
    if len(terms) > MAX_TERMS:
        raise LimitExceeded(f"more than {MAX_TERMS} terms in one polynomial")
    parsed = {}
    for term in terms:
        if type(term) is not list or len(term) != 2:
            raise ValueError("use [powers, coefficient] for each term")
        powers, coefficient = term
        key = monomial(powers, arity)
        if key in parsed:
            raise ValueError("duplicate exponent vector")
        parsed[key] = rational(coefficient)
    return {k: c for k, c in sorted(parsed.items()) if c}


def encode(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def terms_of(poly: Polynomial) -> list:
    return [[list(powers), encode(c)] for powers, c in sorted(poly.items())]


def residual_terms(poly: Polynomial) -> list:
    if len(poly) > MAX_RESIDUAL_TERMS:
        raise LimitExceeded(f"residual exceeds {MAX_RESIDUAL_TERMS} terms")
    return terms_of(poly)


def constant(value: Fraction, arity: int) -> Polynomial:
    return {(0,) * arity: value} if value else {}


def add(a: Polynomial, b: Polynomial) -> Polynomial:
    result = dict(a)
    for power, coefficient in b.items():
        accumulate(result, power, coefficient)
    return _sized(result)


def scale(poly: Polynomial, factor: Fraction) -> Polynomial:
    return {power: bounded(c * factor) for power, c in poly.items()} if factor else {}


def multiply(a: Polynomial, b: Polynomial, budget: Budget) -> Polynomial:
    budget.spend(len(a) * len(b))
    result = {}
    for pa, ca in a.items():
        for pb, cb in b.items():
            accumulate(result, tuple(x + y for x, y in zip(pa, pb, strict=True)), ca * cb)
    return _sized(result)


def square(poly: Polynomial, budget: Budget) -> Polynomial:
    budget.spend(len(poly) * (len(poly) + 1) // 2)
    result = {}
    for (pa, ca), (pb, cb) in combinations_with_replacement(poly.items(), 2):
        power = tuple(x + y for x, y in zip(pa, pb, strict=True))
        accumulate(result, power, ca * cb * (1 if pa == pb else 2))
    return _sized(result)


def compose(poly: Polynomial, substitution: list[Polynomial], arity: int,
            budget: Budget) -> Polynomial:
    """Substitute the j-th polynomial for the j-th variable; results use `arity` variables."""
    powers = [[constant(Fraction(1), arity)] for _ in substitution]
    result = {}
    for exponents, coefficient in poly.items():
        term = constant(coefficient, arity)
        for cache, base, exponent in zip(powers, substitution, exponents, strict=True):
            while len(cache) <= exponent:
                cache.append(multiply(cache[-1], base, budget))
            if exponent:
                term = multiply(term, cache[exponent], budget)
        result = add(result, term)
    return result


def residual(target: Polynomial, squares: list[tuple[Fraction, Polynomial]],
             budget: Budget) -> Polynomial:
    """Subtract weighted squares, combining identical monomials exactly."""
    result = target
    for weight, factor in squares:
        if weight:
            result = add(result, scale(square(factor, budget), -weight))
    return result


def evaluate(poly: Polynomial, point: tuple[Fraction, ...]) -> Fraction:
    total = Fraction(0)
    for powers, coefficient in poly.items():
        value = coefficient
        for x, power in zip(point, powers, strict=True):
            if power:
                value = bounded(value * x**power)
        total = bounded(total + value)
    return total
