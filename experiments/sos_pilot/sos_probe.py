"""Exact census of bounded three-square certificates. Requires NumPy."""
from itertools import combinations, combinations_with_replacement, product
from math import comb

import numpy as np


def monomials(degree):
    return [(i, j, degree - i - j)
            for i in range(degree, -1, -1) for j in range(degree - i, -1, -1)]


QUADRATIC = monomials(2)
QUARTIC = monomials(4)


def factors():
    yield (0,) * 6
    for size in (1, 2, 3):
        for support in combinations(range(6), size):
            for signs in product((-1, 1), repeat=size - 1):
                row = [0] * 6
                row[support[0]] = 1
                for position, sign in zip(support[1:], signs):
                    row[position] = sign
                yield tuple(row)


def expand(factor):
    coefficients = [0] * 15
    for i, a in enumerate(factor):
        for j, b in enumerate(factor):
            powers = tuple(x + y for x, y in zip(QUADRATIC[i], QUADRATIC[j]))
            coefficients[QUARTIC.index(powers)] += a * b
    return coefficients


def verify(target, certificate):
    """Check equality independently on a complete interpolation grid at z=1."""
    if len(target) != 15 or len(certificate) != 3:
        return False
    if any(type(c) is not int for c in target):
        return False
    for row in certificate:
        if len(row) != 6 or any(type(c) is not int or abs(c) > 1 for c in row):
            return False
        if sum(abs(c) for c in row) > 3:
            return False
    for x, y in product(range(5), repeat=2):
        def evaluate(coefficients, powers):
            return sum(c * x**i * y**j for c, (i, j, _) in zip(coefficients, powers))
        if evaluate(target, QUARTIC) != sum(evaluate(row, QUADRATIC)**2 for row in certificate):
            return False
    return True


def main():
    forms = list(factors())
    squares = np.asarray([expand(row) for row in forms], dtype=np.int16)
    triples = np.asarray(list(combinations_with_replacement(range(len(forms)), 3)))
    polynomials = squares[triples].sum(axis=1, dtype=np.int16)
    targets, first, inverse, counts = np.unique(
        polynomials, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    inverse = inverse.reshape(-1)
    # A first choice is completable iff it occurs in some certificate for that target.
    viable = np.zeros((len(targets), len(forms)), dtype=bool)
    viable[inverse[:, None], triples] = True
    print("Quadratic basis:", QUADRATIC)
    print("Quartic basis:", QUARTIC)
    print("Factors including zero, padded certificates, distinct targets:", len(forms), len(triples), len(targets))
    print("Targets with multiple certificates:", int((counts > 1).sum()))
    pairs = {tuple(squares[i] + squares[j]): (i, j)
             for i, j in combinations_with_replacement(range(len(forms)), 2)}
    print("Pair entries before and after deduplication:", comb(len(forms) + 1, 2), len(pairs))
    hard = np.ones(len(targets), dtype=bool)
    hard[inverse[triples[:, 0] == 0]] = False
    targets, first, viable = targets[hard], first[hard], viable[hard]
    print("Targets requiring three factors within this dictionary:", len(targets))
    grid = [point for point in product((-1, 0, 1), repeat=3) if point > (0, 0, 0)]
    values = np.asarray([[x**i * y**j * z**k for x, y, z in grid]
                         for i, j, k in QUARTIC], dtype=np.int16)
    square_values = squares @ values
    for norm, mask in (("L1", False), ("squared L2", False), ("L1", True), ("squared L2", True)):
        survivors = 0
        trapped = mixed = unique_traps = 0
        example = None
        for start in range(0, len(targets), 1024):
            batch = targets[start:start + 1024]
            possible = viable[start:start + len(batch)]
            delta = batch[:, None, :] - squares[None, :, :]
            losses = (np.abs(delta) if norm == "L1" else delta**2).sum(axis=2)
            if mask:
                # A remainder of two squares evaluates to a sum of two integers squared.
                possible_values = np.zeros(28, dtype=bool)
                for a, b in product(range(4), repeat=2):
                    possible_values[a*a + b*b] = True
                allowed = np.ones_like(possible)
                for t, evaluations in enumerate((batch @ values).T):
                    diff = evaluations[:, None] - square_values[:, t]
                    allowed &= (diff >= 0) & possible_values[diff.clip(min=0)]
                assert not (possible & ~allowed).any()
                survivors += int(allowed[:, 1:].sum())
                losses[~allowed] = 10**6
            losses[:, 0] = 10**6
            best = losses == losses.min(axis=1, keepdims=True)
            dead = ~(possible & best).any(axis=1)
            unique = dead & (best.sum(axis=1) == 1)
            trapped += int(dead.sum())
            unique_traps += int(unique.sum())
            mixed += int(((possible & best).any(axis=1) & (~possible & best).any(axis=1)).sum())
            for i in np.flatnonzero(unique):
                complexity = int(np.abs(batch[i]).sum())
                if example is None or complexity < example[0]:
                    example = (complexity, start + int(i), int(best[i].argmax()))
        if mask:
            print("Admissible first choices:", survivors, "of", viable[:, 1:].size, "actual viable:", viable.sum())
        print(norm, "masked" if mask else "unmasked", "all minimizers fail, unique failures, mixed ties:", trapped, unique_traps, mixed)
        if example is None:
            continue
        _, index, wrong = example
        target = targets[index]
        good = [forms[j] for j in triples[first[index]]]
        assert verify(target.tolist(), good)
        assert tuple(target - squares[wrong]) not in pairs
        assert not verify(target.tolist(), [forms[wrong], *good[1:]])
        print("Example:", target.tolist(), "greedy:", forms[wrong], "witness:", good)


if __name__ == "__main__":
    main()
