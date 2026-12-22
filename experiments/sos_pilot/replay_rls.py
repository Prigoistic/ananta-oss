"""Replay the pilot's direct-lookup witnesses and ablated proofs through RLS."""

from itertools import combinations_with_replacement

from ananta.rls import check_candidate

from .sos_probe import QUADRATIC, QUARTIC, expand, factors, verify


def terms(basis, coefficients):
    return [[list(powers), [c, 1]] for powers, c in zip(basis, coefficients, strict=True) if c]


def witnesses():
    forms = list(factors())[1:]
    squares = [tuple(expand(q)) for q in forms]
    held = [q for q in forms if sum(map(abs, q)) == 3
            and sum(abs(q[j]) for j in (0, 3, 5)) == 1]
    pairs = {tuple(a + b for a, b in zip(squares[i], squares[j], strict=True)): (forms[i], forms[j])
             for i, j in combinations_with_replacement(range(len(forms)), 2)}
    targets = {tuple(map(sum, zip(*triple, strict=True)))
               for triple in combinations_with_replacement(list(map(expand, held)), 3)}
    for target in sorted(targets.difference(squares, pairs)):
        for form, square in zip(forms, squares, strict=True):
            pair = pairs.get(tuple(a - b for a, b in zip(target, square, strict=True)))
            if pair is not None:
                yield target, [form, *pair]
                break
        else:
            raise AssertionError(f"missing direct-lookup certificate for {target}")


def main():
    count = 0
    for target, certificate in witnesses():
        goal = {"kind": "forall_real_nonnegative", "variables": ["x", "y", "z"],
                "terms": terms(QUARTIC, target)}
        for rows, expected in ((certificate, True), ([(0,) * 6, *certificate[1:]], False)):
            witness = [{"weight": [1, 1], "terms": terms(QUADRATIC, q)} for q in rows]
            result = check_candidate(goal, witness)
            status = ("PROVED", "CHECKED") if expected else ("UNKNOWN", "INVALID")
            if verify(target, rows) != expected or (result["verdict"], result["status"]) != status:
                raise AssertionError(f"unexpected result for {goal}, {witness}: {result}")
        count += 1
    if count != 7756:
        raise AssertionError(f"expected 7756 pilot targets, got {count}")
    print(f"Both checkers verified {count} witnesses and rejected {count} missing-square controls.")


if __name__ == "__main__":
    main()
