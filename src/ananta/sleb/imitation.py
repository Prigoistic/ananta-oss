"""Round-0 imitation data: a generator's certificate read as a path in the action language."""

from itertools import permutations, product
from math import prod

from ananta.rls.polynomial import Polynomial, polynomial, scale

from .actions import Action, Divide, Use, UseCancel
from .library import Library, graded

UNIT = {"rule": "const", "value": [1, 1]}
FAMILIES = ("A.proj", "A.affine", "B.sum", "B.product", "B.substitution", "C.robinson_proj",
            "C.robinson_affine")


class Unsupported(ValueError):
    """A certificate the v0 action language cannot express."""


def path(tree: dict, arity: int, library: Library) -> list[Action]:
    """The actions that rebuild `tree`, a proof tree for a goal over `arity` variables. Maps that
    differ by a symmetry of the lemma prove one goal, and the path holds the canonical ones."""
    rule = tree["rule"]
    if rule == "lemma":
        return [Use(*_cited(tree, arity, library))]
    if rule == "cancel" and tree["of"]["rule"] == "lemma":
        return [UseCancel(*_cited(tree["of"], arity, library))]
    if rule == "add" and all(child["rule"] in ("lemma", "cancel") for child in tree["of"]):
        return [action for child in tree["of"] for action in path(child, arity, library)]
    if rule == "mul" and len(tree["of"]) == 2:
        image, factor = tree["of"]
        return [Divide(_unit_squares(factor, arity)), *path(image, arity, library)]
    raise Unsupported(f"no v0 path for a proof whose root is {rule}")


def _cited(node: dict, arity: int, library: Library) -> tuple[int, tuple[Polynomial, ...]]:
    try:
        slot = library.slot(node["id"])
    except KeyError:
        raise Unsupported(f"lemma {node['id'][:12]} is not in the library") from None
    lemma = library.entries[slot]
    maps = tuple(polynomial(node["map"][name], arity) for name in lemma.variables)
    return slot, _canonical(maps, lemma.target)


def _unit_squares(factor: dict, arity: int) -> tuple[Polynomial, ...]:
    """The s_i of a factor written add(const 1, sq s_1, ..., sq s_k)."""
    parts = factor["of"] if factor["rule"] == "add" else []
    if len(parts) < 2 or parts[0] != UNIT or any(part["rule"] != "sq" for part in parts[1:]):
        raise Unsupported("a divide factor must be 1 plus squares")
    squares = tuple(polynomial(part["factor"], arity) for part in parts[1:])
    size = len(squares)
    return _canonical(squares, {tuple(2 * (j == i) for j in range(size)): 1 for i in range(size)})


def _canonical(maps: tuple[Polynomial, ...], form: Polynomial) -> tuple[Polynomial, ...]:
    """Of the reorderings and sign flips of `maps` that are symmetries of `form`, so that they
    leave form(maps) as it is, the one that spells largest. Its free signs are positive."""
    size = len(maps)
    turns = [(order, signs) for order in permutations(range(size))
             for signs in product((1, -1), repeat=size) if _keeps(form, order, signs)]
    choices = [tuple(scale(maps[i], sign) for i, sign in zip(order, signs, strict=True))
               for order, signs in turns]
    return max(choices, key=lambda choice: [_spelled(poly) for poly in choice])


def _keeps(form: Polynomial, order, signs) -> bool:
    """Whether putting signs[i] * x[order[i]] for the i-th variable leaves `form` unchanged."""
    for power, coefficient in form.items():
        moved = [0] * len(order)
        for i, exponent in zip(order, power, strict=True):
            moved[i] = exponent
        sign = prod(s ** e for s, e in zip(signs, power, strict=True))
        if form.get(tuple(moved)) != sign * coefficient:
            return False
    return True


def _spelled(poly: Polynomial) -> list:
    return [(graded(power), poly[power]) for power in sorted(poly, key=graded, reverse=True)]
