"""Round-0 imitation data: a generator's certificate read as a path in the action language."""

from ananta.rls.polynomial import Polynomial, polynomial

from .actions import Action, Divide, Use, UseCancel
from .library import Library

UNIT = {"rule": "const", "value": [1, 1]}
FAMILIES = ("A.proj", "A.affine", "B.sum", "B.product", "B.substitution", "C.robinson_proj",
            "C.robinson_affine")


class Unsupported(ValueError):
    """A certificate the v0 action language cannot express."""


def path(tree: dict, arity: int, library: Library) -> list[Action]:
    """The actions that rebuild `tree`, a proof tree for a goal over `arity` variables."""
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
    names = library.entries[slot].variables
    return slot, tuple(polynomial(node["map"][name], arity) for name in names)


def _unit_squares(factor: dict, arity: int) -> tuple[Polynomial, ...]:
    """The s_i of a factor written add(const 1, sq s_1, ..., sq s_k)."""
    parts = factor["of"] if factor["rule"] == "add" else []
    if len(parts) < 2 or parts[0] != UNIT or any(part["rule"] != "sq" for part in parts[1:]):
        raise Unsupported("a divide factor must be 1 plus squares")
    return tuple(polynomial(part["factor"], arity) for part in parts[1:])
