"""Lemma matching: one lemma, a goal on one axis, and the first slice of the lemma's maps.

The question of the plan docs/design/2026-12-28-lemma-matching-plan.md, its training stream, the
sets it is scored on, and rules M1 to M3. A lemma here is a polynomial f(a, b) >= 0, and a slice is
the pair of maps a = i x0 + j, b = k x0 + l with integers up to HEIGHT. It fits an axis when
f(a, b) is the polynomial that the axis shows. Arm P asks about each lemma alone, and an answer is
a slice or `none`. Arm C shows all the lemmas, and its answer names one before the slice.
"""

import itertools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ananta.domains import sos
from ananta.rls.polynomial import Budget, Polynomial, compose
from ananta.rls.rules import APPLY_LEMMA, judge, obligations
from ananta.rls.statement import Statement, statement

from . import scored, synthetic
from .actions import Use
from .data import Example, goal_key
from .imitation import spelled
from .library import Library
from .steps import Open, Walk
from .tokens import (
    SLOTS,
    Malformed,
    decode_step,
    encode_action,
    encode_obligation,
    encode_poly,
)

ARMS = ("P", "C")
CHOICES = 3
HEIGHT = 2
NONE = ("none", "[END]")
KNOWN_PASS = 116
UNSEEN_PASS = 87
NAMED_PASS = Fraction(9, 10)

Maps = tuple[Polynomial, Polynomial]
_LEMMA = ("a", "b")
_SMALL = range(-HEIGHT, HEIGHT + 1)
_NEAR = [(a, b) for a in range(-2 * HEIGHT, 2 * HEIGHT + 1)
         for b in range(-2 * HEIGHT, 2 * HEIGHT + 1)]


@dataclass(frozen=True)
class Item:
    """Lemmas to choose from, the place of the one that the axis was made from, and the axis: a
    polynomial in x0 alone."""

    id: str
    forms: tuple[Polynomial, ...]
    right: int
    axis: Polynomial


def _maps(slopes: tuple[int, int], starts: tuple[int, int]) -> Maps:
    return tuple({power: Fraction(value) for power, value in (((1,), slope), ((0,), start))
                  if value} for slope, start in zip(slopes, starts, strict=True))


def _at(poly: Polynomial, point: tuple[int, ...]) -> int:
    total = 0
    for power, coefficient in poly.items():
        term = coefficient.numerator
        for x, exponent in zip(point, power, strict=True):
            term *= x ** exponent
        total += term
    return total


def fitting(form: Polynomial, axis: Polynomial) -> list[Maps]:
    """Every slice of the lemma's maps that fits the axis. Both polynomials have integer
    coefficients. The value at 0 leaves few starts, and the values at 1 and -1 few slopes."""
    zero, one, back = (_at(axis, (x,)) for x in (0, 1, -1))
    near = {point: _at(form, point) for point in _NEAR}
    return [maps for starts in itertools.product(_SMALL, repeat=2) if near[starts] == zero
            for slopes in itertools.product(_SMALL, repeat=2)
            if near[starts[0] + slopes[0], starts[1] + slopes[1]] == one
            and near[starts[0] - slopes[0], starts[1] - slopes[1]] == back
            and image(form, maps := _maps(slopes, starts)) == axis]


def image(form: Polynomial, maps: Maps) -> Polynomial:
    return compose(form, list(maps), 1, Budget())


def label(form: Polynomial, axis: Polynomial) -> Maps | None:
    """The slice that a model is taught: of those that fit, the one that spells largest."""
    return max(fitting(form, axis), key=lambda maps: [spelled(poly) for poly in maps],
               default=None)


def met(form: Polynomial, maps: Maps, axis: Polynomial) -> bool:
    """The verdict of the ontology's rule on a slice."""
    obligation = _shown(axis)
    return judge(obligation, image(form, maps)).code == "met"


def _shown(axis: Polynomial):
    return obligations(APPLY_LEMMA, Statement(("x0",), axis))[0][0]


def question(forms: Sequence[Polynomial], axis: Polynomial) -> list[str]:
    """`[LIB] lemmas [OBL] x0 : axis [ACT]`."""
    lemmas = [token for slot, form in enumerate(forms)
              for token in (SLOTS[slot], *_LEMMA, ":", *encode_poly(form, _LEMMA))]
    return ["[LIB]", *lemmas, *encode_obligation(_shown(axis), 1, visible=True)]


def answer(slot: int, maps: Maps | None) -> list[str]:
    """The one spelling of an answer, through [END]."""
    return list(NONE) if maps is None else encode_action(Open(Use(slot, maps)), 1)


def read(tokens: Sequence[str]) -> tuple[int, Maps] | None:
    """The slot and the maps of an answer, or None for `none`. Raises Malformed for tokens that
    spell no answer."""
    if tuple(tokens) == NONE:
        return None
    step = decode_step(list(tokens), 1)
    if not isinstance(step, Open) or not isinstance(step.use, Use):
        raise Malformed("an answer opens a use, or is none")
    if len(step.use.maps) != len(_LEMMA):
        raise Malformed(f"a lemma takes {len(_LEMMA)} maps")
    return step.use.slot, step.use.maps


def examples(arm: str, item: Item) -> list[Example]:
    """The training rows of an item: one for each lemma in arm P, and one in arm C."""
    if arm == "P":
        asked = [((form,), 0) for form in item.forms]
    elif arm == "C":
        asked = [(item.forms, item.right)]
    else:
        raise ValueError(f"an arm is one of {', '.join(ARMS)}, not {arm}")
    return [Example(arm, (*question(forms, item.axis),
                          *answer(slot, label(forms[slot], item.axis)))) for forms, slot in asked]


def chunk(arm: str, seed: int, index: int, items: int, banned: frozenset[str]) -> list[Example]:
    """The rows of `items` items. A pure function of its arguments, and both arms get the same
    items in the same order. No item shows a lemma whose ternary form has its `goal_key` in
    `banned`."""
    return [example for number in range(items)
            for example in examples(arm, draw(f"{seed}:{index}:{number}", banned))]


def draw(name: str, banned: frozenset[str]) -> Item:
    """A training item, a function of its name. Each lemma is a named training form or a fresh
    synthetic one, half each, and no form comes twice. The axis comes from one of them through a
    slice that uses x0. An item is drawn again when its axis is constant or fits another lemma:
    each question then has one answer."""
    rng = random.Random(f"ananta.sleb.matching:{name}")
    while True:
        forms = _forms(rng)
        if any(goal_key(form) in banned for form in forms):
            continue
        right = rng.randrange(CHOICES)
        slopes = (0, 0)
        while not any(slopes):
            slopes = rng.choice(_SMALL), rng.choice(_SMALL)
        lemmas = tuple(map(_affine, forms))
        axis = image(lemmas[right], _maps(slopes, (rng.choice(_SMALL), rng.choice(_SMALL))))
        if not any(power for (power,) in axis):
            continue
        if any(fitting(lemma, axis) for place, lemma in enumerate(lemmas) if place != right):
            continue
        return Item(name, lemmas, right, axis)


def _forms(rng: random.Random) -> list[Polynomial]:
    forms: list[Polynomial] = []
    while len(forms) < CHOICES:
        spare = [sos.FORMS[name] for name in sos.TRAIN_FORMS if sos.FORMS[name] not in forms]
        form = (rng.choice(spare) if spare and rng.random() < 0.5
                else synthetic.drawn(rng)[0])
        if form not in forms:
            forms.append(form)
    return forms


def _affine(form: Polynomial) -> Polynomial:
    """f(a, b, 1). A sextic keeps its terms apart."""
    return {power[:2]: value for power, value in form.items()}


def case(item: sos.Item, library: Library) -> Item:
    """A scored item: the affine lemmas of its library, and its goal on the first axis that the
    small steps fill, with the axis's variable called x0."""
    lemmas = [entry for entry in library.entries if entry.base is None]
    shown = Walk(statement(item.problem), library).shown(0)
    (variable,) = shown.free
    return Item(item.id, tuple(entry.target for entry in lemmas),
                [entry.id for entry in lemmas].index(item.evidence["tree"]["id"]),
                {(power[variable],): value for power, value in shown.shown.items()})


def exchanged(items: Sequence[Item]) -> list[Item]:
    """Each item with the axis of the next one that another lemma made."""
    found = []
    for at, item in enumerate(items):
        other = next(items[place % len(items)] for place in range(at + 1, at + len(items))
                     if _own(items[place % len(items)]) != _own(item))
        found.append(Item(item.id, item.forms, item.right, other.axis))
    return found


def _own(item: Item) -> Polynomial:
    return item.forms[item.right]


def orders() -> list[tuple[int, ...]]:
    """The orders in which arm C is asked: every lemma stands in every slot once."""
    return [tuple((slot + turn) % CHOICES for slot in range(CHOICES)) for turn in range(CHOICES)]


def slices_met(arm: str, items: Sequence[Item], rows: Sequence[Mapping],
               key: str = "answer") -> Fraction:
    """How many items get a slice from the right lemma that is met on the item's own axis. In arm
    P the model may answer `none`, which is a miss; with `key` "given" it is told that the lemma
    fits. Arm C is always told the right lemma, and this is the mean over the orders."""
    total = Fraction(0)
    for item, mine in _by_item(arm, items, rows):
        if arm == "P":
            total += _is_met(item, mine[item.right][key], 0)
        else:
            total += Fraction(sum(_is_met(item, row["given"], order.index(item.right))
                                  for order, row in zip(orders(), mine, strict=True)), CHOICES)
    return total


def lemmas_named(arm: str, items: Sequence[Item], rows: Sequence[Mapping]) -> Fraction:
    """For how many items the policy names a lemma that fits."""
    return sum((share for item, shares in picks(arm, items, rows)
                for form, share in zip(item.forms, shares, strict=True)
                if fitting(form, item.axis)), Fraction(0))


def picks(arm: str, items: Sequence[Item],
          rows: Sequence[Mapping]) -> list[tuple[Item, list[Fraction]]]:
    """Each item with the share of the policy's choice that each of its lemmas gets. Arm P names
    the lemma whose question gets the lowest chance of `none`, and lemmas that tie share it. Arm C
    names the lemma of its answer, or none if that does not spell one, in each of the orders."""
    found = []
    for item, mine in _by_item(arm, items, rows):
        if arm == "P":
            least = min(row["none"] for row in mine)
            named = [turn for turn, row in enumerate(mine) if row["none"] == least]
            asked = len(named)
        else:
            named = [_named(row["answer"], order)
                     for order, row in zip(orders(), mine, strict=True)]
            asked = CHOICES
        found.append((item, [Fraction(named.count(place), asked) for place in range(CHOICES)]))
    return found


def _by_item(arm, items, rows):
    """Each item with its rows: one for each lemma in arm P, one for each order in arm C."""
    asked = {(item.id, turn) for item in items for turn in range(CHOICES)}
    held = {(row["id"], row["turn"]): row for row in rows}
    if arm not in ARMS or held.keys() != asked or len(rows) != len(asked):
        raise ValueError("a run must answer every question of the set once, and no other")
    return [(item, [held[item.id, turn] for turn in range(CHOICES)]) for item in items]


def _is_met(item: Item, tokens: str, slot: int) -> bool:
    try:
        said = read(tokens.split())
    except Malformed:
        return False
    return said is not None and said[0] == slot and met(_own(item), said[1], item.axis)


def _named(tokens: str, order: tuple[int, ...]) -> int | None:
    try:
        said = read(tokens.split())
    except Malformed:
        return None
    return order[said[0]] if said is not None and said[0] < CHOICES else None


def marks(arm: str, sets: Mapping[str, Sequence[Item]], rows: Sequence[Mapping]) -> dict:
    """Rules M1 to M3 from a run's final rows on the sets "K" and "U". `met_when_told` is reported
    and decides nothing."""
    mine = {name: [row for row in rows if row["set"] == name] for name in ("K", "U")}
    met_on = {name: slices_met(arm, sets[name], mine[name]) for name in mine}
    told = {name: slices_met(arm, sets[name], mine[name], "given") for name in mine}
    named = {name: lemmas_named(arm, sets[name], mine[name]) for name in mine}
    size = {name: len(sets[name]) for name in mine}
    record = {
        "M1": {"met": met_on["K"], "met_when_told": told["K"], "of": size["K"],
               "needs": KNOWN_PASS, "passes": met_on["K"] >= KNOWN_PASS},
        "M2": {"met": met_on["U"], "met_when_told": told["U"], "of": size["U"],
               "needs": UNSEEN_PASS, "passes": met_on["U"] >= UNSEEN_PASS},
        "M3": {"named": named, "of": size, "needs": NAMED_PASS,
               "passes": all(named[name] >= NAMED_PASS * size[name] for name in mine)}}
    return _plain(record) | {"passes": all(rule["passes"] for rule in record.values())}


def by_lemma(arm: str, items: Sequence[Item], rows: Sequence[Mapping]) -> list[dict]:
    """For each lemma of a set: how many items it made, on how many of those a slice is met and a
    fitting lemma is named, and how many items of the whole set name it. Reported only."""
    chosen = picks(arm, items, rows)
    forms = []
    for item in items:
        forms += [form for form in item.forms if form not in forms]
    found = []
    for form in forms:
        own = [item for item in items if _own(item) == form]
        ids = {item.id for item in own}
        mine = [row for row in rows if row["id"] in ids]
        found.append(_plain({
            "lemma": " ".join(encode_poly(form, _LEMMA)), "items": len(own),
            "met": slices_met(arm, own, mine), "named": lemmas_named(arm, own, mine),
            "picked": sum((share for item, shares in chosen
                           for each, share in zip(item.forms, shares, strict=True)
                           if each == form), Fraction(0))}))
    return found


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(each) for key, each in value.items()}
    return round(float(value), 3) if isinstance(value, Fraction) else value


def sets() -> dict[str, list[Item]]:
    """The sets that the rules read: K and U. Both show an item's lemmas in a random order."""
    known = scored.known(scored.validation_items())
    return {"K": [shuffled(case(*pair)) for pair in known],
            "U": [case(*pair) for pair in scored.unseen()]}


def shuffled(item: Item) -> Item:
    """The item with its lemmas in a random order, a function of its id."""
    order = random.Random(f"ananta.sleb.matching.order:{item.id}").sample(range(CHOICES), CHOICES)
    return Item(item.id, tuple(item.forms[place] for place in order), order.index(item.right),
                item.axis)
