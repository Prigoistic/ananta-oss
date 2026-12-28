"""After the verdict: does a trained arm read a lemma, or remember the ones it trained on?

    python -m experiments.matching.errors --runs OUT --out experiments/matching/errors.json

`--runs` holds the folders of finished runs, each with its `checkpoint.pt`. Exploratory: written
after the first readings were known, and no rule reads it. It asks each arm fresh items of its own
stream, from a chunk that no run reached, by the kind of the right lemma: a named one, a synthetic
one that the run was shown, as the right lemma or beside it, or a synthetic one that it never was,
up to the names and signs of the variables. Beside the slices that are met it counts those that are
right at x0 = 0, where only the constants of the two maps matter, and those that are met on the
item's own lemma when another item's lemma is shown in its place: a policy that reads the axis
alone would lose nothing by that. A policy that knows the named lemmas by heart can rule them out,
so the lemmas named are also counted on the items that offer synthetic lemmas alone.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from ananta.domains import sos
from ananta.rls.polynomial import Polynomial
from ananta.sleb import matching, scored
from ananta.sleb.data import goal_key
from ananta.sleb.matcher import ask
from ananta.sleb.matching import Item
from ananta.sleb.model import Config, Model
from ananta.sleb.tokens import Malformed

from .verdict import RUNS

CHUNK = 1_000
FRESH = 3_000
WORKERS = 4


def shown(seed: int, items: int, banned: frozenset[str], chunk: int) -> set[str]:
    """The keys of the lemmas that a chunk shows."""
    forms = {frozenset(form.items()) for number in range(items)
             for form in matching.draw(f"{seed}:{chunk}:{number}", banned).forms}
    return {goal_key(dict(form)) for form in forms}


def named_lemmas() -> list[Polynomial]:
    return [matching.affine(sos.FORMS[name]) for name in sos.TRAIN_FORMS]


def fresh(seed: int, seen: set[str], banned: frozenset[str]) -> dict[str, list[Item]]:
    """The first items of the seed's chunk `CHUNK` by the kind of their right lemma."""
    named = named_lemmas()
    kinds: dict[str, list[Item]] = {"named": [], "synthetic, shown": [], "synthetic, new": []}
    for number in range(FRESH):
        item = matching.draw(f"{seed}:{CHUNK}:{number}", banned)
        form = item.forms[item.right]
        kinds["named" if form in named else "synthetic, shown" if goal_key(form) in seen
              else "synthetic, new"].append(item)
    return kinds


def swapped(items: Sequence[Item]) -> list[Item]:
    """Each item with the right lemma of the next one whose own does not fit its axis."""
    found = []
    for at, item in enumerate(items):
        others = (items[place % len(items)] for place in range(at + 1, at + len(items)))
        other = next(form for form in (each.forms[each.right] for each in others)
                     if form not in item.forms and not matching.fitting(form, item.axis))
        forms = tuple(other if place == item.right else form
                      for place, form in enumerate(item.forms))
        found.append(Item(item.id, forms, item.right, item.axis))
    return found


def right_at_zero(form: Polynomial, answer: str, axis: Polynomial) -> bool:
    """Whether the answer's constants give the axis's value at x0 = 0."""
    try:
        said = matching.read(answer.split())
    except Malformed:
        return False
    if said is None:
        return False
    starts = tuple({power: value for power, value in poly.items() if power == (0,)}
                   for poly in said[1])
    return matching.image(form, starts).get((0,), 0) == axis.get((0,), 0)


def read(model, arm: str, items: Sequence[Item]) -> dict:
    """What an arm does on a set of items, told the right lemma where the count says so."""
    rows = ask(model, arm, "", items)
    by_id: Mapping[str, Item] = {item.id: item for item in items}
    mine = [(by_id[row["id"]], row) for row in rows
            if arm == "C" or row["turn"] == by_id[row["id"]].right]
    zero = sum(right_at_zero(item.forms[item.right], row["given"], item.axis)
               for item, row in mine)
    known = named_lemmas()
    strange = [item for item in items if not any(form in known for form in item.forms)]
    ids = {item.id for item in strange}
    theirs = [row for row in rows if row["id"] in ids]
    return {"items": len(items),
            "met": round(float(matching.slices_met(arm, items, rows, "given")), 1),
            "right_at_zero": round(zero * len(items) / len(mine), 1),
            "named": round(float(matching.lemmas_named(arm, items, rows)), 1),
            "without_named_lemmas": {
                "items": len(strange),
                "named": round(float(matching.lemmas_named(arm, strange, theirs)), 1)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    banned, sets = scored.banned(), matching.sets()
    record: dict = {"exploratory": True, "fresh_chunk": CHUNK, "runs": {}}
    for name, (arm, seed, _) in RUNS.items():
        path = args.runs / name / "checkpoint.pt"
        if not path.exists():
            continue
        saved = torch.load(path, map_location=device, weights_only=True)
        settings = saved["settings"]
        if (settings["arm"], settings["seed"]) != (arm, seed) or saved["chunk"] > CHUNK:
            raise ValueError(f"{path} is not a checkpoint of {name}")
        with ProcessPoolExecutor(WORKERS) as pool:
            seen = set().union(*pool.map(
                partial(shown, seed, settings["chunk_items"], banned), range(saved["chunk"]),
                chunksize=8))
        model = Model(Config(**settings["config"])).to(device).eval()
        model.load_state_dict(saved["model"])
        kinds = fresh(seed, seen, banned)
        record["runs"][name] = {
            "tokens": saved["tokens"], "lemmas_shown": len(seen),
            **{label: read(model, arm, items) for label, items in (sets | kinds).items()}}
        for label in ("synthetic, shown", "synthetic, new"):
            rows = ask(model, arm, "", swapped(kinds[label]))
            record["runs"][name][label]["met_with_another_lemma_shown"] = round(
                float(matching.slices_met(arm, kinds[label], rows, "given")), 1)
    args.out.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
