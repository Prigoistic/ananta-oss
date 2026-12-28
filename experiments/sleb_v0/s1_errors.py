"""S1, after the stop rule: which part of an A.affine action the trained policy cannot read.

    PYTHONPATH=src python experiments/sleb_v0/s1_errors.py --checkpoint RUN/checkpoint.pt \
        --out experiments/sleb_v0/s1_errors.json

Exploratory: written after the registered result was known, and no rule reads it. It scores the
canonical action token by token on the gate items and on fresh A.affine training draws from chunks
the run never reached. It scores the gate items again with their goals exchanged, which shows how
much the policy takes from the goal, then samples each gate item 64 times and says how much of each
action is right.

S1's checkpoint loads only at a revision with S1's vocabulary of 63 words, up to 7d89689.
"""

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import repeat
from pathlib import Path

import torch
import torch.nn.functional as F

from ananta.domains import sos
from ananta.rls.polynomial import scale
from ananta.rls.statement import statement
from ananta.sleb import data, imitation, scored, tokens
from ananta.sleb.actions import Use
from ananta.sleb.library import standard
from ananta.sleb.model import Config, Model, collate, proposer

FRESH = range(1_000, 1_012)
CHUNK_ITEMS = 256
SAMPLES = 64
BATCH = 16
NAMED = {name: sos.dehomogenized(sos.FORMS[name]) for name in sos.TRAIN_FORMS}


def gate_examples(items):
    library = standard()
    for item in items:
        claim = statement(item.problem)
        arity = len(claim.variables)
        (action,) = imitation.path(item.evidence["tree"], arity, library)
        state = tokens.encode_state(library, claim.target, arity)
        yield data.Example(item.family, (*state, *tokens.encode_action(action, arity)))


def cut(example) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The state and the action of an example that holds one action."""
    ((start, _),) = example.spans
    return example.tokens[:start], example.tokens[start:]


def arity_of(example) -> int:
    goal = example.tokens.index("[GOAL]")
    return example.tokens.index(":", goal) - goal - 1


def named(example) -> bool:
    _, action = cut(example)
    slot = action[1]
    at = example.tokens.index(slot)
    end = next(i for i in range(at + 1, len(example.tokens))
               if example.tokens[i] in tokens.SLOTS or example.tokens[i] == "[GOAL]")
    body = list(example.tokens[example.tokens.index(":", at) + 1:end])
    return any(body == tokens.encode_poly(form, sos.AFFINE) for form in NAMED.values())


def roles(action: tuple[str, ...]) -> list[str]:
    """What each token of `use Lk map , map [END]` says: the move, the lemma, a map's linear part,
    or its offset. The token that ends a map belongs to the offset: it says there is no more."""
    found = ["move", "lemma"]
    name, body = "a", action[2:]
    for at, token in enumerate(body):
        if token in (",", "[END]"):
            found.append(f"{name} offset")
            name = "b"
            continue
        term = at + (token in ("+", "-"))
        while body[term] in tokens.DIGITS:
            term += 1
        linear = token in tokens.GOAL_VARIABLES or body[term] in tokens.GOAL_VARIABLES
        found.append(f"{name} linear" if linear else f"{name} offset")
    return found


def scores(model, examples) -> dict:
    """Mean nats an action costs by role, the share of its tokens guessed first, the mean and the
    quartiles of the chance that one sample is the canonical action, and the share of actions
    expected within 64 samples: as it is, and if a part of the action cost nothing."""
    nats, right, seen, costs = defaultdict(float), defaultdict(int), defaultdict(int), []
    device = next(model.parameters()).device
    ordered = sorted(examples, key=lambda example: len(example.tokens))
    with torch.no_grad():
        for at in range(0, len(ordered), BATCH):
            group = ordered[at:at + BATCH]
            batch = collate(group)
            hidden, _ = model(batch.tokens.to(device), batch.lanes.to(device))
            logs = F.log_softmax(model.policy(hidden).float(), dim=-1).cpu()
            for row, example in enumerate(group):
                state, action = cut(example)
                cost_of = defaultdict(float)
                for offset, (token, role) in enumerate(zip(action, roles(action), strict=True)):
                    line = logs[row, len(state) - 1 + offset]
                    cost = -line[tokens.INDEX[token]].item()
                    cost_of[role] += cost
                    nats[role] += cost
                    right[role] += int(line.argmax()) == tokens.INDEX[token]
                    seen[role] += 1
                costs.append(cost_of)
    size = len(examples)

    def expected(free) -> float:
        chances = (math.exp(-sum(cost for role, cost in cost_of.items() if role not in free))
                   for cost_of in costs)
        return sum(1 - (1 - chance) ** SAMPLES for chance in chances) / size

    chances = sorted(math.exp(-sum(cost_of.values())) for cost_of in costs)
    return {"actions": size, "nats_per_action": sum(nats.values()) / size,
            "nats_by_role": {role: nats[role] / size for role in sorted(nats)},
            "first_guess_right": {role: right[role] / seen[role] for role in sorted(seen)},
            "chance_of_one_sample": {"mean": sum(chances) / size,
                                     "quartiles": [chances[size * q // 4] for q in (1, 2, 3)]},
            "expected_within_64": {"as it is": expected(()), "lemma free": expected(("lemma",)),
                                   "offsets free": expected(("a offset", "b offset")),
                                   "linear parts free": expected(("a linear", "b linear"))}}


def exchanged(examples) -> list:
    """Each action after the state of the next example with as many variables and another goal."""
    found = []
    for at, example in enumerate(examples):
        state, action = cut(example)
        others = [cut(other)[0] for other in examples[at + 1:] + examples[:at]
                  if arity_of(other) == arity_of(example) and cut(other)[0] != state]
        found.append(data.Example(example.family, (*others[0], *action)))
    return found


def linear_part(poly):
    return {power: value for power, value in poly.items() if any(power)}


def turns(maps, form):
    """Every equivalent writing of `maps` under the form's symmetries."""
    for order in ((0, 1), (1, 0)):
        for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            if imitation._keeps(form, order, signs):
                yield tuple(scale(maps[i], Fraction(s)) for i, s in zip(order, signs, strict=True))


def sampled(model, examples) -> dict:
    """How much of each sampled action is right, up to the symmetries of the lemma's form."""
    propose = proposer(model, generator=torch.Generator().manual_seed(0))
    library = standard()
    count, items = defaultdict(int), defaultdict(int)
    for example in examples:
        arity = arity_of(example)
        state, spelling = cut(example)
        truth = tokens.decode_action(list(spelling), arity)
        form = library.entries[truth.slot].target
        writings = list(turns(truth.maps, form))
        hits = defaultdict(bool)
        for spelled in propose(list(state), SAMPLES):
            count["samples"] += 1
            try:
                action = tokens.decode_action(spelled, arity)
            except tokens.Malformed:
                continue
            if not isinstance(action, Use) or len(action.maps) != 2:
                continue
            hits["use, two maps"] = True
            count["use, two maps"] += 1
            if action.slot != truth.slot:
                continue
            parts = [linear_part(poly) for poly in action.maps]
            for name, good in {
                    "right lemma": True,
                    "one linear part right": any(linear_part(w[i]) == parts[i]
                                                 for w in writings for i in (0, 1)),
                    "both linear parts right": any([linear_part(m) for m in w] == parts
                                                   for w in writings),
                    "all right": any(w == action.maps for w in writings)}.items():
                count[name] += good
                hits[name] |= good
        for name, hit in hits.items():
            items[name] += hit
    return {"items": len(examples), "samples": count.pop("samples"),
            "share_of_samples": {name: n / (len(examples) * SAMPLES) for name, n in count.items()},
            "items_with_any": dict(items)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = Model(Config(**saved["settings"]["config"])).to(device).eval()
    model.load_state_dict(saved["model"])

    validation = scored.validation_items()
    gate = list(gate_examples(item for item in validation["A.affine"] if scored.gated(item)))
    exclude = scored.withheld(validation)
    if saved["chunk"] > FRESH.start:
        raise ValueError(f"the run trained on chunk {FRESH.start}")
    with ProcessPoolExecutor(max_workers=4) as pool:
        chunks = pool.map(data.chunk, repeat(saved["settings"]["seed"]), FRESH,
                          repeat(CHUNK_ITEMS), repeat(exclude))
        fresh = [example for chunk in chunks for example in chunk if example.family == "A.affine"]
    groups = {"gate, 2 variables": [e for e in gate if arity_of(e) == 2],
              "gate, 3 variables": [e for e in gate if arity_of(e) == 3]}
    for example in fresh:
        kind = "named" if named(example) else "synthetic"
        groups.setdefault(f"fresh {kind}, {arity_of(example)} variables", []).append(example)
    record = {"trained_tokens": saved["tokens"], "exploratory": True,
              "fresh_chunks": [FRESH.start, FRESH.stop],
              "scores": {"gate": scores(model, gate),
                         "gate, goals exchanged": scores(model, exchanged(gate)),
                         **{name: scores(model, groups[name]) for name in sorted(groups)}},
              "sampled": sampled(model, gate)}
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
