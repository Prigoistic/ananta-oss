"""After the verdict: which part of a step the trained arms cannot read.

    python -m experiments.sleb_v1.errors --checkpoints OUT --out experiments/sleb_v1/errors.json

`--checkpoints` holds the folders T0, H0 and F0, each with the run's `checkpoint.pt`. Exploratory:
written after the registered result was known, and no rule reads it. It scores the label of every
step on K, on N and on fresh items of the arm's own stream, from a chunk that no run reached. It
scores the first action on K again after the state of an item of another lemma that asks for the
same variable first, which shows how much the policy takes from the goal. It says how likely the
policy finds each lemma of the library, and compares what whole items cost the arms. Then it
searches the fresh items at the rules' budget, by family and height.

A step counts as right only in its label's spelling, so an equally good one counts as wrong. The
fresh items are other items than a run trained on, but some of them state a problem it saw.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from ananta.domains import sos
from ananta.rls.statement import statement
from ananta.sleb import data, rollout, scored, tokens
from ananta.sleb.model import Config, Model, collate, proposer
from ananta.sleb.steps import Walk

from . import admit

CHUNK = 1_000
FRESH = 600
SEARCHED = 300
BATCH = 8


def fresh(seed: int, count: int, exclude, banned) -> list[tuple]:
    """The first items of the arms' chunk `CHUNK`: kind, claim, library and each arm's example."""
    def read(family, claim, tree, library):
        return claim, library, data._arms(family, claim, tree, library, exclude, banned)

    items = []
    for number in range(count):
        name = f"ananta.sleb.data.arms:{seed}:{CHUNK}:{number}"
        first = random.Random(name)
        family = first.choice(data.ARM_FAMILIES)
        height = first.choice(sos.train_knobs(family))["height"]
        items.append((f"{family}, height {height}",
                      *data._item(random.Random(name), data.ARM_FAMILIES, read)))
    return items


def examples(cases) -> list[dict[str, data.Example]]:
    """Each arm's example of the scored items."""
    return [data._arms(item.family, statement(item.problem), item.evidence["tree"], library,
                       frozenset(), frozenset()) for item, library in cases]


def donors(cases) -> list[int]:
    """For each item the place of the next one that applies another lemma, has as many variables
    and asks for the same variable first. An answer to another variable would be no answer at all,
    whatever the policy reads."""
    asks = [(len(claim.variables), Walk(claim, library).order[0])
            for claim, library in ((statement(item.problem), library) for item, library in cases)]
    size = len(cases)
    return [next(place % size for place in range(at + 1, at + size)
                 if asks[place % size] == asks[at]
                 and cases[place % size][0].knobs["base"] != item.knobs["base"])
            for at, (item, _) in enumerate(cases)]


def exchanged(rows: list[data.Example], others: list[int]) -> list[data.Example]:
    """The first action of each example after the first state of its donor."""
    found = []
    for example, other in zip(rows, others, strict=True):
        start, end = example.spans[0]
        state = rows[other].tokens[:rows[other].spans[0][0]]
        found.append(data.Example(example.family, (*state, *example.tokens[start:end])))
    return found


def costs(model, rows: list[data.Example]) -> dict:
    """What the labels cost, in nats, and how many are the policy's first guess token by token:
    the first action, the steps after it, and the lemma that the first action names. Also the mean
    chance of each lemma there, and what all the labels of each row cost."""
    seen, right, nats, chances = Counter(), Counter(), Counter(), Counter()
    items = [0.0] * len(rows)
    device = next(model.parameters()).device
    ordered = sorted(range(len(rows)), key=lambda place: len(rows[place].tokens))
    for at in range(0, len(ordered), BATCH):
        places = ordered[at:at + BATCH]
        group = [rows[place] for place in places]
        batch = collate(group)
        with torch.no_grad():
            hidden, _ = model(batch.tokens.to(device), batch.lanes.to(device))
            logs = F.log_softmax(model.policy(hidden).float(), dim=-1).cpu()
        for line, place, example in zip(logs, places, group, strict=True):
            for number, (start, end) in enumerate(example.spans):
                label = torch.tensor([tokens.INDEX[token] for token in example.tokens[start:end]])
                said = line[start - 1:end - 1]
                cost = -said.gather(1, label[:, None])[:, 0]
                hit = said.argmax(dim=1) == label
                items[place] += cost.sum().item()
                parts = {"first action" if number == 0 else "later steps": slice(None)}
                if number == 0:
                    lemma = next(offset for offset, token in enumerate(example.tokens[start:end])
                                 if token in tokens.SLOTS)
                    parts["lemma"] = slice(lemma, lemma + 1)
                    for slot in tokens.SLOTS:
                        chances[slot] += said[lemma, tokens.INDEX[slot]].exp().item()
                for name, part in parts.items():
                    seen[name] += 1
                    right[name] += bool(hit[part].all())
                    nats[name] += cost[part].sum().item()
    record = {name: {"labels": seen[name], "first_guess_right": right[name],
                     "nats": round(nats[name] / seen[name], 3)} for name in seen}
    return record | {
        "chance_of_lemma": {slot: round(total / len(rows), 3) for slot, total in chances.items()
                            if total / len(rows) >= 0.001},
        "nats_by_item": [round(cost, 3) for cost in items]}


def dearer(one: list[float], other: list[float]) -> dict:
    """How many nats more an item costs `one` than `other`, with the 95% bootstrap interval."""
    gaps = [a - b for a, b in zip(one, other, strict=True)]
    rng = random.Random("ananta.sleb_v1.errors")
    means = sorted(sum(rng.choices(gaps, k=len(gaps))) / len(gaps) for _ in range(10_000))
    return {"mean": round(sum(gaps) / len(gaps), 3),
            "interval": [round(means[250], 3), round(means[-251], 3)]}


def searched(model, arm: str, items: list[tuple]) -> dict:
    """The arm's own search of fresh items, at the budget of the rules."""
    propose = proposer(model, generator=torch.Generator().manual_seed(0))
    kinds: dict[str, dict] = {}
    for kind, claim, library, _ in items:
        if arm == "F":
            attempt = rollout.solve(propose, claim, library, scored.RULE_BUDGET)
        else:
            attempt = rollout.solve_in_steps(propose, Walk(claim, library), scored.RULE_BUDGET,
                                             arm == "T")
        count = kinds.setdefault(kind, {"solved": 0, "of": 0})
        count["solved"] += attempt.solved
        count["of"] += 1
    return dict(sorted(kinds.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    validation = scored.validation_items()
    cases = scored.known(validation)
    known, new, others = examples(cases), examples(scored.new(admit.view())), donors(cases)
    items = fresh(0, FRESH, scored.withheld(validation), scored.banned())
    record = {"exploratory": True, "seed": 0, "fresh_chunk": CHUNK, "arms": {}}
    for arm in data.ARMS:
        saved = torch.load(args.checkpoints / f"{arm}0" / "checkpoint.pt", map_location=device,
                           weights_only=True)
        if (saved["settings"]["arm"], saved["settings"]["seed"]) != (arm, 0):
            raise ValueError(f"the checkpoint in {arm}0 is of another run")
        if saved["chunk"] > CHUNK:
            raise ValueError(f"the run trained on chunk {CHUNK}")
        model = Model(Config(**saved["settings"]["config"])).to(device).eval()
        model.load_state_dict(saved["model"])
        mine = [row[arm] for row in known]
        record["arms"][arm] = {
            "trained_tokens": saved["tokens"],
            "K": costs(model, mine),
            "K, goals exchanged": costs(model, exchanged(mine, others)),
            "N": costs(model, [row[arm] for row in new]),
            "fresh": costs(model, [row[arm] for *_, row in items]),
            "fresh, searched": searched(model, arm, items[:SEARCHED])}
    record["item_costs"] = {
        f"{one} less {other}, {name}": dearer(*(record["arms"][arm][name]["nats_by_item"]
                                                for arm in (one, other)))
        for one, other in (("H", "T"), ("F", "T")) for name in ("K", "N", "fresh")}
    args.out.write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
