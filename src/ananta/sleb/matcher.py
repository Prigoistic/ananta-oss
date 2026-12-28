"""One run of the lemma matching plan: train an arm on its questions, then answer sets K and U.

Every question gets one answer, the policy's likeliest token at each place. The final rows hold the
answers as text, so rules M1 to M3 can be read again without the model (`matching.marks`).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from . import matching, scored
from .matching import CHOICES, Item
from .model import Config, Model
from .tokens import INDEX, SLOTS, VOCAB, Channel
from .training import Training, fit, padded, start, trained

SMALL = Config(width=256, layers=4, heads=4)
ROOM = 24
ASKED_AT_ONCE = 64


@dataclass(frozen=True)
class Settings(Training):
    """One run of an arm. The defaults are the plan's, and S1's where it names none.
    `first_reading` is the chunk count at which a run has seen as many items as the redesign's
    arm T: 51 chunks of 768 items are 39,168."""

    arm: str = "P"
    config: Config = field(default_factory=lambda: SMALL)
    pad_multiple: int = 16
    chunk_items: int = 768
    validate_every: int = 15_000_000
    checkpoint_every: int = 5_000_000
    first_reading: int = 51

    def __post_init__(self):
        super().__post_init__()
        if self.arm not in matching.ARMS:
            raise ValueError(f"an arm is one of {', '.join(matching.ARMS)}, not {self.arm}")


def answers(model: Model, asked: Sequence[Sequence[str]]) -> list[tuple[list[str], float]]:
    """For each state, the likeliest tokens after it, through [END] or for ROOM tokens, and the
    log-chance that the first of them is `none`."""
    training = model.training
    model.eval()
    found: list = [None] * len(asked)
    ordered = sorted(range(len(asked)), key=lambda place: len(asked[place]))
    try:
        for at in range(0, len(ordered), ASKED_AT_ONCE):
            places = ordered[at:at + ASKED_AT_ONCE]
            said = _likeliest(model, [asked[place] for place in places])
            for place, one in zip(places, said, strict=True):
                found[place] = one
    finally:
        model.train(training)
    return found


def _likeliest(model, asked):
    device = next(model.parameters()).device
    rows = [list(state) for state in asked]
    readers = [Channel() for _ in rows]
    lanes = [[reader.push(token) for token in row]
             for reader, row in zip(readers, rows, strict=True)]
    length = padded(max(map(len, rows)) + ROOM, 16)
    held = torch.full((len(rows), length), INDEX["[PAD]"])
    channel = torch.zeros(len(rows), length, 3, dtype=torch.long)
    for row, (tokens, lane) in enumerate(zip(rows, lanes, strict=True)):
        held[row, :len(tokens)] = torch.tensor([INDEX[token] for token in tokens])
        channel[row, :len(tokens)] = torch.tensor(lane)
    said: list[list[str]] = [[] for _ in rows]
    none: list[float] = []
    each = torch.arange(len(rows))
    for step in range(ROOM):
        ends = torch.tensor([len(row) - 1 for row in rows])
        with torch.no_grad():
            hidden, _ = model(held.to(device), channel.to(device))
            logs = F.log_softmax(model.policy(hidden[each.to(device), ends.to(device)]).float(),
                                 dim=-1).cpu()
        if step == 0:
            none = logs[:, INDEX["none"]].tolist()
        for row, index in enumerate(logs.argmax(dim=-1).tolist()):
            if said[row][-1:] == ["[END]"]:
                continue
            token = VOCAB[index]
            held[row, len(rows[row])] = index
            channel[row, len(rows[row])] = torch.tensor(readers[row].push(token))
            rows[row].append(token)
            said[row].append(token)
        if all(answer[-1] == "[END]" for answer in said):
            break
    return list(zip(said, none, strict=True))


def ask(model: Model, arm: str, label: str, items: Sequence[Item]) -> list[dict]:
    """Every question of a set, as rows under the set's `label`. In arm P `turn` is the lemma that
    the question shows, and in arm C it is the order of the lemmas. `answer` is the policy's own,
    with the log-chance of `none` before it, and `given` is its answer once it is told a lemma that
    it must use: the one shown in arm P, and the right one in arm C."""
    alone = [((turn,), 0) for turn in range(CHOICES)]
    asked = [(item, turn, order, slot) for item in items
             for turn, (order, slot) in enumerate(
                 alone if arm == "P" else
                 [(order, order.index(item.right)) for order in matching.orders()])]
    states = [matching.question([item.forms[place] for place in order], item.axis)
              for item, _, order, _ in asked]
    told = [["open", "use", SLOTS[slot]] for *_, slot in asked]
    said = answers(model, states)
    given = answers(model, [[*state, *start] for state, start in zip(states, told, strict=True)])
    return [{"set": label, "id": item.id, "turn": turn, "answer": " ".join(own), "none": none,
             "given": " ".join([*start, *rest])}
            for (item, turn, *_), (own, none), start, (rest, _) in
            zip(asked, said, told, given, strict=True)]


def run(settings: Settings, sets: Mapping[str, list[Item]], out: Path, device: str) -> dict:
    """Train an arm under `out`, resuming from its checkpoint if there is one, and ask it the
    questions of `sets`. The record has the marks of every reading, and the final answers under
    "answers": those to the sets, and those to each item with the axis of another."""
    trainer = start(settings, out, device)
    banned = scored.banned()

    def fetch(index: int):
        return matching.chunk(settings.arm, settings.seed, index, settings.chunk_items, banned)

    def score() -> list[dict]:
        return [row for label, items in sets.items()
                for row in ask(trainer.model, settings.arm, label, items)]

    def halfway() -> dict:
        return {"items": trainer.chunk * settings.chunk_items,
                "marks": matching.marks(settings.arm, sets, score())}

    fit(trainer, fetch, halfway, out, frozenset({settings.first_reading}))

    rows, control = score(), {}
    for label, items in sets.items():
        name = f"{label}, another axis"
        mine = ask(trainer.model, settings.arm, name, matching.exchanged(items))
        control[label] = round(float(matching.slices_met(settings.arm, items, mine)), 3)
        rows += mine
    return {**trained(trainer), "marks": matching.marks(settings.arm, sets, rows),
            "met_with_another_axis": control, "answers": rows}
