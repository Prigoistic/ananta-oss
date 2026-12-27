"""One run of the redesign: an arm trained on its stream, then scored on the frozen sets K and N.

Arm T takes small steps and sees their obligations, arm H takes the same steps and sees only which
variable is next, and arm F writes a whole action, as S1 did. Every search spends
`scored.RULE_BUDGET` checks. Rows carry the proof of each solved item, so rules G1 to G3 can be
read again from the committed rows and the kernel alone (`scored.solved`, `scored.verdict`).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from ananta.domains import sos
from ananta.rls import standing
from ananta.rls.rules import Obligation
from ananta.rls.statement import Statement, statement

from . import data, rollout, scored
from .actions import evidence
from .library import Library, standard
from .model import Propose, proposer
from .steps import Walk
from .training import Training, fit, start, trained

Case = tuple[sos.Item, Library]


@dataclass(frozen=True)
class Settings(Training):
    """One run of an arm. The defaults are the redesign's, and S1's where it names none."""

    arm: str = "T"
    tokens: int = scored.RUN_TOKENS
    validate_every: int = 5_000_000
    validation_seeds: tuple[int, ...] = scored.VALIDATION_SEEDS
    validation_per_family: int = scored.VALIDATION_PER_FAMILY
    known_items_during: int = 48

    def __post_init__(self):
        super().__post_init__()
        if self.arm not in data.ARMS:
            raise ValueError(f"an arm is one of {', '.join(data.ARMS)}, not {self.arm}")


class Misled(Walk):
    """A walk whose transcript shows another goal's obligations. Its judge is the goal's own."""

    def __init__(self, claim: Statement, library: Library, other: Statement):
        super().__init__(claim, library)
        self._other = Walk(other, library)

    def shown(self, filled: int) -> Obligation:
        mine, theirs = super().shown(filled), self._other.shown(filled)
        (variable,), (source,) = mine.free, theirs.free
        arity = len(self.order)
        return replace(mine, shown={
            tuple(power[source] if place == variable else 0 for place in range(arity)): value
            for power, value in theirs.shown.items()})


def misled(cases: Sequence[Case]) -> list[Walk]:
    """For each case, a walk that shows the obligations of the next case that has as many variables
    and applies another lemma, so what it shows is wrong for the choice of the lemma too."""
    claims = [statement(item.problem) for item, _ in cases]
    walks = []
    for at, (claim, (_, library)) in enumerate(zip(claims, cases, strict=True)):
        other = next(claims[place % len(cases)] for place in range(at + 1, at + len(cases))
                     if _differ(cases[at][0].knobs, cases[place % len(cases)][0].knobs))
        walks.append(Misled(claim, library, other))
    return walks


def _differ(knobs: dict, others: dict) -> bool:
    return knobs["vars"] == others["vars"] and knobs["base"] != others["base"]


def without_new(cases: Sequence[Case]) -> list[Case]:
    """The cases with every lemma gone from their libraries that is not a standing one."""
    kept = {lemma.id for lemma in standard().entries}
    return [(item, Library(tuple(lemma for lemma in library.entries if lemma.id in kept)))
            for item, library in cases]


def search(propose: Propose, arm: str, label: str, cases: Sequence[Case],
           walks: Sequence[Walk] | None = None) -> list[dict]:
    """One search for each case, as rows under the set's `label`. `walks` stand in for the cases'
    own. A row's `proof` is the tree the search ended with, or None."""
    rows = []
    for at, (item, library) in enumerate(cases):
        claim = statement(item.problem)
        if arm == "F":
            attempt = rollout.solve(propose, claim, library, scored.RULE_BUDGET)
        else:
            walk = walks[at] if walks else Walk(claim, library)
            attempt = rollout.solve_in_steps(propose, walk, scored.RULE_BUDGET, arm == "T")
        proof = evidence(list(attempt.steps), library)["tree"] if attempt.solved else None
        rows.append({"set": label, "id": item.id, "size": scored.size(item.knobs),
                     "checks": attempt.checks, "taken": attempt.taken,
                     "samples": attempt.samples, "sampled_tokens": attempt.tokens,
                     "codes": dict(attempt.codes), "proof": proof})
    return rows


def run(settings: Settings, new: list[Case], out: Path, device: str) -> dict:
    """Train an arm under `out`, resuming from its checkpoint if there is one, and score it on K
    and on `new`, which is `scored.new` of the view that holds the new lemmas. Arm T is also
    scored with the wrong obligations on both sets, and on N without the item's lemma.

    Returns the record, with every search under "searches": the rows of the curve carry the tokens
    trained when they ran and "final" false."""
    trainer = start(settings, out, device)
    validation = scored.validation_items(settings.validation_seeds,
                                         settings.validation_per_family)
    known = scored.known(validation)
    exclude, banned = scored.withheld(validation), scored.banned()

    def fetch(index: int):
        return data.arm_chunk(settings.arm, settings.seed, index, settings.chunk_items, exclude,
                              banned)

    def score(seed: int, final: bool, sets: dict[str, tuple]) -> list[dict]:
        propose = proposer(trainer.model, generator=torch.Generator().manual_seed(seed))
        rows = [row for label, given in sets.items()
                for row in search(propose, settings.arm, label, *given)]
        trainer.searches.extend({"trained_tokens": trainer.tokens, "final": final, **row}
                                for row in rows)
        return rows

    def halfway() -> dict:
        rows = score(trainer.tokens, False, {"K": (known[:settings.known_items_during],)})
        return {"known": {"solved": sum(row["proof"] is not None for row in rows),
                          "of": len(rows)}}

    fit(trainer, fetch, halfway, out)

    sets = {"K": (known,), "N": (new,)}
    if settings.arm == "T":
        sets |= {"K, wrong obligations": (known, misled(known)),
                 "N, wrong obligations": (new, misled(new)),
                 "N, lemma removed": (without_new(new),)}
    rows = score(settings.seed, True, sets)
    return {**trained(trainer), "ontology": standing.ANCHOR,
            "final": {label: {"solved": sum(row["proof"] is not None for row in rows
                                            if row["set"] == label), "of": len(given[0])}
                      for label, given in sets.items()},
            "searches": trainer.searches}
