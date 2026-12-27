"""Round 0: imitation on a stream of kernel-checked examples, then policy-only solve rates.

`run` trains the policy on fresh chunks of `data.chunk` until a token budget is spent, validates
with `rollout.solve` on held-in items, and returns the record the S1 stop rule reads. The kernel
judges every solved item once more before it counts.
"""

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from ananta.domains import sos
from ananta.rls import VERSION, check_request
from ananta.rls.statement import statement

from . import data, rollout, scored
from .actions import evidence
from .library import standard
from .model import Model, proposer
from .training import Training, fit, start, trained


@dataclass(frozen=True)
class Settings(Training):
    """One round-0 run. The defaults are the registered S1 run."""

    budget: int = scored.BUDGETS[-1]
    validation_seeds: tuple[int, ...] = scored.VALIDATION_SEEDS
    validation_per_family: int = scored.VALIDATION_PER_FAMILY
    gate_items_during: int = 48
    other_items_at_end: int = 50

    def __post_init__(self):
        super().__post_init__()
        if self.budget not in scored.BUDGETS:
            raise ValueError(f"the tables report budgets {scored.BUDGETS}, not {self.budget}")


def wilson(solved: int, total: int) -> list[float]:
    """The Wilson 95% interval for `solved` of `total`."""
    z = 1.959964
    share = solved / total
    scale = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / scale
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / scale
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rates(rows: list[dict], budget: int) -> dict:
    """Solve rate at each checker budget up to `budget`, read from searches run at `budget`: a
    smaller search finds a solve just when the larger one found it within the smaller one's
    checks and samples (`rollout.within`)."""
    table = {}
    for smaller in (b for b in scored.BUDGETS if b <= budget):
        solved = sum(row["solved"] and rollout.within(smaller, row["checks"], row["taken"])
                     for row in rows)
        table[str(smaller)] = {"solved": solved, "of": len(rows), "rate": solved / len(rows),
                               "interval": wilson(solved, len(rows))}
    return table


def search(model: Model, items: list[sos.Item], settings: Settings, seed: int) -> list[dict]:
    """One policy-only search per item on the evaluation library. A solved item counts only
    after the kernel proves its path once more, from the item's own problem record."""
    library = standard()
    propose = proposer(model, generator=torch.Generator().manual_seed(seed))
    rows = []
    for item in items:
        attempt = rollout.solve(propose, statement(item.problem), library, settings.budget)
        if attempt.solved:
            judged = check_request({"version": VERSION, "problem": item.problem,
                                    "evidence": evidence(list(attempt.steps), library)})
            if judged["verdict"] != "PROVED":
                raise RuntimeError(f"the kernel refused a path the search called solved: {judged}")
        rows.append({"family": item.family, "id": item.id, "knobs": item.knobs,
                     "gated": scored.gated(item), "solved": attempt.solved,
                     "checks": attempt.checks, "taken": attempt.taken,
                     "samples": attempt.samples, "sampled_tokens": attempt.tokens,
                     "codes": dict(attempt.codes)})
    return rows


def summary(rows: list[dict], budget: int) -> dict:
    codes: Counter[str] = Counter()
    for row in rows:
        codes.update(row["codes"])
    return {"rates": rates(rows, budget), "codes": dict(sorted(codes.items())),
            "checks": sum(row["checks"] for row in rows),
            "taken": sum(row["taken"] for row in rows),
            "samples": sum(row["samples"] for row in rows),
            "sampled_tokens": sum(row["sampled_tokens"] for row in rows)}


def run(settings: Settings, out: Path, device: str) -> dict:
    """Train round 0 under `out`, resuming from its checkpoint if there is one, and return the
    record: the loss curve, the validations along the way, the final solve rates, and under
    "searches" every search behind them."""
    trainer = start(settings, out, device)
    validation = scored.validation_items(settings.validation_seeds,
                                         settings.validation_per_family)
    exclude = scored.withheld(validation)
    during = [item for item in validation["A.affine"]
              if scored.gated(item)][:settings.gate_items_during]

    def fetch(index: int):
        return data.chunk(settings.seed, index, settings.chunk_items, exclude)

    def validate(items: list[sos.Item], seed: int, final: bool) -> list[dict]:
        rows = search(trainer.model, items, settings, seed)
        trainer.searches.extend({"trained_tokens": trainer.tokens, "final": final, **row}
                                for row in rows)
        return rows

    def halfway() -> dict:
        rows = validate(during, seed=trainer.tokens, final=False)
        return {"gate": rates(rows, settings.budget)}

    fit(trainer, fetch, halfway, out)

    at_end = validation["A.affine"] + [item for family, items in validation.items()
                                       if family != "A.affine"
                                       for item in items[:settings.other_items_at_end]]
    rows = validate(at_end, seed=settings.seed, final=True)
    final = {}
    for family in data.FAMILIES:
        mine = [row for row in rows if row["family"] == family]
        groups: dict[str, list[dict]] = {}
        for row in mine:
            groups.setdefault(scored.size(row["knobs"]), []).append(row)
        final[family] = {**summary(mine, settings.budget),
                         "by_size": {name: rates(group, settings.budget)
                                     for name, group in sorted(groups.items())}}
    gate = rates([row for row in rows if row["gated"]], settings.budget)[str(settings.budget)]
    return {
        **trained(trainer), "final": final,
        "searches": trainer.searches,
        "stop_rule": {"items": "A.affine, height 2", "budget": settings.budget,
                      "threshold": scored.THRESHOLD, **gate,
                      "passes": gate["rate"] > scored.THRESHOLD},
    }
