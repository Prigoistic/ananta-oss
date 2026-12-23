"""Round 0: imitation on a stream of kernel-checked examples, then policy-only solve rates.

`run` trains the policy on fresh chunks of `data.chunk` until a token budget is spent, validates
with `rollout.solve` on held-in items, and returns the record the S1 stop rule reads. The kernel
judges every solved item once more before it counts. A run resumed from its checkpoint sees the
same chunks, batches and learning rates as an uninterrupted one.
"""

import json
import math
import platform
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ananta.domains import sos
from ananta.rls import VERSION, check_request
from ananta.rls.statement import statement

from . import data, rollout
from .actions import evidence
from .library import standard
from .model import Config, Model, collate, policy_loss, proposer

EVALUATION_SEEDS = (0, 1, 2)
EVALUATION_PER_FAMILY = 8
BUDGETS = (1, 4, 16, 64)
THRESHOLD = 0.10


@dataclass(frozen=True)
class Settings:
    """One round-0 run. The defaults are the registered S1 run."""

    config: Config = field(default_factory=Config)
    seed: int = 0
    tokens: int = 75_000_000
    batch_tokens: int = 6_144
    chunk_items: int = 256
    learning_rate: float = 3e-4
    final_rate: float = 3e-5
    warmup_steps: int = 1_000
    weight_decay: float = 0.1
    clip: float = 1.0
    budget: int = 64
    validation_seeds: tuple[int, ...] = tuple(range(2000, 2008))
    validation_per_family: int = 100
    validate_every: int = 7_500_000
    gate_items_during: int = 48
    other_items_at_end: int = 50
    checkpoint_every: int = 2_500_000


def evaluation_keys() -> frozenset[str]:
    """The problems of the committed benchmark items, in every family. Only S3 scores them."""
    return frozenset(data.problem_key(item.problem) for seed in EVALUATION_SEEDS
                     for item in sos.generate(seed, EVALUATION_PER_FAMILY))


def validation_items(settings: Settings, exclude: frozenset[str]) -> dict[str, list[sos.Item]]:
    """Held-in items by family: the train split of fresh seeds, one item per problem and none
    whose problem is in `exclude`."""
    seen = set(exclude)
    items: dict[str, list[sos.Item]] = {family: [] for family in data.FAMILIES}
    for seed in settings.validation_seeds:
        generated = sos.generate(seed, settings.validation_per_family, data.FAMILIES)
        for item in sos.split(generated)["train"]:
            key = data.problem_key(item.problem)
            if key not in seen:
                seen.add(key)
                items[item.family].append(item)
    return items


def gated(item: sos.Item) -> bool:
    """Whether the stop rule reads this item. Height-1 maps are few enough to guess without
    reading the goal (experiments/sleb_v0/blind_control.py), so they show nothing."""
    return item.family == "A.affine" and item.knobs["height"] == 2


def batches(examples, limit: int, rng: random.Random) -> list[list]:
    """Examples grouped by length so that a padded batch holds at most `limit` tokens, in random
    batch order. An example longer than `limit` is a batch of its own."""
    groups: list[list] = []
    group: list = []
    for example in sorted(examples, key=lambda example: len(example.tokens)):
        if group and (len(group) + 1) * len(example.tokens) > limit:
            groups.append(group)
            group = []
        group.append(example)
    if group:
        groups.append(group)
    rng.shuffle(groups)
    return groups


def rate(settings: Settings, step: int, tokens: int) -> float:
    """Linear warm-up over steps, then cosine decay over the token budget."""
    warm = min(1.0, (step + 1) / settings.warmup_steps)
    progress = min(1.0, tokens / settings.tokens)
    span = settings.learning_rate - settings.final_rate
    return warm * (settings.final_rate + span * 0.5 * (1 + math.cos(math.pi * progress)))


def wilson(solved: int, total: int) -> list[float]:
    """The Wilson 95% interval for `solved` of `total`."""
    z = 1.959964
    share = solved / total
    scale = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / scale
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / scale
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rates(rows: list[dict], budget: int) -> dict:
    """Solve rate within each checker budget up to `budget`, from searches run at `budget`."""
    table = {}
    for within in (b for b in BUDGETS if b <= budget):
        solved = sum(row["solved"] and row["checks"] <= within for row in rows)
        table[str(within)] = {"solved": solved, "of": len(rows), "rate": solved / len(rows),
                              "interval": wilson(solved, len(rows))}
    return table


class Trainer:
    """A model, its optimizer and how far the run has come. It owns all training state."""

    def __init__(self, settings: Settings, device: str):
        torch.manual_seed(settings.seed)
        self.settings = settings
        self.device = device
        self.model = Model(settings.config).to(device)
        matrices = [p for p in self.model.parameters() if p.dim() >= 2]
        others = [p for p in self.model.parameters() if p.dim() < 2]
        self.optimizer = torch.optim.AdamW(
            [{"params": matrices, "weight_decay": settings.weight_decay},
             {"params": others, "weight_decay": 0.0}],
            lr=settings.learning_rate, betas=(0.9, 0.95))
        self.step = 0
        self.tokens = 0
        self.chunk = 0
        self.seconds = 0.0
        self.waited = 0.0
        self.curve: list[dict] = []
        self.validations: list[dict] = []
        self.searches: list[dict] = []

    @property
    def done(self) -> bool:
        return self.tokens >= self.settings.tokens

    def train(self, examples) -> None:
        """Train on chunk number `self.chunk`, stopping inside it once the budget is spent."""
        settings = self.settings
        order = random.Random(f"ananta.sleb.round0.batches:{settings.seed}:{self.chunk}")
        started = time.perf_counter()
        losses, before = [], self.tokens
        self.model.train()
        for group in batches(examples, settings.batch_tokens, order):
            if self.done:
                break
            for parameters in self.optimizer.param_groups:
                parameters["lr"] = rate(settings, self.step, self.tokens)
            loss = policy_loss(self.model, collate(group))
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), settings.clip)
            self.optimizer.step()
            losses.append(loss.item())
            if not math.isfinite(losses[-1]):
                raise RuntimeError(f"the loss is {losses[-1]} at step {self.step}")
            self.step += 1
            self.tokens += sum(len(example.tokens) for example in group)
        elapsed = time.perf_counter() - started
        self.seconds += elapsed
        self.curve.append({"chunk": self.chunk, "step": self.step, "tokens": self.tokens,
                           "loss": sum(losses) / len(losses),
                           "tokens_per_second": (self.tokens - before) / elapsed})
        self.chunk += 1

    def save(self, path: Path) -> None:
        partial = path.with_suffix(".partial")
        torch.save({"settings": asdict(self.settings),
                    "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "step": self.step, "tokens": self.tokens, "chunk": self.chunk,
                    "seconds": self.seconds, "waited": self.waited, "curve": self.curve,
                    "validations": self.validations, "searches": self.searches}, partial)
        partial.replace(path)

    def load(self, path: Path) -> None:
        saved = torch.load(path, map_location=self.device, weights_only=True)
        if saved["settings"] != asdict(self.settings):
            raise ValueError(f"{path} belongs to a run with other settings; use another folder")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.step, self.tokens, self.chunk = saved["step"], saved["tokens"], saved["chunk"]
        self.seconds, self.waited, self.curve = saved["seconds"], saved["waited"], saved["curve"]
        self.validations, self.searches = saved["validations"], saved["searches"]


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
                     "gated": gated(item), "solved": attempt.solved,
                     "checks": attempt.checks, "samples": attempt.samples,
                     "sampled_tokens": attempt.tokens, "codes": dict(attempt.codes)})
    return rows


def size(knobs: dict) -> str:
    return ", ".join(f"{name} {knobs[name]}" for name in ("vars", "height") if name in knobs)


def summary(rows: list[dict], budget: int) -> dict:
    codes: Counter[str] = Counter()
    for row in rows:
        codes.update(row["codes"])
    return {"rates": rates(rows, budget), "codes": dict(sorted(codes.items())),
            "checks": sum(row["checks"] for row in rows),
            "samples": sum(row["samples"] for row in rows),
            "sampled_tokens": sum(row["sampled_tokens"] for row in rows)}


def run(settings: Settings, out: Path, device: str) -> dict:
    """Train round 0 under `out`, resuming from its checkpoint if there is one, and return the
    record: the loss curve, the validations along the way, the final solve rates, and under
    "searches" every search behind them. `out/progress.jsonl` is a log to watch a run by: a
    resumed run repeats the entries since its checkpoint there."""
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.pt"
    trainer = Trainer(settings, device)
    if checkpoint.exists():
        trainer.load(checkpoint)
    evaluation = evaluation_keys()
    validation = validation_items(settings, evaluation)
    exclude = evaluation | {data.problem_key(item.problem)
                            for items in validation.values() for item in items}
    during = [item for item in validation["A.affine"] if gated(item)][:settings.gate_items_during]

    def fetch(index: int):
        return data.chunk(settings.seed, index, settings.chunk_items, exclude)

    def report(entry: dict) -> None:
        with (out / "progress.jsonl").open("a") as progress:
            progress.write(json.dumps(entry) + "\n")

    def validate(items: list[sos.Item], seed: int, final: bool) -> list[dict]:
        rows = search(trainer.model, items, settings, seed)
        trainer.searches.extend({"trained_tokens": trainer.tokens, "final": final, **row}
                                for row in rows)
        return rows

    with ThreadPoolExecutor(max_workers=1) as stream:
        ahead = stream.submit(fetch, trainer.chunk)
        while not trainer.done:
            waiting = time.perf_counter()
            examples = ahead.result()
            trainer.waited += time.perf_counter() - waiting
            ahead = stream.submit(fetch, trainer.chunk + 1)
            before = trainer.tokens
            trainer.train(examples)
            report(trainer.curve[-1])
            if before // settings.validate_every != trainer.tokens // settings.validate_every:
                rows = validate(during, seed=trainer.tokens, final=False)
                trainer.validations.append({"tokens": trainer.tokens,
                                            "gate": rates(rows, settings.budget)})
                report(trainer.validations[-1])
            if before // settings.checkpoint_every != trainer.tokens // settings.checkpoint_every:
                trainer.save(checkpoint)
        ahead.cancel()
    trainer.save(checkpoint)

    scored = validation["A.affine"] + [item for family, items in validation.items()
                                       if family != "A.affine"
                                       for item in items[:settings.other_items_at_end]]
    rows = validate(scored, seed=settings.seed, final=True)
    final = {}
    for family in data.FAMILIES:
        mine = [row for row in rows if row["family"] == family]
        groups: dict[str, list[dict]] = {}
        for row in mine:
            groups.setdefault(size(row["knobs"]), []).append(row)
        final[family] = {**summary(mine, settings.budget),
                         "by_size": {name: rates(group, settings.budget)
                                     for name, group in sorted(groups.items())}}
    gate = rates([row for row in rows if row["gated"]], settings.budget)[str(settings.budget)]
    return {
        "settings": asdict(settings),
        "parameters": sum(p.numel() for p in trainer.model.parameters()),
        "device": device, "torch": torch.__version__, "machine": platform.platform(),
        "steps": trainer.step, "tokens": trainer.tokens, "chunks": trainer.chunk,
        "train_seconds": trainer.seconds, "data_wait_seconds": trainer.waited,
        "tokens_per_second": trainer.tokens / trainer.seconds,
        "curve": trainer.curve, "validations": trainer.validations, "final": final,
        "searches": trainer.searches,
        "stop_rule": {"items": "A.affine, height 2", "budget": settings.budget,
                      "threshold": THRESHOLD, **gate, "passes": gate["rate"] > THRESHOLD},
    }
