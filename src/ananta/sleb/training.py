"""The training loop that every SLEB run shares: batches, the learning rate, the trainer with its
checkpoint, and `fit`, which spends a token budget and stops to validate on the way. A run resumed
from its checkpoint sees the same chunks, batches and learning rates as an uninterrupted one.
"""

import json
import math
import platform
import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .data import Example
from .model import Config, Model, collate, policy_loss


@dataclass(frozen=True)
class Training:
    """What fixes a run's training. The defaults are S1's registered ones."""

    config: Config = field(default_factory=Config)
    seed: int = 0
    tokens: int = 75_000_000
    batch_tokens: int = 6_144
    pad_multiple: int = 64
    chunk_items: int = 256
    learning_rate: float = 3e-4
    final_rate: float = 3e-5
    warmup_steps: int = 1_000
    weight_decay: float = 0.1
    clip: float = 1.0
    validate_every: int = 7_500_000
    checkpoint_every: int = 2_500_000

    def __post_init__(self):
        if self.config.context % self.pad_multiple:
            raise ValueError(f"batches are padded to a multiple of {self.pad_multiple} tokens, "
                             f"which must divide the context of {self.config.context}")


def padded(length: int, multiple: int) -> int:
    """`length` rounded up to a multiple of `multiple`."""
    return -(-length // multiple) * multiple


def batches(examples, limit: int, multiple: int, rng: random.Random) -> list[list]:
    """Examples grouped by length so that a batch, with its rows padded to a multiple of
    `multiple` tokens, holds at most `limit` tokens, in random batch order. An example longer
    than `limit` is a batch of its own.

    The multiple keeps the batch shapes few: PyTorch's MPS backend holds on to several megabytes
    for every batch shape it has trained on."""
    groups: list[list] = []
    group: list = []
    for example in sorted(examples, key=lambda example: len(example.tokens)):
        if group and (len(group) + 1) * padded(len(example.tokens), multiple) > limit:
            groups.append(group)
            group = []
        group.append(example)
    if group:
        groups.append(group)
    rng.shuffle(groups)
    return groups


def rate(settings: Training, step: int, tokens: int) -> float:
    """Linear warm-up over steps, then cosine decay over the token budget."""
    warm = min(1.0, (step + 1) / settings.warmup_steps)
    progress = min(1.0, tokens / settings.tokens)
    span = settings.learning_rate - settings.final_rate
    return warm * (settings.final_rate + span * 0.5 * (1 + math.cos(math.pi * progress)))


class Trainer:
    """A model, its optimizer and how far the run has come. It owns all training state."""

    def __init__(self, settings: Training, device: str):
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
        for group in batches(examples, settings.batch_tokens, settings.pad_multiple, order):
            if self.done:
                break
            for parameters in self.optimizer.param_groups:
                parameters["lr"] = rate(settings, self.step, self.tokens)
            longest = max(len(example.tokens) for example in group)
            loss = policy_loss(self.model, collate(group, padded(longest, settings.pad_multiple)))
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


def fit(trainer: Trainer, fetch: Callable[[int], list[Example]], validate: Callable[[], dict],
        out: Path, milestones: frozenset[int] = frozenset()) -> None:
    """Train on the chunks that `fetch` gives by number until the token budget is spent, and save
    the checkpoint under `out`. Each time the run passes a multiple of `validate_every` tokens,
    or has trained on as many chunks as one of `milestones` says, `validate` gives an entry for
    `trainer.validations`. `out/progress.jsonl` is a log to watch a
    run by: a resumed run repeats the entries since its checkpoint there."""
    settings, checkpoint = trainer.settings, out / "checkpoint.pt"

    def report(entry: dict) -> None:
        with (out / "progress.jsonl").open("a") as progress:
            progress.write(json.dumps(entry) + "\n")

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
            if (before // settings.validate_every != trainer.tokens // settings.validate_every
                    or trainer.chunk in milestones):
                trainer.validations.append({"tokens": trainer.tokens, **validate()})
                report(trainer.validations[-1])
            if before // settings.checkpoint_every != trainer.tokens // settings.checkpoint_every:
                trainer.save(checkpoint)
        ahead.cancel()
    trainer.save(checkpoint)


def start(settings: Training, out: Path, device: str) -> Trainer:
    """A trainer for a run under `out`, where its checkpoint left off if there is one."""
    out.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(settings, device)
    if (out / "checkpoint.pt").exists():
        trainer.load(out / "checkpoint.pt")
    return trainer


def trained(trainer: Trainer) -> dict:
    """What a record says of the training itself."""
    return {
        "settings": asdict(trainer.settings),
        "parameters": sum(p.numel() for p in trainer.model.parameters()),
        "device": trainer.device, "torch": torch.__version__, "machine": platform.platform(),
        "steps": trainer.step, "tokens": trainer.tokens, "chunks": trainer.chunk,
        "train_seconds": trainer.seconds, "data_wait_seconds": trainer.waited,
        "tokens_per_second": trainer.tokens / trainer.seconds,
        "curve": trainer.curve, "validations": trainer.validations,
    }
