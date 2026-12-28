"""A small causal transformer that reads SLEB tokens with their channel and proposes actions.

The policy head is tied to the token embedding. The energy, value and auxiliary heads have
their final shapes and stay untrained until search uses them. This is the only SLEB module
that imports PyTorch.
"""

import itertools
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .rollout import Propose
from .tokens import (
    ACTION_ROOM,
    CONTEXT,
    DIAGNOSTICS,
    INDEX,
    KINDS,
    MAX_PLACE,
    MAX_TERM,
    VOCAB,
    Channel,
    channel,
)

SIZES = 8
IGNORE = -100


@dataclass(frozen=True)
class Config:
    width: int = 384
    layers: int = 8
    heads: int = 6
    context: int = CONTEXT
    budgets: int = 6


@dataclass(frozen=True)
class Auxiliary:
    """Logits about a checked action: its diagnostic code [B, T, len(DIAGNOSTICS)], the bucket
    of its residual's term count [B, T, SIZES], and its residual being negative at a probe
    [B, T]."""

    code: Tensor
    size: Tensor
    sign: Tensor


@dataclass(frozen=True)
class Batch:
    """Examples side by side on the CPU, right-padded with [PAD]: token ids [B, T], their
    channel `lanes` [B, T, 3], and `targets` [B, T], which hold the next token at every
    position that predicts an action token and IGNORE everywhere else."""

    tokens: Tensor
    lanes: Tensor
    targets: Tensor


class _Block(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.heads = config.heads
        self.norm1, self.norm2 = nn.LayerNorm(config.width), nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.out = nn.Linear(config.width, config.width)
        self.mlp = nn.Sequential(nn.Linear(config.width, 4 * config.width), nn.GELU(),
                                 nn.Linear(4 * config.width, config.width))

    def forward(self, x, visible, past):
        batch, length, width = x.shape
        q, k, v = (self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, -1)
                   .permute(2, 0, 3, 1, 4))
        if past is not None:
            k, v = torch.cat((past[0], k), dim=2), torch.cat((past[1], v), dim=2)
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x)), (k, v)


class Model(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        width = config.width
        self.token = nn.Embedding(len(VOCAB), width)
        self.kind = nn.Embedding(len(KINDS), width)
        self.term = nn.Embedding(MAX_TERM + 1, width)
        self.place = nn.Embedding(MAX_PLACE + 1, width)
        self.position = nn.Embedding(config.context, width)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(width)
        self.energy_head = nn.Linear(width, 1)
        self.budget = nn.Embedding(config.budgets, width)
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.code_head = nn.Linear(width, len(DIAGNOSTICS))
        self.size_head = nn.Linear(width, SIZES)
        self.sign_head = nn.Linear(width, 1)
        for table in (self.token, self.kind, self.term, self.place, self.position, self.budget):
            nn.init.normal_(table.weight, std=0.02)

    def forward(self, tokens, lanes, past=None):
        """Hidden states [B, T, width] for token ids [B, T] with their channel `lanes`
        [B, T, 3], and the cache to pass as `past` with the tokens that follow.

        A token attends to the cached tokens and to the given ones up to itself, and positions
        continue after the cache, so a forward in pieces equals one forward over the whole.
        """
        held = 0 if past is None else past[0][0].shape[2]
        positions = torch.arange(held, held + tokens.shape[1], device=tokens.device)
        visible = torch.arange(held + tokens.shape[1], device=tokens.device) <= positions[:, None]
        return self._run(tokens, lanes, positions, visible, past)

    def _run(self, tokens, lanes, positions, visible, past):
        """`forward` for tokens at any `positions`, where `visible[i, j]` lets token i attend
        to entry j of the cached tokens followed by the given ones."""
        x = (self.token(tokens) + self.kind(lanes[..., 0]) + self.term(lanes[..., 1])
             + self.place(lanes[..., 2]) + self.position(positions))
        present = []
        for index, block in enumerate(self.blocks):
            x, kept = block(x, visible, None if past is None else past[index])
            present.append(kept)
        return self.norm(x), present

    def policy(self, hidden):
        """Next-token logits over VOCAB, scored against the token embedding."""
        return F.linear(hidden, self.token.weight)

    def energy(self, hidden):
        """One energy per position, [B, T]: search reads it at an action's [END]."""
        return self.energy_head(hidden).squeeze(-1)

    def value(self, hidden, budget):
        """The logit [B, T] of solving within the remaining budget, given each row's budget
        bucket in `budget` [B]: search reads it at [ACT]."""
        return self.value_head(hidden + self.budget(budget)[:, None]).squeeze(-1)

    def auxiliary(self, hidden) -> Auxiliary:
        return Auxiliary(self.code_head(hidden), self.size_head(hidden),
                         self.sign_head(hidden).squeeze(-1))


def collate(examples, length: int | None = None) -> Batch:
    """A batch of examples, each with its `tokens` and `spans`, which give the index of every
    action's first token and the index after its [END]. Rows are padded to `length` tokens, or
    to the longest example when none is given."""
    if length is None:
        length = max(len(example.tokens) for example in examples)
    tokens = torch.full((len(examples), length), INDEX["[PAD]"])
    lanes = torch.zeros(len(examples), length, 3, dtype=torch.long)
    targets = torch.full((len(examples), length), IGNORE)
    for row, example in enumerate(examples):
        size = len(example.tokens)
        tokens[row, :size] = torch.tensor([INDEX[token] for token in example.tokens])
        lanes[row, :size] = torch.tensor(channel(example.tokens))
        for start, end in example.spans:
            targets[row, start - 1:end - 1] = tokens[row, start:end]
    return Batch(tokens, lanes, targets)


def policy_loss(model: Model, batch: Batch) -> Tensor:
    """The mean cross-entropy of the action tokens, on the model's device."""
    device = next(model.parameters()).device
    hidden, _ = model(batch.tokens.to(device), batch.lanes.to(device))
    return F.cross_entropy(model.policy(hidden).flatten(0, 1), batch.targets.to(device).flatten(),
                           ignore_index=IGNORE)


def proposer(model: Model, temperature: float = 1.0, generator: torch.Generator | None = None
             ) -> Propose:
    """A `propose(state, count)` that draws `count` actions for a state's tokens from the policy
    at `temperature`, over the whole vocabulary. An action ends at its [END], or after
    ACTION_ROOM tokens without one. A seeded `generator` fixes the draws.

    Sampling builds no gradients and leaves the model in the mode it found it in. Raises
    ValueError unless the temperature is above zero."""
    if not temperature > 0:
        raise ValueError(f"a temperature must be above zero, not {temperature}")

    def propose(state: list[str], count: int) -> list[list[str]]:
        training = model.training
        model.eval()
        try:
            with torch.no_grad():
                return _sample(model, state, count, temperature, generator)
        finally:
            model.train(training)

    return propose


def _sample(model, state, count, temperature, generator):
    """The state runs once as a single row, and the samples grow side by side in that row: each
    new token reads the state's cache and its own sample's earlier tokens, never another
    sample's, at the position it has in its own sample."""
    device = next(model.parameters()).device
    reader = Channel()
    lanes = torch.tensor([[reader.push(token) for token in state]], device=device)
    hidden, past = model(torch.tensor([[INDEX[token] for token in state]], device=device), lanes)
    hidden = hidden[:, -1:].expand(-1, count, -1)
    readers = [deepcopy(reader) for _ in range(count)]
    visible = torch.ones(count, len(state), dtype=torch.bool, device=device)
    own = torch.eye(count, dtype=torch.bool, device=device)
    samples: list[list[str]] = [[] for _ in range(count)]
    for position in itertools.count(len(state)):
        chances = torch.softmax(model.policy(hidden)[0] / temperature, dim=-1).cpu()
        drawn = torch.multinomial(chances, 1, generator=generator)
        words = [VOCAB[index] for index in drawn[:, 0].tolist()]
        for sample, word in zip(samples, words, strict=True):
            if sample[-1:] != ["[END]"]:
                sample.append(word)
        if all(sample[-1] == "[END]" or len(sample) == ACTION_ROOM for sample in samples):
            return samples
        lanes = torch.tensor([[reader.push(word) for reader, word in
                               zip(readers, words, strict=True)]], device=device)
        visible = torch.cat((visible, own), dim=1)
        hidden, past = model._run(drawn.T.to(device), lanes,
                                  torch.full((count,), position, device=device), visible, past)
