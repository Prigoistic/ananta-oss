"""The SLEB model: a causal backbone with a cache, its heads, and the loss on action tokens."""

import math
import unittest
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise

import torch

from ananta.domains import sos
from ananta.rls.statement import statement
from ananta.sleb.actions import Action
from ananta.sleb.imitation import path
from ananta.sleb.library import standard
from ananta.sleb.model import Config, Model, collate, policy_loss
from ananta.sleb.tokens import (
    DIAGNOSTICS,
    INDEX,
    VOCAB,
    channel,
    encode_action,
    encode_state,
)

TINY = Config(width=64, layers=2, heads=2)
LIBRARY = standard()
assert_close = partial(torch.testing.assert_close, rtol=0, atol=1e-5)


@dataclass(frozen=True)
class Example:
    """A stand-in for a training example: a state, then its action through [END]."""

    tokens: tuple[str, ...]
    start: int
    action: Action
    arity: int

    @property
    def state(self) -> list[str]:
        return list(self.tokens[:self.start])

    @property
    def spelling(self) -> list[str]:
        return list(self.tokens[self.start:])


def first_step(item) -> Example:
    claim = statement(item.problem)
    arity = len(claim.variables)
    action = path(item.evidence["tree"], arity, LIBRARY)[0]
    state = encode_state(LIBRARY, claim.target, arity)
    return Example((*state, *encode_action(action, arity)), len(state), action, arity)


def shortest(family) -> Example:
    items = sos.generate(seed=0, per_family=8, families=[family])
    return min(map(first_step, items), key=lambda example: len(example.tokens))


EXAMPLES = [shortest(family) for family in ("A.proj", "A.affine", "B.product", "B.substitution")]
SHORTEST = min(len(example.tokens) for example in EXAMPLES)


def inputs(*rows):
    """Rows of equal length as the model reads them: token ids [B, T] and lanes [B, T, 3]."""
    return (torch.tensor([[INDEX[token] for token in row] for row in rows]),
            torch.tensor([channel(row) for row in rows]))


def with_another_digit(example, at) -> Example:
    """`example` with the digit at `at` replaced by a different digit, which keeps every lane."""
    tokens = list(example.tokens)
    tokens[at] = "8" if tokens[at] == "7" else "7"
    return replace(example, tokens=tuple(tokens))


class Backbone(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Model(TINY)

    def in_pieces(self, tokens, lanes, cuts):
        past, pieces = None, []
        for begin, end in pairwise((0, *cuts, tokens.shape[1])):
            hidden, past = self.model(tokens[:, begin:end], lanes[:, begin:end], past)
            pieces.append(hidden)
        return torch.cat(pieces, dim=1)

    def test_a_later_token_never_changes_an_earlier_hidden_state(self):
        tokens, lanes = inputs(EXAMPLES[0].tokens)
        hidden, _ = self.model(tokens, lanes)
        for at in (1, SHORTEST // 2, SHORTEST - 1):
            with self.subTest(at=at):
                changed = tokens.clone()
                changed[0, at] = (changed[0, at] + 1) % len(VOCAB)
                other, _ = self.model(changed, lanes)
                assert_close(other[:, :at], hidden[:, :at])
                self.assertGreater((other[:, at] - hidden[:, at]).abs().max().item(), 1e-3)

    def test_a_forward_in_pieces_through_the_cache_equals_one_forward(self):
        token_by_token = tuple(range(1, SHORTEST))
        for rows in (1, 3):
            tokens, lanes = inputs(*(example.tokens[:SHORTEST] for example in EXAMPLES[:rows]))
            whole, _ = self.model(tokens, lanes)
            for cuts in ((1,), (SHORTEST // 2,), (SHORTEST - 1,), (7, 8, SHORTEST // 3),
                         token_by_token):
                with self.subTest(rows=rows, pieces=len(cuts) + 1):
                    assert_close(self.in_pieces(tokens, lanes, cuts), whole)

    def test_a_repeated_token_is_told_apart_by_its_position(self):
        hidden, _ = self.model(*inputs(["[PAD]"] * 8))
        steps = (hidden[0, 1:] - hidden[0, :-1]).abs().max(dim=-1).values
        self.assertGreater(steps.min().item(), 1e-3)

    def test_each_lane_of_the_channel_reaches_the_hidden_state(self):
        tokens, lanes = inputs(EXAMPLES[0].tokens[:16])
        hidden, _ = self.model(tokens, lanes)
        for lane in range(3):
            with self.subTest(lane=lane):
                changed = lanes.clone()
                changed[0, 5, lane] += 1
                other, _ = self.model(tokens, changed)
                self.assertGreater((other[0, 5] - hidden[0, 5]).abs().max().item(), 1e-3)

    def test_the_default_model_has_about_fifteen_million_parameters(self):
        count = sum(parameter.numel() for parameter in Model(Config()).parameters())
        self.assertTrue(14_000_000 <= count <= 16_500_000, count)


class Heads(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Model(TINY)
        self.hidden = torch.randn(3, 7, TINY.width)

    def test_the_policy_scores_tokens_against_the_token_embedding_itself(self):
        tables = [parameter for parameter in self.model.parameters()
                  if parameter.shape == (len(VOCAB), TINY.width)]
        self.assertEqual(len(tables), 1)
        with torch.no_grad():
            tables[0][INDEX["use"]] += 1
        assert_close(self.model.policy(self.hidden), self.hidden @ tables[0].T)
        hidden, _ = self.model(*inputs(["use", "L1"]))
        hidden[..., 0].sum().backward()
        read = tables[0].grad.abs().sum(dim=-1) > 0
        self.assertEqual({VOCAB[index] for index in read.nonzero()[:, 0].tolist()}, {"use", "L1"})

    def test_each_head_gives_its_logits_per_position(self):
        self.assertEqual(self.model.policy(self.hidden).shape, (3, 7, len(VOCAB)))
        self.assertEqual(self.model.energy(self.hidden).shape, (3, 7))
        self.assertEqual(self.model.value(self.hidden, torch.tensor([0, 5, 2])).shape, (3, 7))
        auxiliary = self.model.auxiliary(self.hidden)
        self.assertEqual(auxiliary.code.shape, (3, 7, len(DIAGNOSTICS)))
        self.assertEqual(auxiliary.size.shape, (3, 7, 8))
        self.assertEqual(auxiliary.sign.shape, (3, 7))

    def test_the_value_reads_each_row_s_own_budget_bucket(self):
        twins = self.hidden[:1].expand(2, -1, -1)
        low, high = self.model.value(twins, torch.tensor([0, TINY.budgets - 1]))
        self.assertGreater((low - high).abs().max().item(), 1e-3)
        assert_close(self.model.value(self.hidden[:1], torch.tensor([TINY.budgets - 1]))[0], high)


class Loss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Model(TINY)

    def test_the_loss_is_the_mean_cross_entropy_of_the_action_tokens(self):
        terms = []
        for example in EXAMPLES[:3]:
            hidden, _ = self.model(*inputs(example.tokens))
            chances = self.model.policy(hidden)[0].log_softmax(dim=-1)
            terms += [-chances[at - 1, INDEX[example.tokens[at]]]
                      for at in range(example.start, len(example.tokens))]
        assert_close(policy_loss(self.model, collate(EXAMPLES[:3])), torch.stack(terms).mean())

    def test_a_state_token_reaches_the_loss_only_as_context(self):
        """Without blocks a position reads its own token alone, so a changed state digit could
        move the loss only by being a target."""
        model = Model(replace(TINY, layers=0))
        example = EXAMPLES[0]
        loss = policy_loss(model, collate([example])).item()
        digits = [at for at, token in enumerate(example.tokens) if token.isdigit()]
        in_state, in_action = digits[0], digits[-1]
        self.assertLess(in_state, example.start - 1)
        self.assertGreaterEqual(in_action, example.start)
        changed = policy_loss(model, collate([with_another_digit(example, in_state)])).item()
        self.assertAlmostEqual(changed, loss, delta=2e-6)
        changed = policy_loss(model, collate([with_another_digit(example, in_action)])).item()
        self.assertGreater(abs(changed - loss), 1e-3)

    def test_padding_never_changes_an_example_s_loss(self):
        short, long = EXAMPLES[0], EXAMPLES[2]
        batch = collate([short, long])
        padding = batch.tokens[0, len(short.tokens):].tolist()
        self.assertEqual(padding, [INDEX["[PAD]"]] * (len(long.tokens) - len(short.tokens)))
        alone = [policy_loss(self.model, collate([example])) for example in (short, long)]
        sizes = [len(example.tokens) - example.start for example in (short, long)]
        expected = (sizes[0] * alone[0] + sizes[1] * alone[1]) / sum(sizes)
        assert_close(policy_loss(self.model, batch), expected)

    def test_an_untrained_policy_starts_near_the_uniform_loss(self):
        loss = policy_loss(self.model, collate(EXAMPLES)).item()
        self.assertAlmostEqual(loss, math.log(len(VOCAB)), delta=0.1)
