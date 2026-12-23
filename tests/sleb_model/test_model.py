"""The SLEB model: a causal backbone with a cache, its heads, the loss on action tokens, and
the sampler that proposes actions."""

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
from ananta.sleb.model import Config, Model, collate, policy_loss, proposer
from ananta.sleb.tokens import (
    ACTION_ROOM,
    DIAGNOSTICS,
    INDEX,
    VOCAB,
    channel,
    decode_action,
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


def seeded(seed) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class Recorded(Model):
    """A model that keeps what its policy head gave, call by call, and the mode it was in."""

    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def policy(self, hidden):
        logits = super().policy(hidden)
        self.calls.append((logits, self.training))
        return logits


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

    def test_hidden_states_leave_the_backbone_normalized(self):
        hidden, _ = self.model(*inputs(EXAMPLES[0].tokens))
        assert_close(hidden.mean(dim=-1), torch.zeros(hidden.shape[:2]))
        assert_close(hidden.var(dim=-1, unbiased=False), torch.ones(hidden.shape[:2]), atol=1e-2)

    def test_the_config_sets_the_heads_the_context_and_the_budget_buckets(self):
        tokens, lanes = inputs(EXAMPLES[0].tokens[:16])
        hidden = {}
        for heads in (2, 4):
            torch.manual_seed(0)
            hidden[heads], _ = Model(replace(TINY, heads=heads))(tokens, lanes)
        self.assertGreater((hidden[2] - hidden[4]).abs().max().item(), 1e-3)
        small = Model(replace(TINY, context=16, budgets=3))
        small.value(small(tokens, lanes)[0], torch.tensor([2]))
        with self.assertRaises(IndexError):
            small(*inputs(EXAMPLES[0].tokens[:17]))
        with self.assertRaises(IndexError):
            small.value(hidden[2], torch.tensor([3]))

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

    def test_a_batch_padded_to_a_given_length_keeps_its_loss(self):
        longest = max(len(example.tokens) for example in EXAMPLES[:3])
        batch = collate(EXAMPLES[:3], longest + 40)
        self.assertEqual(batch.tokens.shape, (3, longest + 40))
        self.assertEqual(batch.tokens[:, longest:].unique().tolist(), [INDEX["[PAD]"]])
        assert_close(policy_loss(self.model, batch), policy_loss(self.model, collate(EXAMPLES[:3])))

    def test_an_untrained_policy_starts_near_the_uniform_loss(self):
        loss = policy_loss(self.model, collate(EXAMPLES)).item()
        self.assertAlmostEqual(loss, math.log(len(VOCAB)), delta=0.1)


class Sampling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_a_tiny_model_overfits_four_examples_and_proposes_their_actions(self):
        model = Model(TINY)
        batch = collate(EXAMPLES)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(300):
            loss = policy_loss(model, batch)
            if loss.item() < 0.01:
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.01)
        propose = proposer(model, temperature=0.01, generator=seeded(0))
        for example in EXAMPLES:
            for sample in propose(example.state, 3):
                self.assertEqual(sample, example.spelling)
                self.assertEqual(decode_action(sample, example.arity), example.action)

    def test_a_seeded_generator_fixes_the_samples(self):
        model = Model(TINY)

        def draw(seed):
            return proposer(model, generator=seeded(seed))(EXAMPLES[0].state, 6)

        self.assertEqual(draw(0), draw(0))
        self.assertNotEqual(draw(0), draw(1))
        self.assertGreater(len(set(map(tuple, draw(0)))), 1)

    def test_each_sampled_token_had_the_probability_one_full_forward_gives_it(self):
        model = Recorded(TINY)
        state = EXAMPLES[1].state
        samples = proposer(model, generator=seeded(0))(state, 5)
        self.assertGreater(max(map(len, samples)), 8)
        used = [logits.reshape(-1, len(VOCAB)).expand(5, -1).log_softmax(dim=-1)
                for logits, _ in model.calls]
        for row, sample in enumerate(samples):
            picked = [INDEX[token] for token in sample]
            steps = range(len(sample))
            hidden, _ = model(*inputs([*state, *sample]))
            full = model.policy(hidden)[0, len(state) - 1:-1].log_softmax(dim=-1)
            assert_close(torch.stack([used[step][row, picked[step]] for step in steps]),
                         full[steps, picked])

    def test_a_low_temperature_follows_the_most_likely_token_of_a_full_forward(self):
        model = Model(TINY)
        state = EXAMPLES[1].state
        likeliest: list[str] = []
        while len(likeliest) < ACTION_ROOM and likeliest[-1:] != ["[END]"]:
            hidden, _ = model(*inputs([*state, *likeliest]))
            likeliest.append(VOCAB[model.policy(hidden)[0, -1].argmax().item()])
        samples = proposer(model, temperature=1e-6, generator=seeded(0))(state, 3)
        self.assertEqual(samples, [likeliest] * 3)

    def test_every_sample_ends_at_its_only_end_or_fills_the_action_room(self):
        samples = proposer(Model(TINY), generator=seeded(0))(EXAMPLES[0].state, 32)
        self.assertEqual(len(samples), 32)
        for sample in samples:
            self.assertLessEqual(set(sample), set(VOCAB))
            if "[END]" in sample:
                self.assertEqual(sample.index("[END]"), len(sample) - 1)
                self.assertLessEqual(len(sample), ACTION_ROOM)
            else:
                self.assertEqual(len(sample), ACTION_ROOM)
        self.assertTrue(any("[END]" not in sample for sample in samples))
        self.assertTrue(any(len(sample) < ACTION_ROOM for sample in samples))

    def test_sampling_keeps_no_gradients_and_leaves_the_model_s_mode_as_it_was(self):
        model = Recorded(TINY)
        propose = proposer(model)
        for training in (True, False):
            with self.subTest(training=training):
                model.train(training)
                model.calls.clear()
                propose(EXAMPLES[0].state, 2)
                self.assertIs(model.training, training)
                self.assertTrue(model.calls)
                self.assertFalse(any(was_training or logits.requires_grad
                                     for logits, was_training in model.calls))
        model.train()
        with self.assertRaises((KeyError, ValueError)):
            propose(["not a token"], 2)
        self.assertTrue(model.training)
