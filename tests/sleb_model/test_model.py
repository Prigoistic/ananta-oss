"""The SLEB model: a causal backbone with a cache, its heads, the loss on action tokens, and
the sampler that proposes actions."""

import math
import random
import unittest
from dataclasses import dataclass, replace
from functools import partial
from itertools import combinations, pairwise
from types import SimpleNamespace

import torch
from torch import nn

from ananta.domains import sos
from ananta.rls.statement import statement
from ananta.sleb import data
from ananta.sleb.actions import Action
from ananta.sleb.imitation import path
from ananta.sleb.library import standard
from ananta.sleb.model import Config, Model, collate, policy_loss, proposer
from ananta.sleb.tokens import (
    ACTION_ROOM,
    CONTEXT,
    DIAGNOSTICS,
    INDEX,
    VOCAB,
    channel,
    decode_action,
    decode_step,
    encode_action,
    encode_state,
)

TINY = Config(width=64, layers=2, heads=2)
LIBRARY = standard()
ENCODER_NAMES = {"layers.": "blocks.", "self_attn.in_proj_weight": "qkv.weight",
                 "self_attn.in_proj_bias": "qkv.bias", "self_attn.out_proj.": "out.",
                 "linear1.": "mlp.0.", "linear2.": "mlp.2."}
assert_close = partial(torch.testing.assert_close, rtol=0, atol=1e-5)


@dataclass(frozen=True)
class Example:
    """A stand-in for a training example: a state, then its action through [END]."""

    tokens: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]
    action: Action
    arity: int

    @property
    def state(self) -> list[str]:
        ((start, _),) = self.spans
        return list(self.tokens[:start])

    @property
    def spelling(self) -> list[str]:
        ((start, end),) = self.spans
        return list(self.tokens[start:end])


def first_step(item) -> Example:
    claim = statement(item.problem)
    arity = len(claim.variables)
    action = path(item.evidence["tree"], arity, LIBRARY)[0]
    state, spelling = encode_state(LIBRARY, claim.target, arity), encode_action(action, arity)
    return Example((*state, *spelling), ((len(state), len(state) + len(spelling)),), action, arity)


def shortest(family) -> Example:
    items = sos.generate(seed=0, per_family=8, families=[family])
    return min(map(first_step, items), key=lambda example: len(example.tokens))


EXAMPLES = [shortest(family) for family in ("A.proj", "A.affine", "B.product", "B.substitution")]
SHORTEST = min(len(example.tokens) for example in EXAMPLES)


def inputs(*rows):
    """Rows of equal length as the model reads them: token ids [B, T] and lanes [B, T, 3]."""
    return (torch.tensor([[INDEX[token] for token in row] for row in rows]),
            torch.tensor([channel(row) for row in rows]))


def pytorch_encoder(model, config) -> nn.TransformerEncoder:
    """PyTorch's own pre-norm encoder with a GELU feed-forward four times as wide and a final
    norm, holding the model's weights."""
    layer = nn.TransformerEncoderLayer(config.width, config.heads, 4 * config.width, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
    encoder = nn.TransformerEncoder(layer, config.layers, norm=nn.LayerNorm(config.width),
                                    enable_nested_tensor=False)
    weights = model.state_dict()
    renamed = {}
    for name in encoder.state_dict():
        ours = name
        for theirs, mine in ENCODER_NAMES.items():
            ours = ours.replace(theirs, mine)
        renamed[name] = weights[ours]
    encoder.load_state_dict(renamed)
    return encoder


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


def chances(model, state, sample):
    """The log-probability of each vocabulary token at every position of `sample`, from one
    forward over the state and the sample together: [len(sample), len(VOCAB)]."""
    hidden, _ = model(*inputs([*state, *sample]))
    return model.policy(hidden)[0, len(state) - 1:-1].log_softmax(dim=-1)


def places(example) -> list[int]:
    """The index of every action token of `example`, whichever of its actions it is in."""
    return [at for start, end in example.spans for at in range(start, end)]


def token_losses(model, example) -> list:
    """The loss of each action token of `example`, from a forward over that example alone."""
    hidden, _ = model(*inputs(example.tokens))
    logs = model.policy(hidden)[0].log_softmax(dim=-1)
    return [-logs[at - 1, INDEX[example.tokens[at]]] for at in places(example)]


def random_example(rng, length):
    """Vocabulary tokens in any order, with one to four actions anywhere after the first token."""
    cuts = sorted(rng.sample(range(1, length + 1), 2 * rng.randint(1, min(4, length // 2))))
    return SimpleNamespace(tokens=tuple(rng.choices(VOCAB, k=length)),
                           spans=tuple(zip(cuts[::2], cuts[1::2], strict=True)))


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

    def test_the_backbone_is_pytorch_s_pre_norm_gelu_encoder_on_the_same_weights(self):
        config = replace(TINY, heads=4)
        model = Model(config)
        tokens, lanes = inputs(*(example.tokens[:48] for example in EXAMPLES[:2]))
        tables = model.state_dict()
        embedded = (tables["token.weight"][tokens] + tables["kind.weight"][lanes[..., 0]]
                    + tables["term.weight"][lanes[..., 1]] + tables["place.weight"][lanes[..., 2]]
                    + tables["position.weight"][:48])
        causal = nn.Transformer.generate_square_subsequent_mask(48)
        expected = pytorch_encoder(model, config)(embedded, mask=causal)
        assert_close(model(tokens, lanes)[0], expected)

    def test_a_token_its_lanes_and_its_position_weigh_about_the_same_before_training(self):
        tokens, lanes = inputs(["[PAD]"] * 8)
        hidden, _ = self.model(tokens, lanes)

        def moved(tokens, lanes):
            return (self.model(tokens, lanes)[0][0, 5] - hidden[0, 5]).norm().item()

        another = tokens.clone()
        another[0, 5] += 1
        by_token = moved(another, lanes)
        weights = {"position": (hidden[0, 5] - hidden[0, 4]).norm().item() / by_token}
        for lane, name in enumerate(("kind", "term", "place")):
            changed = lanes.clone()
            changed[0, 5, lane] += 1
            weights[name] = moved(tokens, changed) / by_token
        for name, weight in weights.items():
            with self.subTest(table=name):
                self.assertTrue(1 / 3 < weight < 3, weight)

    def test_the_config_sets_the_context_and_the_budget_buckets(self):
        tokens, lanes = inputs(EXAMPLES[0].tokens[:16])
        small = Model(replace(TINY, context=16, budgets=3))
        hidden, _ = small(tokens, lanes)
        small.value(hidden, torch.tensor([2]))
        with self.assertRaises(IndexError):
            small(*inputs(EXAMPLES[0].tokens[:17]))
        with self.assertRaises(IndexError):
            small.value(hidden, torch.tensor([3]))

    def test_the_default_config_is_the_registered_model_s(self):
        self.assertEqual(Config(),
                         Config(width=384, layers=8, heads=6, context=CONTEXT, budgets=6))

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
        for rows, length in ((3, 7), (1, 1)):
            with self.subTest(rows=rows, length=length):
                hidden = torch.randn(rows, length, TINY.width)
                budget = torch.tensor([5, 0, 2][:rows])
                self.assertEqual(self.model.policy(hidden).shape, (rows, length, len(VOCAB)))
                self.assertEqual(self.model.energy(hidden).shape, (rows, length))
                self.assertEqual(self.model.value(hidden, budget).shape, (rows, length))
                auxiliary = self.model.auxiliary(hidden)
                self.assertEqual(auxiliary.code.shape, (rows, length, len(DIAGNOSTICS)))
                self.assertEqual(auxiliary.size.shape, (rows, length, 8))
                self.assertEqual(auxiliary.sign.shape, (rows, length))

    def test_each_head_reads_its_own_position_with_weights_of_its_own(self):
        budget = torch.tensor([5, 0, 2])

        def heads(hidden):
            auxiliary = self.model.auxiliary(hidden)
            return {"policy": self.model.policy(hidden), "energy": self.model.energy(hidden),
                    "value": self.model.value(hidden, budget), "code": auxiliary.code,
                    "size": auxiliary.size, "sign": auxiliary.sign}

        changed = self.hidden.clone()
        changed[1, 4] += 1
        before, after = heads(self.hidden), heads(changed)
        for name in before:
            with self.subTest(head=name):
                moved = (after[name] - before[name]).abs().reshape(3, 7, -1).amax(dim=-1) > 1e-4
                self.assertEqual(moved.nonzero().tolist(), [[1, 4]])
        for one, other in combinations(("energy", "value", "sign"), 2):
            with self.subTest(heads=(one, other)):
                self.assertGreater((before[one] - before[other]).abs().max().item(), 1e-3)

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
        terms = [term for example in EXAMPLES[:3] for term in token_losses(self.model, example)]
        assert_close(policy_loss(self.model, collate(EXAMPLES[:3])), torch.stack(terms).mean())

    def test_examples_of_any_length_keep_their_own_loss_in_one_batch(self):
        rng = random.Random(0)
        for _ in range(6):
            examples = [random_example(rng, rng.choice((rng.randint(2, 9), rng.randint(10, 300))))
                        for _ in range(rng.randint(1, 6))]
            terms = [term for example in examples for term in token_losses(self.model, example)]
            assert_close(policy_loss(self.model, collate(examples)), torch.stack(terms).mean())

    def test_a_batch_holds_each_action_token_as_the_target_one_position_earlier(self):
        rng = random.Random(0)
        end_alone = SimpleNamespace(tokens=("[ACT]", "[END]"), spans=((1, 2),))
        examples = [EXAMPLES[2], end_alone,
                    *(random_example(rng, length) for length in (3, *[70] * 20))]
        batch = collate(examples)
        self.assertEqual({len(example.spans) for example in examples}, {1, 2, 3, 4})
        for row, example in enumerate(examples):
            carried = (batch.targets[row] >= 0).nonzero()[:, 0].tolist()
            self.assertEqual(carried, [at - 1 for at in places(example)])
            self.assertEqual([VOCAB[index] for index in batch.targets[row, carried]],
                             [example.tokens[at] for at in places(example)])

    def test_a_batch_of_any_arm_asks_for_each_action_of_its_items_and_for_nothing_else(self):
        """The targets alone, cut after each [END], read as an item's steps or whole action."""
        for arm, decode in (("T", decode_step), ("H", decode_step), ("F", decode_action)):
            examples = data.arm_chunk(arm, 0, 0, 8, frozenset(), frozenset())
            batch = collate(examples)
            for row, example in enumerate(examples):
                asked = " ".join(VOCAB[index] for index in batch.targets[row] if index >= 0)
                actions = [f"{action} [END]".split() for action in asked.split(" [END]")[:-1]]
                goal = example.tokens.index("[GOAL]")
                arity = example.tokens.index(":", goal) - goal - 1
                with self.subTest(arm=arm, row=row):
                    self.assertEqual(len(actions), 1 if arm == "F" else arity)
                    for action in actions:
                        self.assertEqual(encode_action(decode(action, arity), arity), action)

    def test_a_state_token_reaches_the_loss_only_as_context(self):
        """Without blocks a position reads its own token alone, so a changed state digit could
        move the loss only by being a target."""
        model = Model(replace(TINY, layers=0))
        example = EXAMPLES[0]
        loss = policy_loss(model, collate([example])).item()
        digits = [at for at, token in enumerate(example.tokens) if token.isdigit()]
        in_state, in_action = digits[0], digits[-1]
        self.assertLess(in_state, places(example)[0] - 1)
        self.assertIn(in_action, places(example))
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
        sizes = [len(places(example)) for example in (short, long)]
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
        self.assertAlmostEqual(loss, math.log(len(VOCAB)), delta=0.25)


class Sampling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def assert_a_search_can_read(self, samples, count):
        """What the policy-only search requires of a proposer: `count` samples, each a run of
        vocabulary tokens that ends at its only [END] or numbers ACTION_ROOM without one."""
        self.assertEqual(len(samples), count)
        for sample in samples:
            self.assertLessEqual(set(sample), set(VOCAB))
            if "[END]" in sample:
                self.assertEqual(sample.index("[END]"), len(sample) - 1)
                self.assertLessEqual(len(sample), ACTION_ROOM)
            else:
                self.assertEqual(len(sample), ACTION_ROOM)

    def assert_drawn_as_a_full_forward_says(self, model, state, samples, rows):
        """At every step, each of `rows` was drawn from the distribution that one forward over
        the state and that row's own sample gives."""
        used = [logits.reshape(-1, len(VOCAB)).expand(len(samples), -1).log_softmax(dim=-1)
                for logits, _ in model.calls]
        with torch.no_grad():
            for row in rows:
                mine = torch.stack([used[step][row] for step in range(len(samples[row]))])
                assert_close(mine, chances(model, state, samples[row]))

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
        samples = proposer(model, generator=seeded(0))(state, 64)
        self.assertGreater(max(map(len, samples)), 8)
        self.assert_drawn_as_a_full_forward_says(model, state, samples, range(64))

    def test_a_state_that_leaves_only_the_action_room_is_sampled_to_the_last_position(self):
        model = Recorded(TINY)
        state = [*(EXAMPLES[2].state * 4)[:CONTEXT - ACTION_ROOM - 1], "[ACT]"]
        samples = proposer(model, generator=seeded(0))(state, 32)
        self.assert_a_search_can_read(samples, 32)
        full = [row for row, sample in enumerate(samples) if len(sample) == ACTION_ROOM]
        self.assertTrue(full)
        self.assert_drawn_as_a_full_forward_says(model, state, samples, full[:2])

    def test_every_sample_draws_each_token_from_its_own_next_token_distribution(self):
        """A drawn token is, on average, as surprising as the entropy of the distribution that
        one forward over the state and its own sample gives it. Over independent draws the
        excess, summed and divided by its standard deviation, is close to a standard normal: for
        a call's tokens together and for each sample of 16 tokens or more.

        The token table is scaled up so that the distribution is sharp and follows the sample's
        own tokens: another sample's distribution then fits a sample's tokens badly."""
        model, state = Model(TINY), EXAMPLES[1].state
        model.state_dict()["token.weight"] *= 7
        samples = proposer(model, generator=seeded(0))(state, 64)
        excess, spread = torch.zeros(64), torch.zeros(64)
        with torch.no_grad():
            for row, sample in enumerate(samples):
                logs = chances(model, state, sample)
                entropy = -(logs.exp() * logs).sum(dim=-1)
                drawn = logs[range(len(sample)), [INDEX[token] for token in sample]]
                excess[row] = (-drawn - entropy).sum()
                spread[row] = ((logs.exp() * logs ** 2).sum(dim=-1) - entropy ** 2).sum()
        long = torch.tensor([len(sample) >= 16 for sample in samples])
        self.assertGreater(long.sum().item(), 32)
        self.assertLess(abs(excess.sum() / spread.sum().sqrt()).item(), 5)
        self.assertLess((excess / spread.sqrt())[long].abs().max().item(), 6)

    def test_the_first_tokens_of_many_samples_occur_as_often_as_a_full_forward_says(self):
        """Pearson's chi-square of 1,024 first tokens against the state's next-token
        distribution has 62 degrees of freedom: it is about 62, give or take 11, when every
        sample of every call is an independent draw from that distribution."""
        model, state = Model(replace(TINY, layers=0)), EXAMPLES[0].state
        propose = proposer(model, generator=seeded(0))
        firsts = [INDEX[sample[0]] for _ in range(16) for sample in propose(state, 64)]
        with torch.no_grad():
            hidden, _ = model(*inputs(state))
            expected = model.policy(hidden)[0, -1].softmax(dim=-1) * len(firsts)
        self.assertGreater(expected.min().item(), 5)
        counts = torch.bincount(torch.tensor(firsts), minlength=len(VOCAB))
        chi_square = ((counts - expected) ** 2 / expected).sum().item()
        self.assertTrue(25 < chi_square < 130, chi_square)

    def test_the_default_temperature_is_one(self):
        model, state = Model(replace(TINY, layers=0)), EXAMPLES[0].state

        def draw(**temperature):
            return proposer(model, generator=seeded(0), **temperature)(state, 64)

        self.assertEqual(draw(), draw(temperature=1.0))
        self.assertNotEqual(draw(), draw(temperature=0.5))

    def test_a_temperature_that_is_not_above_zero_is_refused(self):
        for temperature in (0, -1.0, float("nan")):
            with self.subTest(temperature), self.assertRaises(ValueError):
                proposer(Model(TINY), temperature=temperature)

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
        samples = proposer(Model(TINY), generator=seeded(0))(EXAMPLES[0].state, 64)
        self.assert_a_search_can_read(samples, 64)
        self.assertTrue(any("[END]" not in sample for sample in samples))
        self.assertTrue(any(len(sample) < ACTION_ROOM for sample in samples))
        self.assertEqual({token for sample in samples for token in sample}, set(VOCAB))

    def test_one_sample_can_be_drawn_alone_and_from_a_state_of_one_token(self):
        propose = proposer(Model(TINY), generator=seeded(0))
        for state, count in ((EXAMPLES[0].state, 1), (["[ACT]"], 1), (["[ACT]"], 3)):
            with self.subTest(state=len(state), count=count):
                self.assert_a_search_can_read(propose(state, count), count)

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
