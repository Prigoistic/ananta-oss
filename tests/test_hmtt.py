import io
import json
import sys
import token
import tokenize
from itertools import pairwise
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tokenizers.pre_tokenizers import ByteLevel

sys.path.insert(0, str(Path(__file__).parent.parent))

from HMTT.evaluation.tfs_metric import TFSEvaluator, compute_tfs
from HMTT.inference.decoder import HMTTDecoder
from HMTT.inference.encoder import HMTTEncoder
from HMTT.preprocessing.code_tokenizer import CodeTokenizer
from HMTT.preprocessing.math_tokenizer import MathTokenizer
from HMTT.preprocessing.nl_tokenizer import NLTokenizer
from HMTT.preprocessing.partitioner import TextPartitioner
from HMTT.preprocessing.pipeline import pretokenize
from HMTT.training.corpus_builder import CorpusBuilder
from HMTT.training.vocab_trainer import VocabTrainer

COLLISION_PAIRS = [
    ("$x$ costs", "x costs"),
    ("$a$ $b$", "$a$$b$"),
    ("a\nb", "a b"),
    ("```python\nprint(1)\n```", "print(1)"),
    (
        "```python\nif a:\n    b = 1\nc = 2\n```",
        "```python\nif a:\n    b = 1\n    c = 2\n```",
    ),
    ("café", "caf"),
    ("is_prime", "is prime"),
    ("x = α", "x = "),
]

FRAGMENTS = [
    "$", "$$", "`", "```", "```python\n", "\n```", "\\[", "\\]",
    "\\begin{equation}", "\\end{equation}", "\\frac{a}{b}", "x_i^{(t)}", "\\$",
    "$5 and $10", "def f(x):\n    return x // 2  # floor\n", '"""doc"""', "'s",
    " ", "  ", "    ", "\n", "\t", "\r\n", "é", "😀", "∮", "123456789", "3.14",
    "<s>", "</s>", "<unk>", "⟨s⟩", '`"⟨s⟩"`', "\x00",
    "`$5`", "$x$", "$ ", " $", "\\\\", "``", "```c\n", "```Python x\n", "// c", "/* c */",
    "# c", "**", "->", ":=", "a[::2]", "x<-1",
]

mixed_text = st.lists(st.one_of(st.text(), st.sampled_from(FRAGMENTS)), max_size=12).map("".join)

TRAINING_DOCS = [
    "The equation $x^2 + y^2 = r^2$ describes a circle of radius r.",
    "Here is the code:\n```python\ndef square(x):\n    return x * x\n```\nIt returns the square.",
    "Consider $$\\int_0^1 x^2 dx = \\frac{1}{3}$$ and the sum $\\sum_{i=1}^n i$.",
    "It costs $5 and $10 today, so `total = a + b` is cheap.",
    "Unicode: café, naïve, α → β, ∀x ∈ ℝ.\n\tTabbed line.\n",
]


@pytest.fixture(scope="module")
def tokenizer_path(tmp_path_factory):
    corpus = [doc for i in range(20) for doc in TRAINING_DOCS] + [
        f"Example {i}: $x_{i} = {i * 37}$ and ```python\nprint({i})\n```" for i in range(60)
    ]
    assert len("".join(corpus).encode()) > 4096
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    trainer = VocabTrainer(vocab_size=400, min_frequency=2)
    trainer.train_from_iterator(CorpusBuilder().process_documents(corpus), str(path))
    return str(path)


@pytest.fixture(scope="module")
def encoder(tokenizer_path):
    return HMTTEncoder(tokenizer_path)


@pytest.fixture(scope="module")
def decoder(tokenizer_path):
    return HMTTDecoder(tokenizer_path)


class TestLosslessPretokenization:
    @pytest.mark.parametrize("a,b", COLLISION_PAIRS)
    def test_distinct_inputs_get_distinct_pretokens(self, a, b):
        builder = CorpusBuilder()
        assert builder.process_document(a) != builder.process_document(b)

    @given(mixed_text)
    @settings(max_examples=500, deadline=None)
    @example("")
    @example("It costs $5 and $10 today.")
    @example("Cost `$5` and $x$ here")
    def test_pretokens_concatenate_to_input(self, text):
        assert "".join(CorpusBuilder().process_document(text)) == text

    def test_pretokenization_is_stateless(self):
        code = CodeTokenizer()
        code.tokenize("total = count + value")
        assert code.is_identifier("total")


class TestTrainedTokenizer:
    @given(mixed_text)
    @settings(max_examples=300, deadline=None)
    @example("")
    @example("Unseen: ∮ and 😀.")
    @example("A rare number $987654321$ once.")
    def test_decode_inverts_encode(self, encoder, decoder, text):
        assert decoder.decode(encoder.encode(text)) == text

    @pytest.mark.parametrize("a,b", COLLISION_PAIRS)
    def test_distinct_inputs_get_distinct_ids(self, encoder, a, b):
        assert encoder.encode(a) != encoder.encode(b)

    def test_special_token_text_round_trips(self, encoder, decoder):
        for special in VocabTrainer.SPECIAL_TOKENS:
            text = f'`s = "{special}"`'
            assert decoder.decode(encoder.encode(text)) == text

    def test_special_tokens_are_unreachable_by_byte_level_merges(self):
        alphabet = set(ByteLevel.alphabet())
        assert all(set(token) - alphabet for token in VocabTrainer.SPECIAL_TOKENS)

    def test_offsets_index_the_input(self, encoder):
        text = "Calc $\\frac{a}{b}$:\n```python\n    x = 1\n```"
        ids, offsets = encoder.encode_with_offsets(text)
        assert len(ids) == len(offsets)
        assert "".join(text[s:e] for s, e in offsets) == text

    def test_tokenize_text_concatenates_to_input(self, encoder):
        text = "Unseen: ∮ and 😀 in $x^2$."
        assert "".join(encoder.tokenize_text(text)) == text

    def test_train_from_corpus_file(self, tmp_path, decoder):
        corpus_path = tmp_path / "corpus.jsonl"
        CorpusBuilder().build_corpus(TRAINING_DOCS * 10, str(corpus_path))
        first = json.loads(corpus_path.read_text(encoding="utf-8").splitlines()[0])
        assert "".join(first) == TRAINING_DOCS[0]
        out = tmp_path / "tok.json"
        VocabTrainer(vocab_size=300, min_frequency=2).train([str(corpus_path)], str(out))
        text = TRAINING_DOCS[1]
        assert HMTTDecoder(str(out)).decode(HMTTEncoder(str(out)).encode(text)) == text


class TestPartitioner:
    def test_partition_math_inline(self):
        regions = TextPartitioner().partition("The equation $x^2 + y^2 = r^2$ is a circle.")
        assert [r.type for r in regions] == ["nl", "delim", "math", "delim", "nl"]
        assert regions[2].text == "x^2 + y^2 = r^2"

    def test_partition_math_display(self):
        regions = TextPartitioner().partition(
            "Consider the equation: $$\\int_0^1 x^2 dx = \\frac{1}{3}$$"
        )
        assert [r.text for r in regions if r.type == "delim"] == ["$$", "$$"]

    def test_partition_code_block(self):
        text = '```python\ndef hello():\n    print("Hello, world!")\n```'
        regions = TextPartitioner().partition("Here is some code:\n" + text + "\nThat's it.")
        assert [r.text for r in regions if r.type == "delim"] == ["```python\n", "\n```"]
        assert [r.text for r in regions if r.type == "code"] == [
            'def hello():\n    print("Hello, world!")'
        ]

    def test_partition_keeps_whitespace_gaps(self):
        regions = TextPartitioner().partition("$a$ $b$")
        assert "".join(r.text for r in regions) == "$a$ $b$"
        assert [r.type for r in regions].count("nl") == 1

    @pytest.mark.parametrize(
        "text",
        [
            "It costs $5 and $10 today.",
            "$20,000 and $30,000",
            "US$5 and US$10",
            "from $5-$10",
            "$x$5",
            "a $ b$",
            "a $b $",
            "\\$x$",
        ],
    )
    def test_dollar_that_cannot_delimit_math_is_text(self, text):
        assert [(r.type, r.text) for r in TextPartitioner().partition(text)] == [("nl", text)]

    @pytest.mark.parametrize(
        "text,math",
        [
            ("It costs $5, so $x$ is cheap", ["x"]),
            ("\\$5 and $y$", ["y"]),
            ("$a\\$b$", ["a\\$b"]),
        ],
    )
    def test_inline_math_after_currency_and_escapes(self, text, math):
        assert [r.text for r in TextPartitioner().partition(text) if r.type == "math"] == math

    def test_inline_code_does_not_hide_later_math(self):
        regions = TextPartitioner().partition("Cost `$5` and $x$ here")
        assert [(r.type, r.text) for r in regions] == [
            ("nl", "Cost "),
            ("delim", "`"),
            ("code", "$5"),
            ("delim", "`"),
            ("nl", " and "),
            ("delim", "$"),
            ("math", "x"),
            ("delim", "$"),
            ("nl", " here"),
        ]

    @pytest.mark.parametrize(
        "text,regions",
        [
            ("```py sum(x)```", [("delim", "```"), ("code", "py sum(x)"), ("delim", "```")]),
            ("``a`b``", [("delim", "``"), ("code", "a`b"), ("delim", "``")]),
            ("``a`", [("nl", "``a`")]),
        ],
    )
    def test_code_span_closes_on_equal_backtick_run(self, text, regions):
        assert [(r.type, r.text) for r in TextPartitioner().partition(text)] == regions

    @pytest.mark.parametrize(
        "fence,language",
        [("```python\n", "python"), ("``` C++ title=x\n", "C++"), ("```\n", "")],
    )
    def test_fence_language_is_first_word_of_info_string(self, fence, language):
        regions = TextPartitioner().partition(fence + "x = 1\n```")
        assert [(r.type, r.text, r.language) for r in regions] == [
            ("delim", fence, ""),
            ("code", "x = 1", language),
            ("delim", "\n```", ""),
        ]

    @given(mixed_text)
    @settings(max_examples=500, deadline=None)
    @example("Cost `$5` and $x$ here")
    @example("```c\na // b\n``` and `$5` $y$ \\$z$")
    def test_partition_tiles_input(self, text):
        regions = TextPartitioner().partition(text)
        bounds = [0, *(r.end for r in regions)]
        assert [r.start for r in regions] == bounds[:-1]
        assert bounds[-1] == len(text)
        assert all(r.text and r.text == text[r.start : r.end] for r in regions)
        assert not any(a.type == b.type == "nl" for a, b in pairwise(regions))
        for i, region in enumerate(regions):
            if region.type in ("math", "code"):
                assert 0 < i < len(regions) - 1
                assert regions[i - 1].type == regions[i + 1].type == "delim"


class TestMathTokenizer:
    def test_tokenize_latex_command(self):
        tokens = MathTokenizer().tokenize(r"\frac{1}{2}")
        assert tokens == [r"\frac", "{1}", "{2}"]

    def test_tokenize_keeps_whitespace(self):
        assert MathTokenizer().tokenize("a + b") == ["a", " ", "+", " ", "b"]

    def test_tokenize_number(self):
        assert "3.14159" in MathTokenizer().tokenize("3.14159")

    def test_is_atomic(self):
        tokenizer = MathTokenizer()
        assert tokenizer.is_atomic(r"\alpha")
        assert tokenizer.is_atomic("123")
        assert tokenizer.is_atomic("x_i")


class TestCodeTokenizer:
    def test_tokenize_python(self):
        tokens = CodeTokenizer().tokenize("def hello():")
        assert tokens == ["def", " ", "hello", "(", ")", ":"]

    def test_tokenize_keeps_indentation(self):
        assert CodeTokenizer().tokenize("if a:\n    b") == ["if", " ", "a", ":", "\n    ", "b"]

    def test_tokenize_string(self):
        tokens = CodeTokenizer().tokenize('s = "hello"')
        assert [t for t in tokens if "hello" in t] == ['"hello"']

    def test_is_keyword(self):
        tokenizer = CodeTokenizer()
        assert tokenizer.is_keyword("def")
        assert tokenizer.is_keyword("class")
        assert not tokenizer.is_keyword("hello")

    def test_is_literal(self):
        tokenizer = CodeTokenizer()
        assert tokenizer.is_literal("123")
        assert tokenizer.is_literal('"hello"')

    @pytest.mark.parametrize(
        "code",
        [
            "q = x // 2  # floor",
            "y **= a[::2]",
            "if (n := f(x)) >= 0: pass",
            "def f(a) -> int: return a @ b ... # x",
            "x<-1",
            "s = 'a#b'  # c\r\nt = \"//\"\r\n",
            "for i in r:\n    s += i ** 2  # sq\n",
        ],
    )
    def test_python_pieces_match_python_tokenizer(self, code):
        expected = [
            tok.string
            for tok in tokenize.generate_tokens(io.StringIO(code).readline)
            if tok.string.strip()
        ]
        pieces = CodeTokenizer().tokenize(code, "python")
        assert [piece for piece in pieces if not piece.isspace()] == expected

    @pytest.mark.parametrize("op", sorted(op for op in token.EXACT_TOKEN_TYPES if len(op) > 1))
    def test_python_operators_are_one_piece(self, op):
        assert CodeTokenizer().tokenize(f"a{op}b", "python") == ["a", op, "b"]

    @pytest.mark.parametrize(
        "language,code,pieces",
        [
            (
                "c",
                "q = x / 2; // half",
                ["q", " ", "=", " ", "x", " ", "/", " ", "2", ";", " ", "// half"],
            ),
            ("cpp", "a /* b */ c", ["a", " ", "/* b */", " ", "c"]),
            ("javascript", 's = "//x"; // c', ["s", " ", "=", " ", '"//x"', ";", " ", "// c"]),
        ],
    )
    def test_c_family_comments(self, language, code, pieces):
        assert CodeTokenizer().tokenize(code, language) == pieces

    @pytest.mark.parametrize(
        "language,op",
        [
            ("c", "->"),
            ("c", "++"),
            ("c", "&&"),
            ("c", "||"),
            ("cpp", "::"),
            ("cpp", "<=>"),
            ("java", ">>>="),
            ("javascript", "==="),
            ("javascript", "!=="),
            ("javascript", "=>"),
            ("javascript", "**"),
            ("typescript", "?."),
            ("typescript", "??"),
            ("go", ":="),
            ("rust", "->"),
        ],
    )
    def test_c_family_operators_are_one_piece(self, language, op):
        assert CodeTokenizer().tokenize(f"a{op}b", language) == ["a", op, "b"]

    def test_unknown_language_has_no_comments(self):
        assert CodeTokenizer().tokenize("x ** 2 // y # z") == [
            "x", " ", "**", " ", "2", " ", "//", " ", "y", " ", "#", " ", "z",
        ]

    @pytest.mark.parametrize(
        "info,pieces",
        [
            ("python", ["q", " ", "=", " ", "x", " ", "//", " ", "2", "  ", "# floor"]),
            ("Python", ["q", " ", "=", " ", "x", " ", "//", " ", "2", "  ", "# floor"]),
            ("c", ["q", " ", "=", " ", "x", " ", "// 2  # floor"]),
            ("", ["q", " ", "=", " ", "x", " ", "//", " ", "2", "  ", "#", " ", "floor"]),
        ],
    )
    def test_fence_language_selects_comment_syntax(self, info, pieces):
        text = f"```{info}\nq = x // 2  # floor\n```"
        assert [piece.text for piece in pretokenize(text) if piece.kind == "code"] == pieces

    @given(mixed_text, st.sampled_from(["python", "c", "", "unknown"]))
    @settings(max_examples=300, deadline=None)
    def test_pieces_concatenate_to_input(self, text, language):
        assert "".join(CodeTokenizer().tokenize(text, language)) == text


class TestNLTokenizer:
    def test_tokenize_attaches_leading_space(self):
        assert NLTokenizer().tokenize("Hello, world!") == ["Hello", ",", " world", "!"]

    def test_tokenize_keeps_newlines_and_unicode(self):
        tokens = NLTokenizer().tokenize("café\n\nis_prime")
        assert tokens == ["café", "\n", "\n", "is", "_", "prime"]

    def test_is_number(self):
        tokenizer = NLTokenizer()
        assert tokenizer.is_number("123")
        assert tokenizer.is_number("3.14")
        assert not tokenizer.is_number("hello")

    def test_is_punctuation(self):
        tokenizer = NLTokenizer()
        assert tokenizer.is_punctuation(".")
        assert tokenizer.is_punctuation("!")
        assert not tokenizer.is_punctuation("hello")


class TestTFSMetric:
    def test_compute_tfs_whole_number(self):
        metrics = compute_tfs("The number 123 is here", ["The", " number", " 123", " is", " here"])
        assert metrics.atomic_splits == 0

    def test_compute_tfs_split_number(self):
        text = "The number 123 is here"
        tokens = ["The", " ", "number", " ", "1", "2", "3", " ", "is", " ", "here"]
        metrics = compute_tfs(text, tokens)
        assert metrics.atomic_splits == 1
        assert metrics.tfs_score < 1.0

    def test_compute_tfs_latex(self):
        text = r"The command \alpha is Greek"
        tokens = ["The", " ", "command", " ", r"\alpha", " ", "is", " ", "Greek"]
        assert compute_tfs(text, tokens).atomic_splits == 0
        split = ["The", " ", "command", " ", r"\al", "pha", " ", "is", " ", "Greek"]
        assert compute_tfs(text, split).atomic_splits == 1

    def test_compute_tfs_rejects_lossy_tokens(self):
        with pytest.raises(ValueError, match="concatenate"):
            compute_tfs("hello world", ["hello", "world"])

    def test_evaluator(self):
        tokens = ["Test", " ", "text", " ", "with", " ", "$", "x", "^", "2", "$"]
        metrics = TFSEvaluator().compute_tfs("Test text with $x^2$", tokens)
        assert metrics.total_tokens == len(tokens)


def test_corpus_builder_feeds_tfs():
    text = "Calculate $\\sum_{i=1}^n i = \\frac{n(n+1)}{2}$ using ```python sum(range(n+1))```"
    tokens = CorpusBuilder().process_document(text)
    assert compute_tfs(text, tokens).total_tokens == len(tokens)
