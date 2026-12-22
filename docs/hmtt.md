# Hybrid Math-Text Tokenizer (HMTT)

## Overview

HMTT is a **discrete tokenization system** that combines natural language, mathematical LaTeX, and code tokenization with BPE (Byte-Pair Encoding) vocabulary learning. It is **NOT** an encoder, VAE, or latent vector model—it is purely symbolic and BPE-based.

## Key Features

- **Domain-Aware Partitioning**: Automatically segments text into Natural Language, Math (LaTeX), and Code regions
- **Structure-Aware Tokenization**: 
  - Math: Preserves LaTeX commands, variables, and numbers atomically
  - Code: regex tokenization of identifiers, keywords, operators, and whitespace/indentation
  - NL: GPT-2 style regex pre-tokenization (leading space attached to the next word)
- **Lossless**: pre-tokenization never deletes characters, and byte-level BPE with its
  matching decoder gives `decode(encode(s)) == s` for every string (property-tested)
- **BPE Vocabulary Training**: Unified byte-level vocabulary; merges never cross piece boundaries

## Architecture

```
src/ananta/hmtt/
├── preprocessing/          # Text partitioning and domain tokenizers
│   ├── partitioner.py      # NL/MATH/CODE/DELIM segmentation
│   ├── pipeline.py         # pretokenize(): the one pipeline for training and encoding
│   ├── math_tokenizer.py   # LaTeX-aware math tokenizer
│   ├── code_tokenizer.py   # Regex code tokenizer
│   └── nl_tokenizer.py     # GPT-2 style NL tokenizer
├── training/               # Corpus building and vocabulary training
│   ├── corpus_builder.py   # Writes JSONL corpora of pieces
│   └── vocab_trainer.py    # Byte-level BPE vocabulary trainer
├── inference/              # Encoding and decoding
│   ├── encoder.py          # Text → Token IDs
│   └── decoder.py          # Token IDs → Text
└── utils/                  # Utilities
    ├── io.py               # File I/O helpers
    └── logging.py          # Logging utilities
```

## Installation

From the repository root:

```bash
pip install -e '.[hmtt]'        # tokenizers>=0.22,<1.0 and regex
pip install -e '.[hmtt,dev]'    # plus pytest, hypothesis and ruff, to run the tests
```

`tokenizers` 1.x is excluded: it has no `trainers` module.

## Quick Start

### 1. Training a Tokenizer

```python
from ananta.hmtt.training.corpus_builder import CorpusBuilder
from ananta.hmtt.training.vocab_trainer import VocabTrainer

# Prepare documents
documents = [
    "The equation $E = mc^2$ relates energy and mass.",
    "Calculate: $$\\int_0^1 x^2 dx = \\frac{1}{3}$$",
    "Python code: ```python\ndef factorial(n):\n    return 1 if n <= 1 else n * factorial(n-1)\n```"
]

# Build corpus
builder = CorpusBuilder()
builder.build_corpus(documents, "corpus.jsonl")

# Train vocabulary
trainer = VocabTrainer(vocab_size=50000)
trainer.train(["corpus.jsonl"], "tokenizer.json", verbose=True)
```

### 2. Encoding Text

```python
from ananta.hmtt.inference.encoder import HMTTEncoder

encoder = HMTTEncoder("tokenizer.json")

text = "The formula $x = \\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}$ solves quadratic equations."
token_ids = encoder.encode(text)
tokens = encoder.tokenize_text(text)

print(f"Token IDs: {token_ids}")
print(f"Tokens: {tokens}")
```

### 3. Decoding Tokens

```python
from ananta.hmtt.inference.decoder import HMTTDecoder

decoder = HMTTDecoder("tokenizer.json")

decoded_text = decoder.decode(token_ids)
print(f"Decoded: {decoded_text}")
```

## Command Line

`python -m ananta.hmtt.cli` has four commands. `build-corpus` reads either `--jsonl` (one
`{"text": ...}` object per line) or `--text-files` (comma-separated paths):

```bash
python -m ananta.hmtt.cli build-corpus docs.jsonl corpus.jsonl --jsonl
python -m ananta.hmtt.cli train-vocab corpus.jsonl tokenizer.json --vocab-size 300 --min-frequency 1
python -m ananta.hmtt.cli encode tokenizer.json input.txt > ids.txt
python -m ananta.hmtt.cli decode tokenizer.json ids.txt
```

`VocabTrainer` defaults to 256,000 tokens and the CLI's `--vocab-size` to 50,000, so set the size
explicitly; 300 suits a toy corpus like this one. `decode` prints the text followed by a newline.

## Pipeline Details

### Stage 1: Partitioning

The `TextPartitioner` segments input text into regions in one left-to-right scan. At each `$`,
backtick run or backslash, the first construct that matches wins and the scan resumes right after
it, so `` Cost `$5` and $x$ here `` yields the code `$5` and the math `x`:

- **Math**: `$$...$$`, `\[...\]`, `\begin{equation}...\end{equation}` (and `align`, `gather`, ...),
  and `$...$` under pandoc's rule: the opening `$` is not followed by whitespace, and the first
  unescaped `$` after it is neither preceded by whitespace nor followed by a digit. `It costs $5
  and $10` stays text.
- **Code**: fenced blocks, whose language is the first word of the info string (` ```python `),
  and inline code closed by a backtick run of the same length, as in CommonMark
- **Escapes**: outside code, `\` escapes the next character, so `\$` is a literal dollar
- **Delimiters**: the `$`, `$$`, fences and language tags themselves, kept as their own regions
- **Natural Language**: Everything else, including whitespace-only gaps

Concatenating the regions reproduces the input exactly.

### Stage 2: Domain-Specific Tokenization

Each region is tokenized according to its domain:

#### Math Tokenizer
- LaTeX commands: `\frac`, `\alpha`, `\sum`
- Variables: `x_i`, `\theta^{(t)}`
- Numbers: `3.14159`
- Operators: `+`, `-`, `\cdot`
- Preserves atomicity of commands and variables

#### Code Tokenizer
- The fence language picks the comment syntax: Python `#`; C-family (C, C++, C#, Java, JavaScript,
  TypeScript, Go, Rust, ...) `//` and `/* */`; no comments for any other or missing language
- Multi-character operators are one piece, longest match first: `**`, `//`, `:=`, `->`, `===`.
  Python fences use Python's own operator set, so `a[::2]` keeps two `:` pieces
- Identifiers: `factorial`, `my_var`
- Keywords: `def`, `class`, `return`
- Literals: `"hello"`, `123`
- Whitespace runs, including indentation, are kept as pieces

#### NL Tokenizer
- GPT-2 style regex: `'s|'t|...| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
- A single leading space attaches to the following word, number, or punctuation run
- Newlines and other whitespace runs are kept as pieces

### Stage 3: BPE Training

The `VocabTrainer` trains byte-level BPE with each piece as one word, so merges never
cross piece (or domain) boundaries. Pieces are not guaranteed to become single tokens:
rare pieces are still split by BPE. Every byte is in the base alphabet, so there is no
`<unk>`. Special tokens (`⟨pad⟩ ⟨s⟩ ⟨/s⟩ ⟨mask⟩`) use characters outside the byte-level
alphabet, so no merged token can collide with them.

### Stage 4: Encoding/Decoding

- **Encoder**: `pretokenize()` → byte-level BPE per piece → token IDs (offsets index the input)
- **Decoder**: byte-level decoding; the output equals the encoded input

## Evaluation

The Tokenization Fidelity Score (TFS) is retired: it scores one token for a whole formula as
perfect, and its paper values were never computed (errata E-37, E-45). Its code is in
`archive/hmtt-v1/`. The replacement metrics are exact round trip as a gate, per-domain bits
per byte, atom split rate, over-merge rate, boundary F1 and digit alignment (design §8). They
are not implemented yet.

## Testing

```bash
pytest tests/hmtt
```

## Design Principles

1. **Discrete, Not Continuous**: HMTT is a symbolic tokenizer, not a neural encoder
2. **Atomicity First**: Never split formal symbols (math commands, variables, numbers)
3. **Domain Awareness**: Different tokenization strategies for NL, Math, and Code
4. **BPE-Based**: Uses standard BPE with constraints for vocabulary learning
5. **Lossless**: `decode(encode(s)) == s` for every string, enforced by a property test

## Limitations

- Code is tokenized by regex; there is no tree-sitter parser yet
- Math is tokenized by a hand-written scanner; there is no LaTeX parser yet
- Keyword detection uses Python's `keyword` module
- The partitioner has no block level: inline `$...$` and inline code may cross a blank line or
  run into a later fenced block, and LaTeX ``` ``quotes'' ``` are read as inline code
- Comment syntax is known only for Python and C-family fences

## Citation

This implementation is based on the research paper:
"Bridging the Semantic Gap: A Hybrid Math-Text Tokenizer"
