# HMTT — Hybrid Math-Text Tokenizer

Notes on concept + implementation, based on `ananta-update/HMTT/`.

## Concept

Generic BPE tokenizers fragment structured content: `\frac` can split into `\f`+`rac`,
`x_i` can merge/split unpredictably, code identifiers get mangled. HMTT avoids this by
tokenizing NL / Math / Code with separate domain-aware pre-tokenizers **before** BPE ever
runs, then training one unified BPE vocabulary on the pre-tokenized corpus. Because every
pre-token is already an atomic unit and BPE pre-tokenizes on whitespace, merges can never
cross an atom boundary — that's the entire "atomicity constraint" mechanism.

Design principles (from README):
- Discrete, not continuous — no encoder/VAE/latent vectors, 100% symbolic + BPE
- Atomicity first — never split LaTeX commands, variables, numbers, code primitives
- Domain awareness — different strategy per region type
- Lossless decode

Based on paper: "Bridging the Semantic Gap: A Hybrid Math-Text Tokenizer"

## Pipeline

### Stage 1 — Partitioning
`preprocessing/partitioner.py` → `TextPartitioner.partition()`

- Regex-matches math delimiters: `$...$`, `$$...$$`, `\[...\]`, `\begin{equation|align|eqnarray|gather|multline}...\end{...}`
- Regex-matches code delimiters: `` `...` ``, ` ```...``` `
- Sorts all matches by start position, drops overlaps, fills remaining gaps as NL regions
- Output: ordered `List[Region(type, text, start, end)]`

### Stage 2 — Domain-specific pre-tokenization

**Math** — `preprocessing/math_tokenizer.py` (`MathTokenizer`)
- Character-scanning state machine (not just regex split)
- LaTeX commands atomic, matched via a regex built from a *learned* command set
  (`DynamicMathAnalyzer`) or generic `\[a-zA-Z]+` fallback when nothing learned yet
- `learn_from_text()` lets it pick up new commands on the fly mid-stream
- Numbers atomic, including scientific notation (`3.14159`, `2.71828`, `1e-10`)
- Variables with sub/superscripts atomic: `x_i`, `\theta^{(t)}` — recursive brace matching
  via `_extract_braced_content` (tracks depth, skips `\{`/`\}` escapes)
- Braced groups, parens/brackets, 2-char operators (`==`, `<=`, `**`, ...), then single-char
  operators as fallback
- `is_atomic(token)` classifies a token post-hoc as atomic (command / number / variable)

**Code** — `preprocessing/code_tokenizer.py` (`CodeTokenizer`)
- Attempts tree-sitter AST parsing, but `_init_tree_sitter` unconditionally sets
  `tree_sitter_available = False` — **in practice this always falls back to regex**,
  despite the "AST-aware" framing in the docs
- Regex path: quote-aware string literals (handles escapes), `//` `#` `/* */` comments,
  hex/binary/octal/float numbers, identifiers (checked against a *learned* keyword set via
  `DynamicCodeAnalyzer._looks_like_keyword`), 3-char then 2-char multi-char operators
  (`===`, `>>>`, `->`, `**=`, ...), then single-char punctuation
- `is_keyword` / `is_identifier` / `is_literal` all delegate partly to the dynamic analyzer

**NL** — `preprocessing/nl_tokenizer.py` (`NLTokenizer`)
- GPT-4-style regex: contractions (`'s`, `'re`, `'ve`, ...), letters, digits, non-alphanumeric
  runs, whitespace
- Unicode-aware variant via optional `regex` module (`\p{L}`, `\p{N}`), else ASCII-only
  `SIMPLE_PATTERN`
- Helper methods for contraction expansion and punctuation splitting exist but aren't
  wired into the default `tokenize()` path

**Dynamic analyzers** — `preprocessing/dynamic_analyzer.py`
- Deliberately avoid hardcoded keyword/LaTeX-command lists. Instead:
  - `DynamicMathAnalyzer`: extracts `\command` patterns + math symbols from a corpus,
    keeps ones above `min_frequency`
  - `DynamicCodeAnalyzer`: extracts word tokens from code, classifies as "keyword" by
    heuristic (`count >= 3`, length 2–10, lowercase or True/False/None, not already seen
    as an identifier); separately extracts "builtins" as called-but-not-user-defined names
- Rationale: adapts to unseen languages/notations without code changes, at the cost of
  heuristic noise (e.g. a frequently-used short lowercase variable name could get
  misclassified as a keyword)

`training/corpus_builder.py` (`CorpusBuilder.process_document`) ties stages 1–2 together:
partition → dispatch each region to its tokenizer → concatenate all pre-tokens → write as
one space-joined line per document. This space-joined, already-atomic corpus is what gets
fed to BPE training.

### Stage 3 — BPE vocabulary training
`training/vocab_trainer.py` (`VocabTrainer`), wraps HuggingFace `tokenizers`:
- `Tokenizer(BPE(unk_token="<unk>"))`
- Pre-tokenizer = `WhitespaceSplit` (corpus is already pre-tokenized, so this just prevents
  BPE from merging across the space-joined atoms)
- `BpeTrainer(vocab_size=256000 default, min_frequency=2, special_tokens=[...])`
- `initial_alphabet` seeded with ASCII (32–126), Greek letters, plus reserved tokens:
  a hardcoded list of common LaTeX commands (`\frac`, `\sqrt`, `\alpha`, ...) and code
  keywords (`def`, `class`, `return`, ...) — this is a second, separate atomicity guard
  layered on top of the pre-tokenization one
- Special tokens: `<pad> <s> </s> <unk> <mask>`

Note: there is no explicit "constraint enforcement" logic inside BPE training itself —
atomicity is entirely a side effect of (a) pre-tokenizing atoms before BPE sees them and
(b) seeding those atoms into the initial alphabet/reserved tokens so BPE starts with them
already as single vocab entries.

### Stage 4 — Encode / Decode
`inference/encoder.py` (`HMTTEncoder`):
partition → domain pre-tokenize → space-join → `tokenizer.encode()` → ids →
optionally wrap with `<s>` / `</s>` ids. Also exposes `encode_with_offsets`,
`count_tokens`, `tokenize_text`, batch variants.

`inference/decoder.py` (`HMTTDecoder`):
`tokenizer.decode(ids, skip_special_tokens=True)` → regex post-process to strip spaces
introduced by the space-joining (before punctuation, around `()`/`[]`, collapse multi-space).

## Evaluation — Tokenization Fidelity Score (TFS)
`evaluation/tfs_metric.py`

```
TFS = 1 - (FragmentationLoss / MaxPossibleLoss)
MaxPossibleLoss = len(original_text)
FragmentationLoss = atomic_splits + inappropriate_merges
```

- `atomic_splits`: LaTeX commands / numbers / subscripted-or-superscripted variables found
  in the source text that don't survive intact in the token stream
- `inappropriate_merges`: punctuation glued onto a word (`hello.`), word glued onto leading
  punctuation (`.hello`), or a run of ≥3 unrelated operator characters merged into one token
- `_is_preserved_in_tokens` check is fairly loose: it also accepts a substring that merely
  appears somewhere in the joined token stream, not just as a single discrete token — so
  the metric can undercount splits in edge cases
- Also supports `compare_tokenizers()` (A/B) and `evaluate_dataset()` (corpus-level average)

## Module map

```
HMTT/
├── preprocessing/
│   ├── partitioner.py       NL/MATH/CODE segmentation
│   ├── math_tokenizer.py    LaTeX-aware atomic tokenizer
│   ├── code_tokenizer.py    regex tokenizer (tree-sitter path unused)
│   ├── nl_tokenizer.py      GPT-4 style regex tokenizer
│   └── dynamic_analyzer.py  corpus-driven keyword/command learning
├── training/
│   ├── corpus_builder.py    partition + tokenize + write corpus
│   └── vocab_trainer.py     BPE training w/ reserved-token seeding
├── inference/
│   ├── encoder.py           text -> ids
│   └── decoder.py           ids -> text
├── evaluation/
│   └── tfs_metric.py        TFS quality score
├── utils/                   io.py, logging.py
├── examples/                train_tokenizer.py, use_tokenizer.py, evaluate_tfs.py
└── cli.py                   build-corpus / train-vocab / encode / decode / evaluate
```

## Verified against test suite (`pytest tests/test_hmtt.py -v`, 2026-07-13)

23/25 pass. Two failures confirm the gaps below are real, not just theoretical:

- `TestCodeTokenizer::test_is_keyword` — `CodeTokenizer().is_keyword("hello")` returns
  `True`. Cause: `_looks_like_keyword` heuristic (`len<=8 and islower and isalpha`) matches
  any short lowercase word, not just actual keywords.
- `TestTFSMetric::test_compute_tfs_split_number` — text `"123"` tokenized as
  `["1","2","3"]` still reports `atomic_splits == 0`. Cause: `_is_preserved_in_tokens`
  falls back to checking if the substring appears anywhere in `''.join(tokens)`, so a
  fragmented number still "matches" because `"123"` is a substring of `"123"` joined.

## Known gaps / things to double check against current code
- Tree-sitter integration is a stub — code tokenization is regex-only right now.
- `NLTokenizer.preprocess_contractions` / `split_punctuation` are defined but not called
  from `tokenize()` — dead code unless something else invokes them.
- TFS's `_is_preserved_in_tokens` substring check can pass even when a token was actually
  split, because it falls back to "appears anywhere in the joined tokens."
- Dynamic keyword/command learning is heuristic (frequency + shape), so misclassification
  is possible on unusual corpora — verify vocab output before trusting reserved-token lists
  on a new domain.
