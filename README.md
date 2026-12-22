# Ananta

Ananta is research code for symbolic mathematical reasoning. It has three working parts, each of which runs on its own:

- **HMTT**, a lossless domain-aware tokenizer for mixed prose, LaTeX and code.
- **RLS**, an exact checker for real polynomial nonnegativity, with optional Lean 4 replay of its proofs.
- A LoRA fine-tuning pipeline for `deepseek-ai/deepseek-math-7b`.

The energy-based learner (SLEB) is **not implemented**.

Where to read next:

- [End-to-end design](docs/design/2026-12-22-ananta-end-to-end-design.md): the current proposal for joining the parts into one system.
- [Research journal](ANANTA_RESEARCH.md): decisions, experiments and the current verdict, newest entries last.
- [Research notes](docs/research/): digests of the four Ananta papers in [`papers/`](docs/research/papers/) and literature surveys in [`literature/`](docs/research/literature/).

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![Development Status](https://img.shields.io/badge/status-research%20%2F%20active%20development-orange)]()

## Overview

Standard subword tokenizers (the BPE and byte-level BPE schemes used in GPT-4, LLaMA and most open-weight models) were trained mostly on natural language and code. As a result, they treat mathematical notation as an arbitrary character sequence. `\frac` can be split into `[\, fr, ac]`, `x_{i+1}` can be cut at the brace, and an unfamiliar LaTeX command can be broken into meaningless shards. HMTT adds a domain-aware pre-tokenization stage that splits text into prose, math and code regions before BPE merges are learned, so no merge crosses a region or piece boundary.

The [Recursive Logic Subsystem](#recursive-logic-subsystem-rls) checks structured mathematical evidence with exact rational arithmetic, using only the Python standard library. The LoRA pipeline fine-tunes `deepseek-ai/deepseek-math-7b` on the DeepMind Mathematics Dataset. None of these parts is connected to the others yet.

## Architecture

### HMTT: Hybrid Math-Text Tokenizer

HMTT is lossless. Pre-tokenization never deletes a character, and the vocabulary is byte-level BPE with the matching byte-level decoder, so `decode(encode(s)) == s` for every string. A property test in `tests/test_hmtt.py` checks this. See [`HMTT/README.md`](HMTT/README.md) for details.

**Stage 1: region partitioning.** [`TextPartitioner`](HMTT/preprocessing/partitioner.py) tiles the input into `nl`, `math`, `code` and `delim` regions. Math is delimited by `$...$`, `$$...$$`, `\[...\]` and `\begin{equation|align|eqnarray|gather|multline}`. Code is delimited by `` `...` `` and fenced blocks. The delimiters themselves become `delim` regions. Concatenating the regions reproduces the input exactly.

**Stage 2: domain splitters.** [`pretokenize()`](HMTT/preprocessing/pipeline.py) is the single pipeline shared by corpus building and encoding. It sends each region to its splitter and returns `Piece`s that tile the input:

- [`MathTokenizer`](HMTT/preprocessing/math_tokenizer.py) is a hand-written LaTeX scanner. It keeps commands (`\frac`, `\alpha`), numbers, braced groups and sub/superscripted variables (`x_{i+1}`) as single pieces, and keeps whitespace runs.
- [`CodeTokenizer`](HMTT/preprocessing/code_tokenizer.py) is a regex tokenizer for identifiers, literals, operators and whitespace/indentation. Keywords come from Python's `keyword` module. There is no tree-sitter parser.
- [`NLTokenizer`](HMTT/preprocessing/nl_tokenizer.py) uses a GPT-2-style regex, so a single leading space attaches to the following word, number or punctuation run.

There is no corpus-driven command or keyword learning, and the vocabulary has no reserved LaTeX or keyword lists.

**Stage 3: BPE training.** [`CorpusBuilder`](HMTT/training/corpus_builder.py) writes a JSONL corpus with one JSON array of piece strings per document. [`VocabTrainer`](HMTT/training/vocab_trainer.py) trains byte-level BPE with each piece as one word, so merges never cross piece boundaries. A rare piece can still be split into several tokens. Every byte is in the base alphabet, so there is no `<unk>`. The special tokens `⟨pad⟩ ⟨s⟩ ⟨/s⟩ ⟨mask⟩` use characters outside the byte-level alphabet, so no merged token can collide with them. `VocabTrainer` defaults to 256,000 tokens, but the CLI's `--vocab-size` defaults to 50,000, so set the size explicitly.

**Stage 4: encoding and decoding.** [`HMTTEncoder`](HMTT/inference/encoder.py) runs `pretokenize()` and then byte-level BPE on each piece. By default it wraps the output in `⟨s⟩ … ⟨/s⟩`, and it can also return character offsets into the input. [`HMTTDecoder`](HMTT/inference/decoder.py) performs byte-level decoding, with no cleanup step.

**Stage 5: quality measurement.** [`TFSEvaluator`](HMTT/evaluation/tfs_metric.py) computes the Tokenization Fidelity Score:

```
TFS = 1 - (FragmentationLoss / MaxPossibleLoss)
```

`FragmentationLoss` counts atoms (LaTeX commands, numbers, sub/superscripted variables) that have a token boundary inside them, plus heuristic inappropriate merges. `MaxPossibleLoss` is the character length of the input. The tokens must concatenate to the original text, and `compute_tfs` raises `ValueError` if they do not.

`HMTT` has no `__main__.py`, so run the CLI as `python -m HMTT.cli` from the repository root. `build-corpus` needs `--jsonl` (one `{"text": ...}` object per line) or `--text-files` (comma-separated paths):

```bash
python -m HMTT.cli build-corpus docs.jsonl corpus.jsonl --jsonl
python -m HMTT.cli train-vocab corpus.jsonl tokenizer.json --vocab-size 300 --min-frequency 1
printf '%s\n' 'Solve $\frac{x^2}{2} = 1$' | python -m HMTT.cli encode tokenizer.json - > ids.txt
python -m HMTT.cli decode tokenizer.json ids.txt
python -m HMTT.cli evaluate tokenizer.json docs.jsonl --jsonl
```

The vocabulary size above suits a toy corpus. The HMTT design and TFS come from Ghosh, "Bridging the Semantic Gap: A Hybrid Math-Text Tokenizer for Enhanced Logical Reasoning in Large Language Models" ([ResearchGate](https://www.researchgate.net/publication/393773297/Bridging_the_Semantic_Gap_A_Hybrid_Math-Text_Tokenizer_for_Enhanced_Logical_Reasoning_in_Large_Language_Models)). The code differs from the paper in several places, which are listed in the [HMTT digest](docs/research/papers/hmtt.md).

### Recursive Logic Subsystem (RLS)

RLS checks claims that a polynomial with rational coefficients is nonnegative for **all real assignments**. Every request and response carries the protocol version `ananta.rls.v2`. It runs from the repository root on Python 3.10+ with only the standard library.

A request contains one frozen problem and one piece of evidence. There are five evidence kinds:

| `kind` | Fields | Decides |
| --- | --- | --- |
| `counterexample` | `point` | **REFUTED** if the polynomial is negative at the rational point |
| `sos` | `squares` | **PROVED** if the weighted sum of squares equals the polynomial exactly |
| `gram` | `basis`, `matrix` | **PROVED** if the polynomial equals `zᵀQz` for the monomial basis `z` and a symmetric rational matrix `Q` that is positive semidefinite |
| `partial` | `squares`, `remaining`, `probes` | Never decides by itself unless the identity is already exact; reports whether an append-only branch is `blocked` |
| `proof` | `lemmas`, `tree` | **PROVED** if the proof tree concludes exactly the goal |

A proof tree is built from seven rules. Each node concludes `p ≥ 0` for every real assignment, or `p > 0` when the node is strict:

| Rule | Fields | Concludes |
| --- | --- | --- |
| `sq` | `factor` | `factor² ≥ 0` |
| `const` | `value` | `c ≥ 0` for a nonnegative rational `c`, strict when `c > 0` |
| `scale` | `weight`, `of` | `w·p ≥ 0` for `w ≥ 0` |
| `add` | `of` (nonempty list) | the sum, strict if any child is strict |
| `mul` | `of` (nonempty list) | the product, strict if all children are strict |
| `lemma` | `id`, `map` | an earlier lemma with its variables replaced by polynomials |
| `cancel` | `multiplier`, `of`, `quotient` | `q ≥ 0` when the multiplier `m > 0` is strict and `of` concludes exactly `m·q` |

Lemmas are content-addressed. A lemma's `id` is the SHA-256 of its canonical statement, which `lemma_id(problem)` returns. Each lemma in a request carries `{"id", "statement", "proof"}`, and its proof is checked in the same request before anything can cite it. A lemma can only cite earlier lemmas. A proved result lists the lemma ids it depends on, transitively, in `dependencies`.

This proof shows $x^2-2x+3=(x-1)^2+2 \ge 0$:

```sh
python -m src.rls <<'JSON'
{
  "version": "ananta.rls.v2",
  "problem": {
    "kind": "forall_real_nonnegative",
    "variables": ["x"],
    "terms": [[[2], [1, 1]], [[1], [-2, 1]], [[0], [3, 1]]]
  },
  "evidence": {
    "kind": "proof",
    "lemmas": [],
    "tree": {"rule": "add", "of": [
      {"rule": "sq", "factor": [[[1], [1, 1]], [[0], [-1, 1]]]},
      {"rule": "const", "value": [2, 1]}
    ]}
  }
}
JSON
# {"dependencies": [], "rule": "proof.exact_identity", "status": "CHECKED", "verdict": "PROVED", "version": "ananta.rls.v2"}
```

Each term is an exponent vector in variable order plus a rational `[numerator, positive_denominator]`. Use integers only. The empty list of terms is zero. RLS rejects duplicate powers, unknown or missing fields, floats, negative exponents, negative weights and duplicate JSON keys. Freeze the problem before asking a model for evidence, and store the original request with the result. The verdict applies only to the supplied statement.

The same checks are available from Python:

```python
from src.rls import (check_candidate, check_counterexample, check_gram, check_proof,
                     inspect_partial, lemma_id)

goal = {"kind": "forall_real_nonnegative", "variables": ["x"], "terms": [[[2], [1, 1]]]}
x_squared = {"weight": [1, 1], "terms": [[[1], [1, 1]]]}
assert check_candidate(goal, [x_squared])["verdict"] == "PROVED"

point = {"x": [-1, 2]}
linear = dict(goal, terms=[[[1], [1, 1]]])
assert check_counterexample(linear, point)["verdict"] == "REFUTED"

overshoot = dict(x_squared, weight=[2, 1])
step = inspect_partial(goal, [overshoot], remaining=1, probes=[point])
assert step["blocked"] and step["verdict"] == "UNKNOWN"

# AM-GM as a lemma a^2 - 2ab + b^2 >= 0, instantiated at a = x^2, b = y^2.
amgm = {"kind": "forall_real_nonnegative", "variables": ["a", "b"],
        "terms": [[[2, 0], [1, 1]], [[1, 1], [-2, 1]], [[0, 2], [1, 1]]]}
lemma = {"id": lemma_id(amgm), "statement": amgm,
         "proof": {"rule": "sq", "factor": [[[1, 0], [1, 1]], [[0, 1], [-1, 1]]]}}
quartic = {"kind": "forall_real_nonnegative", "variables": ["x", "y"],
           "terms": [[[4, 0], [1, 1]], [[2, 2], [-2, 1]], [[0, 4], [1, 1]]]}
use = {"rule": "lemma", "id": lemma["id"],
       "map": {"a": [[[2, 0], [1, 1]]], "b": [[[0, 2], [1, 1]]]}}
result = check_proof(quartic, use, [lemma])
assert result["verdict"] == "PROVED" and result["dependencies"] == [lemma["id"]]

# Gram evidence: x^2 - 2x + 3 = z^T Q z with z = (x, 1).
quadratic = dict(goal, terms=[[[2], [1, 1]], [[1], [-2, 1]], [[0], [3, 1]]])
gram = [[[1, 1], [-1, 1]], [[-1, 1], [3, 1]]]
assert check_gram(quadratic, [[1], [0]], gram)["verdict"] == "PROVED"
```

`check_gram(problem, basis, matrix)` checks Gram evidence. `basis` is a list of exponent vectors and `matrix` is a list of rows of rational pairs. RLS decides whether `Q` is positive semidefinite by exact symmetric elimination. If `Q` is not, the result is `gram.not_psd` together with a rational `witness` vector `v` for which `vᵀQv < 0`. `check_request(record)` accepts the full JSON shape. Points must assign each variable exactly once.

**Outcomes and exit codes.**

- **PROVED** requires an exact identity. **REFUTED** requires a negative value of the original polynomial. Both have status `CHECKED` and exit with code 0, so inspect `verdict` to see which one occurred.
- **UNKNOWN** with status `INVALID` or `INCOMPLETE` exits with code 1. The `rule` field names the diagnostic. An SOS mismatch returns the `residual`, which is the target minus the proposed sum. A proof failure returns the `path` of the failing node. For partial evidence, `blocked` applies only to appending more nonnegative squares. An open branch may still be impossible to complete.
- Malformed input (status `MALFORMED`, which includes a request with any version other than `ananta.rls.v2`) exits with code 2. A resource limit (status `RESOURCE_LIMIT`) exits with code 3. Both yield **UNKNOWN**.

**Resource limits.**

| Limit | Value |
| --- | --- |
| CLI input | one UTF-8 record, at most 1 MiB |
| Problem | at most 16 distinct ASCII identifiers, each at most 64 characters |
| Input polynomial | at most 256 terms, total degree at most 64, integers at most 256 bits |
| Evidence | at most 64 squares, 8 probes, 128 Gram basis monomials, 64 lemmas, 2,048 proof nodes and proof depth 32 |
| Arithmetic | at most 2^20 term products per request, 65,536 terms per intermediate polynomial, 2,048 bits per reduced numerator or denominator, and 1,024 returned residual terms |

**Lean replay.** [`src/rls/lean.py`](src/rls/lean.py) translates a `proof` or `gram` request that Python has already proved into a Lean 4 + Mathlib theorem over ℝ. The theorem statements, including each lemma's name (the SHA-256 of its statement), come from [`src/rls/lean_statement.py`](src/rls/lean_statement.py), which reads the raw request and imports only the standard library; the proofs are rendered from the kernel's parse. A kernel bug in reading a statement or computing a content address therefore cannot change what Lean is asked to prove. Each proof node becomes one `have`: `sq_nonneg`, `add_nonneg`, `mul_nonneg`, lemma instantiation, and `nonneg_of_mul_nonneg_right` for `cancel`. A Gram matrix becomes the weighted squares of its exact LDLᵀ factorization. `ring` closes only the exact identities. Lean must accept the theorem, and `#print axioms` may report only `propext`, `Classical.choice` and `Quot.sound`. Replay requires `lake` (on `PATH` or in `~/.elan/bin`) and a built [`formal/AnantaFormal`](formal/AnantaFormal) project, which pins Lean and Mathlib `v4.38.0-rc2`. Fetch the prebuilt Mathlib once with `lake exe cache get` in that directory; without it the Lean tests skip and say why.

```sh
python -m src.rls.lean --selfcheck       # built-in examples must pass; tampered copies must fail
python -m src.rls.lean request.json      # Python check, then Lean replay; exit 0 iff Lean accepts
```

With Mathlib already built, `--selfcheck` took 20 to 47 seconds in three runs on an M4 laptop.

**Tests.**

```sh
python -m unittest discover -s tests -p 'test_rls*.py' -v
# The historical pilot interpolation checker additionally imports NumPy.
python -m experiments.sos_pilot.replay_rls
```

`tests/test_rls_lean.py` skips itself when `lake` or the Lean project is missing.

RLS covers only this polynomial fragment. Automatic formalization and recursive knowledge growth driven by a model remain research goals; see the [design](docs/design/2026-12-22-ananta-end-to-end-design.md) and the [journal](ANANTA_RESEARCH.md). The RLS idea comes from Ghosh, "A Critical Analysis of the Proposed Recursive Logic Subsystem for Self-Learning LLMs in Scientific Discovery" ([ResearchGate](https://www.researchgate.net/publication/395473790_A_Critical_Analysis_of_the_Proposed_Recursive_Logic_Subsystem_for_Self-Learning_LLMs_in_Scientific_Discovery)), a conceptual paper with no implementation ([digest](docs/research/papers/rls.md)).

### Energy-based learner (SLEB): not implemented

SLEB is a proposed learner. It would train on an energy functional over reasoning traces, shaped by RLS verdicts. No energy functional, sampler or verifier-guided training exists in the code, and `EBSL-Engine/` is an empty directory. A small CPU pilot of an energy scorer on SOS certificates is recorded in the [journal](ANANTA_RESEARCH.md) and lives in `experiments/sos_pilot/`. The proposal is described in Ghosh, "An Energy-Based Self-Learning Engine for Neuro-Symbolic Scientific Reasoning" ([ResearchGate](https://www.researchgate.net/publication/397885858/An_Energy-Based_Self-Learning_Engine_for_Neuro-Symbolic_Scientific_Reasoning)); see the [digest](docs/research/papers/sleb.md).

### The proposed full loop

The diagram shows a proposed integration. HMTT, the LoRA trainer and RLS currently run separately, and the trainer uses its base model's tokenizer. The [end-to-end design](docs/design/2026-12-22-ananta-end-to-end-design.md) supersedes this sketch.

```
                 +--------------------+
   text  ----->  |   HMTT (encode)    |  — implemented (HMTT/)
                 +---------+----------+
                           |
                           v
                 +--------------------+
                 | DeepSeek-Math-7B   |
                 |   + LoRA adapter   |  — implemented (src/training/)
                 +---------+----------+
                           |
                           v
                 +--------------------+
                 |  generated trace   |
                 +---------+----------+
                           :
                           v
                 +--------------------+
                 |   RLS verifier     |  — polynomial checker + Lean replay (src/rls/)
                 +---------+----------+
                           :
                           v
                 +--------------------+
                 |  SLEB energy       |  — proposed only (EBSL-Engine/ is empty)
                 |    minimization    |
                 +---------+----------+
                           :
                           +....> feedback into generation (proposed, not implemented)
```

The overview paper that connects these pieces into a single system proposal is Ghosh, "Ananta: A Self-Learning LLM for Symbolic and Scientific Reasoning" ([ResearchGate](https://www.researchgate.net/publication/392438202/Ananta_A_Self-Learning_LLM_for_Symbolic_and_Scientific_Reasoning)).

## Fine-tuning and evaluation pipeline

The training system fine-tunes `deepseek-ai/deepseek-math-7b` with LoRA on the [DeepMind Mathematics Dataset](https://github.com/deepmind/mathematics_dataset), which provides problem-solution pairs at five difficulty levels (`train-easy`, `train-medium`, `train-hard`, `interpolate`, `extrapolate`). Three processors in [`src/data/`](src/data/) handle different layouts of that dataset, and all three emit instruction/input/output records:

- [`MathDatasetProcessor`](src/data/data_processor.py) expects the standard DeepMind directory structure.
- [`FlexibleMathDatasetProcessor`](src/data/flexible_data_processor.py) detects alternative directory naming automatically.
- [`simple_data_converter.py`](src/data/simple_data_converter.py) is a minimal plaintext-to-JSON converter.

There are two training entry points:

- [`easy_train.py`](src/training/easy_train.py) is a single-file pipeline sized for RTX 3050-class hardware. It loads the model in 8-bit, applies LoRA (`r=8`, `alpha=32`, `dropout=0.1`) on `q_proj`/`v_proj`, uses a 512-token maximum sequence length and a 90/10 train/validation split, and saves a checkpoint every 500 steps.
- [`train_ananta.py`](src/training/train_ananta.py) wraps `AnantaTrainer` around TRL's `SFTTrainer`. It reads hyperparameters from a JSON config (default [`configs/train_config.json`](configs/train_config.json): learning rate `5e-5`, sequence length 1024, cosine schedule with `adamw_torch`), supports optional Weights & Biases logging, and writes final metrics to `training_metrics.json`.

[`AnantaEvaluator`](src/evaluation/evaluate_model.py) generates responses for held-out problems, extracts a numerical answer by regex, and compares it with the reference within a floating-point tolerance. It reports accuracy by difficulty level, response-time statistics and basic error patterns. [`run_pipeline.py`](src/run_pipeline.py) runs data processing, training, evaluation and Hugging Face Spaces deployment prep in one command (`--step all`) by calling the underlying scripts.

## Results

No experimental result in this repository comes from the four Ananta papers. The papers' reported numbers were not produced by experiments. The overview paper says its data "are based on simulations and not real data". The HMTT paper's tables and TFS values have no runs behind them. The RLS paper is a conceptual analysis. The SLEB paper's experiment section is a plan whose numbers are presented as results. The [paper digests](docs/research/papers/) give the evidence for each.

What the repository does measure is in the [research journal](ANANTA_RESEARCH.md): the SOS certificate pilot, its exact RLS replay, and the RLS v2 and Lean replay checks. Classical baselines on the RLS-Hard benchmark, including a lemma-aware one, and the families where all of them still fail, are in [experiments/rls_hard](experiments/rls_hard/README.md). The LoRA pipeline has never produced a checkpoint, so no accuracy numbers exist.

```bash
# TFS score for a tokenizer on a JSONL dataset
python -m HMTT.cli evaluate tokenizer.json eval.jsonl --jsonl

# Accuracy by difficulty level for a fine-tuned checkpoint
python src/evaluation/evaluate_model.py --model_path ./deepseek_finetuned \
    --dataset_path formatted_math_dataset.json
```

The second command requires the DeepMind Mathematics Dataset and a fine-tuned checkpoint, and neither is bundled with this repository.

## Installation and quickstart

```bash
git clone https://github.com/Prigoistic/ananta-oss.git
cd ananta-oss/ananta-update
python -m pip install -r HMTT/requirements.txt   # HMTT: tokenizers>=0.22,<1.0, regex, pytest, hypothesis
python -m pip install -r requirements.txt        # LoRA pipeline only (torch, transformers, peft, ...)
```

RLS needs no installation. `tokenizers` 1.x is excluded because it has no `trainers` module. Run everything from the repository root so that `HMTT` and `src` import as packages.

```python
from HMTT.preprocessing import pretokenize
from HMTT.training.corpus_builder import CorpusBuilder
from HMTT.training.vocab_trainer import VocabTrainer
from HMTT.inference.encoder import HMTTEncoder
from HMTT.inference.decoder import HMTTDecoder

text = "The integral $\\int_0^1 x^2\\,dx$ equals `1/3`."
print([(p.kind, p.text) for p in pretokenize(text)])
# [('nl', 'The'), ('nl', ' integral'), ('nl', ' '), ('delim', '$'), ('math', '\\int'), ...]

docs = [text, "Solve $\\frac{x^2}{2} = 1$ for $x$."]
CorpusBuilder().build_corpus(docs, "corpus.jsonl")
VocabTrainer(vocab_size=400, min_frequency=1).train(["corpus.jsonl"], "tokenizer.json")

ids = HMTTEncoder("tokenizer.json").encode(text)
assert HMTTDecoder("tokenizer.json").decode(ids) == text
```

## Project structure

```
ananta-update/
├── HMTT/                            # Hybrid Math-Text Tokenizer
│   ├── preprocessing/
│   │   ├── partitioner.py           # Tiles text into nl/math/code/delim regions
│   │   ├── pipeline.py              # pretokenize(): shared by training and encoding
│   │   ├── math_tokenizer.py        # LaTeX scanner with atomic commands and variables
│   │   ├── code_tokenizer.py        # Regex code tokenizer
│   │   └── nl_tokenizer.py          # GPT-2-style prose tokenizer
│   ├── training/
│   │   ├── corpus_builder.py        # Documents to a JSONL corpus of pieces
│   │   └── vocab_trainer.py         # Byte-level BPE; merges stay inside pieces
│   ├── inference/
│   │   ├── encoder.py               # Text to token IDs, with offsets
│   │   └── decoder.py               # Token IDs to text (exact)
│   ├── evaluation/
│   │   └── tfs_metric.py            # Tokenization Fidelity Score
│   ├── examples/                    # Runnable usage demos
│   ├── cli.py                       # `python -m HMTT.cli ...`
│   └── utils/                       # I/O and logging helpers
├── src/
│   ├── rls/
│   │   ├── polynomial.py            # Bounded exact sparse polynomial arithmetic
│   │   ├── statement.py             # Frozen statements and their content addresses
│   │   ├── proof.py                 # Proof-tree rules, lemmas and dependencies
│   │   ├── gram.py                  # Exact PSD check for Gram-matrix evidence
│   │   ├── checker.py               # Protocol ananta.rls.v2 and the Python API
│   │   ├── lean.py                  # Lean 4 replay and axiom audit
│   │   ├── lean_statement.py        # Lean statements from the raw request, no kernel code
│   │   ├── ontology.py              # Content-addressed record store with status rules
│   │   └── __main__.py              # JSON CLI: `python -m src.rls`
│   ├── data/                        # DeepMind Mathematics dataset processors
│   ├── training/                    # easy_train.py, train_ananta.py
│   ├── domains/sos.py               # RLS-Hard generators with kernel-checked ground truth
│   ├── baselines/                   # Classical SDP, enumeration, refutation and lemma baselines
│   ├── evaluation/
│   │   ├── evaluate_model.py        # AnantaEvaluator
│   │   └── sos_bench.py             # RLS-Hard harness: isolated attempts and curves
│   └── run_pipeline.py              # Orchestrates data, train, evaluate, deploy
├── formal/AnantaFormal/             # Lean 4 + Mathlib project used by RLS replay
├── experiments/sos_pilot/           # Bounded certificate search, energy-scorer pilot, RLS replay
├── experiments/rls_hard/            # Phase 2 and B2 baseline runs and probes on RLS-Hard
├── EBSL-Engine/                     # SLEB placeholder, empty
├── configs/train_config.json        # Default training hyperparameters
├── demos/app.py                     # Gradio interface (works without a trained model)
├── deployment/                      # HF Spaces packaging
├── tests/
│   ├── test_hmtt.py                 # HMTT tests, including the round-trip property test (pytest)
│   ├── test_rls*.py                 # RLS checker, proof trees and Lean replay (unittest)
│   ├── test_domains_sos.py          # RLS-Hard generators and splits (unittest)
│   ├── test_baselines.py            # Classical baselines and the kernel gate (unittest)
│   ├── test_sos_bench.py            # RLS-Hard report aggregation (unittest)
│   └── test_ananta.py               # Manual interactive model-inference script
├── docs/
│   ├── design/                      # End-to-end design
│   └── research/                    # Paper digests and literature surveys
└── ANANTA_RESEARCH.md               # Research journal
```

## Papers

- Ghosh, P. "Ananta: A Self-Learning LLM for Symbolic and Scientific Reasoning." [ResearchGate](https://www.researchgate.net/publication/392438202/Ananta_A_Self-Learning_LLM_for_Symbolic_and_Scientific_Reasoning) · [digest](docs/research/papers/ananta-overview.md)
- Ghosh, P. "Bridging the Semantic Gap: A Hybrid Math-Text Tokenizer for Enhanced Logical Reasoning in Large Language Models." [ResearchGate](https://www.researchgate.net/publication/393773297/Bridging_the_Semantic_Gap_A_Hybrid_Math-Text_Tokenizer_for_Enhanced_Logical_Reasoning_in_Large_Language_Models) · [digest](docs/research/papers/hmtt.md)
- Ghosh, P. "A Critical Analysis of the Proposed Recursive Logic Subsystem for Self-Learning LLMs in Scientific Discovery." [ResearchGate](https://www.researchgate.net/publication/395473790/A_Critical_Analysis_of_the_Proposed_Recursive_Logic_Subsystem_for_Self-Learning_LLMs_in_Scientific_Discovery) · [digest](docs/research/papers/rls.md)
- Ghosh, P. "An Energy-Based Self-Learning Engine for Neuro-Symbolic Scientific Reasoning." [ResearchGate](https://www.researchgate.net/publication/397885858/An_Energy-Based_Self-Learning_Engine_for_Neuro-Symbolic_Scientific_Reasoning) · [digest](docs/research/papers/sleb.md)

The overview paper describes the whole proposed system, and the other three cover HMTT, RLS and SLEB. As stated under [Results](#results), the results these papers report were not produced by experiments.

## Citation

```bibtex
@article{ghosh2025ananta,
  title   = {Ananta: A Self-Learning LLM for Symbolic and Scientific Reasoning},
  author  = {Ghosh, Priyam},
  year    = {2025},
  url     = {https://www.researchgate.net/publication/392438202/Ananta_A_Self-Learning_LLM_for_Symbolic_and_Scientific_Reasoning}
}
```

## Status and limitations

**HMTT.** Implemented and tested in `tests/test_hmtt.py`, including the `decode(encode(s)) == s` property test. Code is tokenized by regex (there is no tree-sitter parser), and math by a hand-written scanner (there is no LaTeX parser). HMTT has never been connected to a model. The CLI default vocabulary size (50,000) and `VocabTrainer`'s default (256,000) disagree, so pass `--vocab-size` explicitly.

**RLS.** Implemented and tested for the polynomial fragment above. Lean replay covers `proof` and `gram` evidence; the other evidence kinds are checked in Python only. Autoformalization and model-driven lemma growth are not implemented.

**SLEB.** Not implemented. See [above](#energy-based-learner-sleb-not-implemented).

**Data processing and LoRA fine-tuning.** Implemented but never run to a checkpoint here. `easy_train.py` and `train_ananta.py` require a Hugging Face token with access to `deepseek-ai/deepseek-math-7b`. `src/data/data_processor.py` hardcodes a Windows path as its dataset default, so pass `--dataset_dir` explicitly or use `flexible_data_processor.py`.

**Evaluation and demo.** `AnantaEvaluator` and the Gradio app in `demos/app.py` run without a trained model, and the demo falls back to dataset-only mode. Neither has been run against a real checkpoint.

This is research code under active development. RLS runs from the checkout on CPU. Lean replay additionally needs the Lean toolchain. The fine-tuning pipeline has its own model, dataset and hardware requirements.

## License

`setup.py` and `HMTT/setup.py` declare an MIT classifier, but the repository has no `LICENSE` file. Treat the licensing status as unresolved until one is added.

**Project lead:** Priyam Ghosh, [github.com/Prigoistic/ananta-oss](https://github.com/Prigoistic/ananta-oss)
