# HMTT paper digest: "Bridging the Semantic Gap: A Hybrid Math-Text Tokenizer for Enhanced Logical Reasoning in Large Language Models"

| | |
|---|---|
| Paper | `<local papers>/hybrid_tokenizer.pdf`, 20 pp., dated July 16, 2025 (pdfTeX) |
| Earlier draft | `<local papers>/Enhanced Math-Text Tokenizer Research Paper_.docx` (differences in §9) |
| Author | Priyam Ghosh (Ananta Research; BITS Pilani) |
| Code compared | `HMTT/` and `tests/test_hmtt.py` on branch `codex/rls-exact-checker`. HMTT was first committed on 2025-11-23 (`1a165da`). File and line references predate the lossless pipeline (PR #3) and the lexing fixes (PR #6); the errata's §4 describes the current code. |
| Environment used for measurements | repo `.venv`: Python 3.12.11, `tokenizers` 1.0.0, `regex` 2026.12.19 |
| Digest date | 2026-12-22 |

**Evidence labels.** **[measured]**: I ran the repo's code (see the Appendix). **[verified: X]**: checked against primary source X. **[paper]**: what the paper says. **[inferred]**: my reasoning from the above. **[unverified]**: from memory; check before relying on it.

---

## 0. Bottom line

1. **The idea is reasonable and testable, but the paper does not test it.** The idea is to route LaTeX, code and prose to structure-aware pre-tokenizers, then train one BPE vocabulary. The paper's results (Tables 3–4, TFS values, Figure 2) are not backed by runs:
   - the appendices meant to hold the full results are placeholders ("This section would contain …");
   - Figure 2 does not plot the data the text describes;
   - several setup facts are impossible or wrong;
   - the repository shows HMTT has never been connected to a model.

   Treat every number in the paper as illustrative (§3.3).
2. **The theory needs repair.** Eq. (1) claims `H(S|T) > 0` for BPE, but BPE is invertible, so `H(S|T) = 0`. The HMTT pipeline is the one that loses information **[measured]**. Making formal units *coarser* tokens (whole numbers, whole braced groups) also works against the token-awareness result [1] that the paper uses as its foundation (§6.3).
3. **The code is a pre-tokenizer prototype, not the paper's system.**
   - **Parsers:** there is no LaTeX parser (`pylatexenc` is never used) and the tree-sitter path is a stub.
   - **Paper mismatches:** the prose regex is not GPT-4's, and the TFS formula differs from the paper's.
   - **Decoding is lossy:** 0 of 5 sample texts round-trip. Distinct inputs receive identical token IDs under **any** vocabulary, including two Python programs that differ only in indentation **[measured]**.
   - **Broken in the current venv:** with the installed `tokenizers` 1.0.0, `VocabTrainer`, `HMTTEncoder.encode` and `HMTTDecoder.decode` all fail **[measured]**.
4. **Order of work for v2 (§7):**
   1. A lossless, span-based pipeline guarded by property tests.
   2. Real parsers.
   3. A metric that penalizes both splits and over-merges.
   4. A number and vocabulary policy chosen by small controlled experiments.
   5. Model integration through tokenizer extension or transfer on the DeepSeek-Math base, evaluated in bits per byte and on generation tasks.
5. **Worth keeping:**
   - the dual-stream partitioning idea, as an experimental variable;
   - a boundary-alignment metric (TFS, redefined);
   - the MathCode-Syn task design (LaTeX → Python with unit tests), which is cheap to generate and useful for Ananta;
   - the paper's limitations section, which is accurate about parser brittleness.

---

## 1. Thesis and section-by-section summary

### Thesis

The paper argues that LLMs are weak at formal reasoning largely because of tokenization. Subword BPE "semantically fragments" atomic formal units (LaTeX commands, multi-digit numbers, identifiers), which forces the model to reassemble meaning and degrades chain-of-thought.

It proposes the Hybrid Math-Text Tokenizer (HMTT):
- Split documents by delimiters into math (`$…$`, `$$…$$`, `\begin{equation}`), code (backtick fences) and natural language.
- Pre-tokenize math with a `pylatexenc`-derived parser into atomic units (commands, symbols, structured identifiers, numbers).
- Pre-tokenize code with tree-sitter ASTs (identifiers, literals, keywords and operators).
- Pre-tokenize prose with GPT-4's split regex.
- Join all pre-tokens with whitespace and train one BPE vocabulary of 256,144 entries on a 2.5 TB mix of The Pile, arXiv LaTeX and The Stack v2.

The paper reports that Llama-3.1-8B fine-tuned with HMTT beats the same model with its native tokenizer, `cl100k_base` and a Gemini SentencePiece tokenizer on every benchmark. The headline numbers are MATH "+12.6 pp", Symbolic-Reversal 98.9% vs ≤12.5%, and the new MathCode-Syn benchmark at +15.9 pp. It also reports that a new Tokenization Fidelity Score (`TFS = 1 − N_frag/N_atomic`) "is a strong predictor" of accuracy. It frames all this as the *Tokenization-Reasoning Alignment Hypothesis*.

### Summary by section

- **Abstract and §1 Introduction.** LLMs are fluent but brittle at formal reasoning. The hypothesis is a "tokenization bottleneck", and §1 defines "semantic fragmentation". The contributions are announced as "fourfold", but five are listed:
  1. analysis of the bottleneck;
  2. design and public release of HMTT;
  3. the MathCode-Syn benchmark;
  4. empirical validation on an 8B model;
  5. the TFS metric.
- **§2.1 Information obfuscation.**
  - BPE is frequency-driven and blind to syntax.
  - "Token Awareness" [1].
  - An information-theoretic framing (Eq. 1).
  - Examples: `123456789 → ['123','456','789']`, `num_iterations → ['num','_','iter','ations']`.
  - Table 1 contrasts commercial tokenizers with HMTT's "ideal" output.
- **§2.2 The arithmetic anomaly.** Arithmetic runs right to left, while tokenization runs left to right [2]. Numbers get fragmented (`1000 → 10, 00`). Reversing digits is called a workaround; "the tokenizer itself" should treat numbers "as atomic units with inherent place-value structure".
- **§2.3 CoT fidelity.** Fragmented intermediate values (`x = 1.235 → ['x','=','1','.','23','5']`) inject noise. Failure cascades from micro to meso to macro scale. This is offered as the reason more reasoning tokens can fail to help.
- **§3 Related work.**
  - §3.1 Domain-adapted vocabularies: code tokenizers [5] and Paramanu-Ganita [22]. HMTT claims to move "beyond statistical likelihood to syntactic correctness".
  - §3.2 Tool use (ToRA [23]): HMTT is positioned as an "enabler".
  - §3.3 Semantic and latent tokenization (UIST [25], SeTok [26], VQ-VAE reasoning tokens [17]), framed as "Structure-Aware Quantization". HMTT does this with hand-written parsers.
- **§4 HMTT.**
  - Four design principles.
  - Delimiter-based partitioning.
  - Formal stream: a `pylatexenc`-based LaTeX parser and tree-sitter ASTs.
  - Natural-language stream: `GPT4_SPLIT_PATTERN`.
  - Pre-tokens are whitespace-joined, and BPE is trained with HF `tokenizers`.
  - Corpus: 40/30/30 split of 1 TB / 750 GB / 750 GB; vocabulary 256,144.
  - Inference mirrors training.
- **§5 Experimental design.**
  - Base model is Llama 3.1 8B. The HMTT arm resizes the embeddings and LM head to 256,144 rows, "initialized randomly".
  - Baselines: Native (128k), "GPT4o" (`cl100k_base`) and "Gemini" (262k SentencePiece).
  - All arms get the same SFT on the benchmarks' training splits.
  - Benchmarks are in Table 2; the TFS metric is Eq. (2).
- **§6 Results.**
  - Table 3: HMTT is best everywhere.
  - Table 4 ablation: removing the formal stream costs −10.6 MATH; a 128k vocabulary costs −3.7 MATH.
  - A worked CoT example on a MATH problem.
  - TFS: 0.96 for HMTT vs 0.43–0.48 for the others; Figure 2 is the correlation plot.
- **§7 Discussion.**
  - The alignment hypothesis: reasoning is "upper-bounded" by tokenizer–grammar alignment.
  - Agentic and RL benefits (speculative).
  - Limitations: parser brittleness, coverage, and ethics around notational bias.
  - Future work: learnable structural tokenizers (SeTok, FragmentNet).
- **§8 Conclusion.** Restates the claims.
- **Appendices.**
  - A: implementation details.
  - B: MathCode-Syn construction.
  - C and D are placeholders: "This section would contain …" and "This section would provide …".

---

## 2. Definitions, equations and algorithms (verbatim)

Quoted from the PDF. `pdftotext` drops underscores; I restored them after checking the rendered pages (`my_variable`, `num_iterations`, `x_i`, `calculate_loss`, `user_id`, `GPT4_SPLIT_PATTERN`, `is_prime`, `log_2`). Hyphenation from line wrapping is removed.

**Semantic fragmentation (§1).**
> This leads to what we term semantic fragmentation: the decomposition of semantically atomic units—such as a LaTeX command like \frac{a}{b}, a multi-digit number like 12345, or a variable name like my_variable—into a sequence of arbitrary, meaningless sub-tokens [1, 4].

**Token Awareness (§2.1).**
> The core of the problem can be formalized through the concept of Token Awareness, as introduced by Zhang et al. (2025) [1]. A model can only reason about properties that are explicitly represented in its input tokens. If a property essential for a task—such as the numerical value of a digit, the identity of a mathematical operator, or the full name of a program variable—is obscured by being merged into an opaque, multi-character token, the model loses awareness of that property [1]. It is then forced to rely on memorizing the properties of every single token in its vast vocabulary, a strategy that is both inefficient and prone to failure on unseen or novel inputs [2, 1].

**Information-theoretic framing and Eq. (1) (§2.1).**
> From an information-theoretic perspective, semantic fragmentation introduces a representational bottleneck that increases the conditional entropy of the reasoning process. Let S be a formal expression (e.g., a mathematical formula) and T = {t1, t2, . . . , tk} be its tokenized representation. An ideal, semantically-aligned tokenizer would produce tokens that are conditionally independent given the structure of S. However, a standard BPE tokenizer creates a sequence where the mutual information I(ti; ti+1|S) is artificially high for adjacent tokens that were once part of the same semantic unit. This forces the model to expend capacity to reconstruct the original structure, increasing the entropy of the reasoning chain, H(Y|T), where Y is the correct answer. The information loss can be conceptualized as:
>
> `𝓛_frag = H(S|T) > 0`  **(1)**
>
> where a perfect tokenizer would yield H(S|T) = 0. HMTT is designed to minimize this fragmentation loss.

**Design principles (§4.1).**
> 1. Preserve Formal Semantics: The primary objective is to ensure that any syntactically valid and semantically atomic unit within a formal language (e.g., a LaTeX command, a function name in code, a multi-digit number) can be represented by a single, indivisible token. This prevents the semantic fragmentation that plagues standard tokenizers.
> 2. Maintain Natural Language Fluency: The tokenizer must not sacrifice performance or compression efficiency on general-purpose text. The solution for formal languages should not come at the cost of degrading performance on the natural language tasks where LLMs already excel.
> 3. Unified Vocabulary: A single vocabulary and model should handle both streams seamlessly. This is crucial for enabling the LLM to learn cross-domain relationships, such as the connection between a mathematical concept described in a textbook and its implementation in a code library.
> 4. Efficiency and Scalability: The design must be computationally efficient for both the one-time training of the tokenizer and, critically, for the high-throughput inference-time tokenization of new text. This ensures its practical applicability in real-world systems [5].

**Content-aware partitioning (§4.2.1).**
> • For Mathematical Content: The tokenizer identifies standard LaTeX environments. This includes inline math delimited by dollar signs ($...$), display math enclosed in double dollar signs ($$...$$), and block environments like \begin{equation}...\end{equation}.
> • For Source Code: The tokenizer recognizes markdown-style code fences, which are three backticks (\`\`\`). It also handles language-specific tags (e.g., \`\`\`python) to identify the programming language, which can inform the subsequent parsing step.
>
> Any text that is not enclosed within these formal language markers is, by default, classified and processed as natural language.

**Formal language processor (§4.2.2).**
> • Math Sub-stream (LaTeX Parser): LaTeX blocks are passed to a lightweight but robust LaTeX parser. For this work, we utilize a modified subset of the pylatexenc library, optimized for speed and focused on structural parsing rather than rendering. The parser traverses the LaTeX source and generates a simplified syntax tree. From this tree, we extract nodes corresponding to atomic semantic units. These include:
>   – Commands: \frac, \int, \sum, \sqrt, etc.
>   – Symbols: \alpha, \beta, \mathbb{R}, \mathcal{L}, etc.
>   – Structured Identifiers: Complete variable names with subscripts or superscripts, like x_i or \theta^{(t)}.
>   – Numbers: Any sequence of digits, including decimals.
>
>   Each of these extracted units is treated as a single, indivisible "super-character" or pre-token.
>
> • Code Sub-stream (AST Parser): Code blocks are routed to a language-appropriate parser. We leverage the highly efficient tree-sitter library, which supports a wide range of programming languages. The parser generates an Abstract Syntax Tree (AST) for the code block [27]. We traverse the AST to extract key structural elements as atomic pre-tokens, including:
>   – Identifiers: Full variable and function names (e.g., calculate_loss, user_id).
>   – Literals: String and numeric literals.
>   – Keywords and Operators: for, if, def, class, +, ==, etc.

**Natural language processor (§4.2.3).**
> All text residing outside the formal blocks is processed by a regex-based pre-tokenizer. To ensure high quality for general English text, we adopt the GPT4_SPLIT_PATTERN [10, 11]. This pattern has been shown to be highly effective at handling contractions, splitting on punctuation, and isolating numbers in a way that is conducive to the subsequent BPE training process.

For reference, the cited pattern **[verified: karpathy/minbpe `minbpe/regex.py`]**:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+
```

Note `\p{N}{1,3}`: this pattern splits `123456789` into `123|456|789`. That is the exact fragmentation Table 1 attributes to GPT-4o.

**Merging (§4.2.4).**
> After both streams have processed their respective content, the document is reconstructed. The output is a single sequence of strings, where each string is either a chunk of natural language from the regex splitter or an atomic formal unit from the parsers. These strings are separated by whitespace, creating a unified stream of pre-tokens ready for BPE vocabulary training.

**Vocabulary construction (§4.3).**
> 1. General Text (40%): A 1-terabyte subset of The Pile, providing a strong foundation in general English grammar, fluency, and world knowledge.
> 2. Mathematics & Science (30%): A 750-gigabyte collection of LaTeX source files (.tex) harvested from a snapshot of the arXiv preprint server. We included papers from categories known to be math-intensive, such as cs.AI, cs.CL, math, and physics […]
> 3. Source Code (30%): A 750-gigabyte subset of The Stack v2 […]
>
> We utilize the Hugging Face tokenizers library for its high-performance, Rust-based implementation of BPE [28]. The pre-tokenized corpus described above is used to train a new vocabulary. A critical design choice is the vocabulary size. We selected a large vocabulary of 256,144 tokens. This decision is informed by the clear trend in state-of-the-art models towards larger vocabularies; for example, Llama 3 uses 128k tokens and Google's Gemini family uses a 262k token vocabulary [12, 29]. A larger vocabulary provides greater "capacity" to directly absorb the vast number of common formal constructs (LaTeX commands, library functions, common variable names) as single, atomic tokens.

**Hybrid encoding algorithm (§4.4).**
> 1. The string is passed through the dual-stream processor, which uses the same delimiters to identify and isolate formal language blocks (LaTeX and code).
> 2. The string is segmented into a list of chunks, where each chunk is either a natural language fragment (from the regex splitter) or a complete formal unit (from the parsers).
> 3. The trained BPE model is then applied to this list of pre-tokens.
> 4. Because the formal units were treated as single, indivisible "words" during training and the vocabulary is large, they are overwhelmingly likely to exist as single entries in the vocabulary and are thus mapped to single token IDs.
> 5. The natural language chunks are tokenized using the learned BPE merge rules, ensuring efficient compression.
>
> This hybrid process guarantees that a mathematical expression like ∫₀^∞ e^{−x²} dx is mapped to a single token or a very short sequence of semantic tokens, preventing fragmentation.

**Tokenization Fidelity Score, Eq. (2) (§5.3).**
> For a given expression E, its TFS is calculated as:
>
> `TFS(E) = 1 − N_frag / N_atomic`  **(2)**
>
> where N_atomic is the total number of atomic semantic units in the expression, as identified by a ground-truth parser (e.g., the number of nodes in an AST for code, or the number of commands and identifiers in a LaTeX expression). N_frag is the count of these atomic units that the tokenizer fragments into two or more tokens. A TFS of 1 indicates perfect semantic preservation (no fragmentation of atomic units), while a score closer to 0 indicates severe fragmentation. We can compute an average TFS for a tokenizer over an entire dataset to get a single score for its structural fidelity.

**Model modification and fine-tuning (§5.1).**
> Specifically, the token embedding layer and the final language modeling head are resized to match the HMTT vocabulary size of 256,144. The new embeddings are initialized randomly before the model undergoes fine-tuning.
> […] the fine-tuning dataset is a balanced mixture of examples drawn from the training splits of all our evaluation benchmarks. […] We use the standard cross-entropy loss and the AdamW optimizer with a consistent learning rate schedule for all models.

**Tokenization-Reasoning Alignment Hypothesis (§7.1).**
> This hypothesis states that an LLM's capacity for robust reasoning in a specific domain is upper-bounded by the degree of semantic alignment between its tokenizer's inductive biases and the underlying structural grammar of that domain. When the tokenizer fragments semantic atoms, it introduces a fundamental "representational impedance" between the problem and the model.

**Appendix A (implementation details).**
> The LaTeX parser was built using a stripped-down version of the pylatexenc Python library, with custom rules to identify and extract key mathematical commands and environments. The code parser utilizes the tree-sitter library with pre-built grammars for Python, Java, C++, and JavaScript. The BPE vocabulary was trained using the Hugging Face tokenizers library with a vocabulary size of 256,144, a min frequency of 2, and the standard GPT4_SPLIT_PATTERN for the natural language stream. Training was performed on the curated corpus for 48 hours on a machine with 64 CPU cores and 512 GB of RAM.

**Appendix B (MathCode-Syn).**
> The MathCode-Syn benchmark consists of 1,000 problems. Each problem was generated synthetically. First, a random mathematical formula involving a combination of algebraic, trigonometric, and exponential functions was generated. This formula was rendered into a LaTeX string. Second, a Python function template was created, including a docstring that contained the LaTeX formula and specified input and output variables. A ground-truth Python function was then generated to correctly implement the formula. Finally, a set of 10 unit tests, with random valid inputs, was created to verify the functional correctness of any model-generated solution. The dataset is split into 800 training, 100 validation, and 100 test examples.

---

## 3. Experiments and reported numbers

### 3.1 Setup as described [paper]

- **Arms.** Llama-3.1-8B with four tokenizers: Native (128k tiktoken-based), "GPT4o" (labeled `cl100k_base`, 100k), "Gemini" (262k SentencePiece), and HMTT (256,144). The HMTT arm randomly initializes new embeddings and LM head.
- **Training.** Identical supervised instruction tuning on a "balanced mixture" of all benchmarks' training splits, with AdamW and a "consistent learning rate schedule".
- **Benchmarks (Table 2).**
  - GSM8K: accuracy.
  - MATH: accuracy.
  - HumanEval: Pass@1.
  - MBPP: Pass@1.
  - Symbolic-Reversal: exact match on reversing a character string (from Zhang et al. [1]).
  - MathCode-Syn: functional correctness on generating Python from LaTeX (new; Appendix B).
- **Not reported:** learning rate, epochs, steps, batch size, SFT data size, seeds, decoding settings, prompt formats, shot counts, how the "GPT4o" and "Gemini" arms initialize their embeddings, and MathCode-Syn TFS values (§6.4 says TFS was computed on MathCode-Syn but reports only MATH).

### 3.2 Reported numbers [paper]

**Table 1** (illustrative tokenizations; no script or tokenizer versions given):

| Input | Tokenizer | Output shown | "HMTT Ideal Output" |
|---|---|---|---|
| `\frac{1}{x^2+1}` | Llama 3 (Tiktoken) | `['\\','fr','ac','{','1','}{','x','^','2','+','1','}']` | `['\frac{1}{x^2+1}']` |
| `123456789` | GPT-4o (cl100k_base) | `['123','456','789']` | `['123456789']` |
| `for i in range(n):` | Gemini (SentencePiece) | `[' for',' i',' in',' range','(','n','):']` | `['for i in range(n):']` |
| `is_prime(num)` | Llama 3 (Tiktoken) | `['is','_','prime','(','num',')']` | `['is_prime','(','num',')']` |

**Table 3** (main results):

| Model | GSM8K | MATH | HumanEval | MBPP | Symbolic-Reversal | MathCode-Syn |
|---|---|---|---|---|---|---|
| Llama-3.1-8B-Native | 78.4 | 35.2 | 72.1 | 75.5 | 11.3 | 38.9 |
| Llama-3.1-8B-GPT4o | 77.9 | 34.8 | 71.8 | 74.9 | 10.8 | 37.1 |
| Llama-3.1-8B-Gemini | 78.1 | 36.1 | 72.5 | 75.1 | 12.5 | 39.5 |
| Llama-3.1-8B-HMTT | 82.5 | 47.8 | 76.3 | 78.2 | 98.9 | 55.4 |

**Table 4** (ablation):

| Variant | MATH | MathCode-Syn |
|---|---|---|
| Full HMTT (256k) | 47.8 | 55.4 |
| HMTT w/o Formal Stream (256k) | 37.2 | 41.0 |
| HMTT w/ Small Vocab (128k) | 44.1 | 51.8 |

**§6.4 TFS on MATH:** HMTT 0.96, Native 0.45, GPT-4o 0.48, Gemini 0.43. Figure 2 is described as showing "a near-linear relationship".

**§6.3 CoT example:** "Find x if log₂(x) + log₂(x − 2) = 3". The baseline factors as `(x−4)(x+1)`; HMTT factors as `(x−4)(x+2)`. **Both conclude x = 4.**

### 3.3 How the numbers were obtained

No evidence shows that these experiments were run, and several facts show they could not have been as described. Treat Tables 3–4, the TFS values and Figure 2 as hypothetical.

1. **Placeholders.**
   - Appendix C: "This section would contain the complete, unabridged tables of results … including mean performance and standard deviation over multiple runs".
   - Appendix D: "This section would provide further side-by-side comparisons …".
   - The draft's Figure 2 is a text placeholder: "(A scatter plot would be placed here … There would be four points, one for each tokenizer, with a clear trend line showing positive correlation.)" **[measured: docx text]**
2. **Figure 2 does not show the described data.** The PDF figure is a scatter of hundreds of points.
   - Its x-axis ("Tokenizer Fidelity Score (TFS)") runs 0–180, but Eq. (2) bounds TFS to [0, 1].
   - Its log-scale y-axis ("Downstream Task Accuracy") goes above 100.
   - The text describes 4 tokenizers × ≤2 benchmarks.
   - The LaTeX package name "graphicx" leaks into the body text just above it.

   **[measured: image extracted from p. 14]**
3. **Impossible or wrong setup facts.**
   - "A 1-terabyte subset of The Pile": The Pile is 825 GiB in total **[verified: arXiv:2101.00027]**.
   - GPT-4o uses `o200k_base`, not `cl100k_base` **[verified: tiktoken `model.py`]**.
   - SFT draws "from the training splits of all our evaluation benchmarks", but HumanEval has no training split (164 test problems) **[unverified; well known]**.
   - §5.1 calls Llama 3.1 8B state of the art "as of late 2025" in a paper dated July 16, 2025.
   - Other signs of an unfinished document: "fourfold" contributions with five items; an unresolved citation `[7, ?, ?]`; unexplained edge labels in Figure 1 ("1", "2", "B", "X", "3 5", "6").
4. **The numbers do not fit the protocol.**
   - The HMTT arm gets 256,144 randomly initialized embedding rows plus a new LM head, then SFT on benchmark training splits only. Specializing a pretrained LLM's tokenizer takes fine-tuning on "more than 50 billion tokens" **[verified: Dagan et al., arXiv:2402.01035]**. Benchmark training splits are on the order of 10⁴ examples **[unverified: GSM8K ≈7.5k, MATH 7.5k]**.
   - The two baselines that also swap tokenizers land within 0.5 pp of Native on GSM8K and 0.9 pp on MATH. That is implausible if their embeddings were re-learned **[inferred]**.
   - HMTT's GSM8K 82.5 and MATH 47.8 are *below* Meta's published Llama-3.1-8B-Instruct scores (GSM8K 84.5 em_maj1@1, 8-shot CoT; MATH 51.9 final_em, 0-shot CoT) **[verified: Meta Llama 3.1 model card]**. Evaluation settings differ, but this contradicts "state-of-the-art performance for its model class".
5. **The mechanism contradicts the method.** Symbolic-Reversal's 98.9% is attributed to "preserving each character as an atomic unit". HMTT does the opposite: multi-character tokens and a 256k vocabulary.
6. **The granularity does not fit.**
   - MathCode-Syn has a 100-problem test set, and the draft defines correctness per problem ("passes all unit tests").
   - A single run therefore yields whole percentages. Reported values include 55.4, 38.9, 37.1, 39.5, 41.0 and 51.8.
   - Those would need unreported averaging **[inferred]**.
7. **Arithmetic slip.** "12.6 percentage point absolute improvement over the next-best baseline (Gemini)": 47.8 − 36.1 = **11.7**. The figure 12.6 is the gap to Native.
8. **Correlation.** With the paper's own numbers, Pearson r(TFS, MATH) = **+0.986** over four points. Over the three baselines it is **−0.945**. One point drives the correlation, and n = 4 supports no conclusion **[measured: `statistics.correlation`]**.
9. **The CoT example shows no outcome difference.** Both models answer 4. The baseline's backtick-delimited "fragments" are a typographic rendering, not model internals.
10. **The repository.**
    - The README's "Status and limitations" says no accuracy numbers are checked in (`README.md:272`).
    - Training code loads `deepseek-ai/deepseek-math-7b` with its own `AutoTokenizer` (`src/training/easy_train.py:69-75`).
    - HMTT is imported nowhere outside `HMTT/` and `tests/`.
    - There is no MathCode-Syn or Symbolic-Reversal code or data, and no trained vocabulary file.
    - HMTT was first committed 2025-11-23, four months after the paper's date **[measured: grep and git log]**.

---

## 4. Claims vs evidence

| # | Claim [paper] | Where | Evidence offered | Status |
|---|---|---|---|---|
| 1 | Tokenization is a primary cause of formal-reasoning brittleness | §1–2 | Citations [1], [2], [4] | **Partly supported** for arithmetic and character-level tasks ([1] and [2] are real and relevant). Not shown to be a *primary* cause of MATH-style reasoning failure. |
| 2 | BPE incurs information loss `H(S\|T) > 0` | §2.1, Eq. 1 | None | **Contradicted.** BPE is invertible, so `H(S\|T) = 0`. HMTT's pipeline is the non-invertible one **[measured, §6.4]**. |
| 3 | BPE splits 123456789 into `123\|456\|789` because it sees it "frequently" | §2.1 | [4] | **Wrong mechanism.** The split comes from the pre-tokenization regex `\p{N}{1,3}` (§2), the same regex HMTT says it adopts for prose. |
| 4 | Whole numbers as atomic tokens fix arithmetic | §2.2, §4.1 | [2] | **Contradicted by its own sources.** [2] shows *right-to-left 3-digit chunking* helps **[verified]**. [1] says coarse tokens hide digit-level properties. A number vocabulary is unbounded, so rare numbers get BPE-split anyway **[measured]**. |
| 5 | Table 1 fragmentations | §2.1 | None (no script) | **Unverified.** The GPT-4o row names the wrong encoding. The "HMTT ideal" outputs (whole `\frac{1}{x^2+1}`, whole `for i in range(n):`) contradict HMTT's own atom definitions in §4.2.2. |
| 6 | Parsers give "a more robust guarantee of structural preservation" | §3.1, §4.4 | None | **Contradicted.** Pre-tokens only bound merges; they never force single tokens **[measured, §6.2]**. |
| 7 | Formal units are "overwhelmingly likely" to be single vocabulary entries | §4.4 step 4 | None | **Unsupported.** False for numbers, braced groups and long-tail identifiers. |
| 8 | ∫₀^∞ e^{−x²} dx is mapped to "a single token or a very short sequence" | §4.4 | None | **Contradicted.** The code emits 8 pre-tokens, `\int _ 0 ^ \infty e^{-x^2} d x`, before BPE **[measured]**. |
| 9 | Table 3 and Table 4 results | §6.1–6.2 | Tables | **Not produced by runs** (§3.3). |
| 10 | TFS "is a strong predictor" of reasoning | §6.4 | Figure 2, 4 numbers | **Unsupported.** n = 4, r = −0.945 within baselines, and the figure does not show this data. |
| 11 | TFS measures semantic alignment | §5.3 | Definition | **Flawed.** It is circular when HMTT's parser defines the atoms, and it never penalizes over-merging (§6.8). |
| 12 | Symbolic-Reversal 98.9% because HMTT keeps characters atomic | §6.1 | Table 3 | **Contradicted** by the design (multi-character tokens). |
| 13 | HMTT is publicly released, "open, and reproducible" | §1 contribution 2 | None | **Partly.** Code exists (added later). There is no trained vocabulary, no benchmark, and the numbers cannot be reproduced. |
| 14 | MathCode-Syn was created | §1, App. B | Description | **Not in the repo.** |
| 15 | "Efficiency and Scalability" | §4.1 | None | **Unmeasured.** The code is a single-threaded Python character scanner, and the corpus builder loads all documents into memory (§6.11). |
| 16 | Natural-language fluency is maintained | §4.1 | None | **Unmeasured.** No fertility or compression numbers on prose. |
| 17 | HMTT improves agentic and RL pipelines | §7.2 | None | **Speculative.** |

---

## 5. Paper vs code

File references are to the current working tree.

| Topic | Paper | Code | Where |
|---|---|---|---|
| LaTeX processing | Modified `pylatexenc` parser building a syntax tree | Hand-written character scanner; no tree; `pylatexenc` appears nowhere in the repo | `HMTT/preprocessing/math_tokenizer.py:70-184` |
| Math atoms | Commands, symbols (incl. `\mathbb{R}`), structured identifiers (`x_i`, `\theta^{(t)}`), numbers | Any braced group becomes **one** pre-token (`{x^2+1}`, `{\frac{a}{b}}`). `\mathbb{R}` → `\mathbb`, `{R}`. `\theta^{(t)}` → `\theta`, `^`, `{(t)}`. Only single letters take sub- or superscripts, and the exponent is fused (`x^2` is one pre-token). **[measured]** | `math_tokenizer.py:131-158` |
| Code processing | tree-sitter ASTs (Python, Java, C++, JavaScript) | Stub: `_init_tree_sitter` always sets `tree_sitter_available = False`, so the regex fallback always runs | `HMTT/preprocessing/code_tokenizer.py:61-75, 93-106` |
| Fence language tag | "can inform the subsequent parsing step" | Matched by `[\w]*` and discarded. The code language is fixed when the encoder is built (default `"python"`). | `HMTT/preprocessing/partitioner.py:48`; `HMTT/inference/encoder.py:41,64` |
| Code delimiters | Triple-backtick fences | Also single-backtick inline code | `partitioner.py:49, 94-100` |
| Math delimiters | `$`, `$$`, `\begin{equation}` | Adds `\[…\]`, `align`, `eqnarray`, `gather`, `multline`. Lacks `\(…\)` and starred environments (`align*`, `equation*`). | `partitioner.py:35-45` |
| Delimiters in output | (Unspecified) | **Discarded:** only `match.group(1)` is kept | `partitioner.py:72, 81, 90, 98` |
| NL regex | `GPT4_SPLIT_PATTERN` | Its own pattern: `\p{N}+` (whole numbers), no leading-space attachment. With no `regex` module it silently falls back to an ASCII pattern that **deletes** non-ASCII letters and `_` **[measured]**. | `HMTT/preprocessing/nl_tokenizer.py:23-29, 44-55` |
| Whitespace | Pre-tokens "separated by whitespace" | Math and code scanners skip all whitespace (including Python indentation). The NL filter drops every whitespace token except a single space. Whitespace-only gaps between regions are dropped. | `math_tokenizer.py:89-92`; `code_tokenizer.py:123-126`; `nl_tokenizer.py:74`; `partitioner.py:117,131` |
| Atomicity mechanism | Units are "single, indivisible" super-characters | Only `WhitespaceSplit` bounds merges. Reserved `\frac`/`def` lists go to `initial_alphabet`, where HF keeps **only the first character** of a multi-character string **[verified: HF tokenizers v0.20.3 trainer docs]**, so the reservation is a no-op. | `HMTT/training/vocab_trainer.py:44-59, 115, 118-124, 183-204` |
| Atoms with spaces | Literals are atomic pre-tokens | String literals and comments containing spaces are re-split by `WhitespaceSplit` after `' '.join` | `HMTT/training/corpus_builder.py:119`; `encoder.py:86` |
| Vocabulary size | 256,144; `min_frequency` 2 | Class default 256,000; CLI default 50,000; example script 10,000 | `vocab_trainer.py:63`; `HMTT/cli.py:211`; `HMTT/examples/train_tokenizer.py:45` |
| Byte coverage | (Unspecified) | `BPE(unk_token="<unk>")` with no byte fallback, so unseen characters become `<unk>`, which decode then deletes **[measured]** | `vocab_trainer.py:112` |
| Decoder | Implied lossless | No decoder is set, so decode joins pieces with spaces, including inside words **[measured]**. `HMTTDecoder.decode` does no region reconstruction (its docstring claims "Recombine NL, Math, and Code regions"). | `vocab_trainer.py:111-135`; `HMTT/inference/decoder.py:18-24, 43-61` |
| Training/inference consistency | "mirrors the pre-tokenization pipeline" | The same logic is implemented twice. Both copies are stateful: commands and keywords are "learned" during encoding. | `encoder.py:119-148` vs `corpus_builder.py:46-75`; `math_tokenizer.py:82-83, 108-110`; `code_tokenizer.py:180-181` |
| TFS | `1 − N_frag/N_atomic`, atoms from a ground-truth parser | `1 − (atomic_splits + inappropriate_merges) / len(text)`. Atoms come from regexes. The "preserved" test is a substring search over `''.join(tokens)`, so splits are never detected for concatenative tokenizations **[measured]**. | `HMTT/evaluation/tfs_metric.py:74-99, 101-189` |
| Scale | 2.5 TB, 64 cores, 48 h | Python per-character scanners. `build_corpus_from_files` and `build_corpus_from_jsonl` read every document into a list first. No parallelism. | `corpus_builder.py:143-153, 174-186` |
| Model integration | Llama-3.1-8B-HMTT | None. The LoRA trainer uses DeepSeek-Math's tokenizer. | `src/training/easy_train.py:69-75`; `src/training/train_ananta.py:172-191` |
| Benchmarks | MathCode-Syn, Symbolic-Reversal | Absent | — |
| Code-only components | — | "Dynamic" analyzers (not in the paper). They have **no effect** on math output **[measured]** and make `is_keyword("hello")` true (operator precedence and a `len<=8 and islower` heuristic). | `HMTT/preprocessing/dynamic_analyzer.py:202-217` |
| Code-only components | — | Special tokens `<pad> <s> </s> <unk> <mask>`; BOS/EOS added on encode | `vocab_trainer.py:36-42`; `encoder.py:93-98` |
| Code-only components | — | TFS "inappropriate merges" term | `tfs_metric.py:137-164` |
| Code-only components | — | Whitespace-collapsing `_post_process` (used only by `decode_tokens`) | `decoder.py:101-126` |

**Dependency drift [measured].** `HMTT/requirements.txt` asks for `tokenizers>=0.13.0`, with no upper bound. The repo's `.venv` has `tokenizers` 1.0.0 ("Reworked tokenizers Python bindings … (not for release yet)"), which has no `tokenizers.trainers` module and has moved `encode`/`decode` to `CompiledTokenizer`. As a result:
- `VocabTrainer()` raises the misleading "HuggingFace tokenizers not available", because `vocab_trainer.py:12-20` swallows the real `ModuleNotFoundError`.
- `HMTTEncoder.encode` raises `AttributeError: 'tokenizers.Tokenizer' object has no attribute 'encode'`.
- `HMTTDecoder.decode` fails the same way.

The README's claim that training and encoding/decoding "all run end to end" does not hold in this environment. No test exercises `VocabTrainer`, `HMTTEncoder` or `HMTTDecoder`, so CI cannot notice.

---

## 6. Technical problems in the method and the metric

### 6.1 The information-theoretic argument is vacuous as written

- **For any lossless tokenizer, `H(S|T) = 0`.** S is a deterministic function of T. Byte-level BPE (tiktoken, Llama 3) and SentencePiece with byte fallback are both lossless. Eq. (1) is therefore false for the baselines it targets.
- **The mutual-information term is always zero.** Given S, the tokens of a deterministic tokenizer are constants, so `I(t_i; t_{i+1} | S) = 0` for *every* tokenizer. "Artificially high" mutual information conditional on S is impossible.
- **The quantity that matters is learnability**, not information loss: sample efficiency and the inductive bias of the token units. Better frames:
  - Zouhar et al.'s Rényi efficiency (arXiv:2306.16842);
  - Schmidt et al., who show that fewer tokens is not better per se (arXiv:2402.18376);
  - Zhang et al.'s token awareness [1].
- **The irony:** HMTT, as implemented, is the tokenizer with `H(S|T) > 0` (§6.4).

### 6.2 Pre-tokens bound merges; they do not create atoms

With `WhitespaceSplit`, BPE merges never cross a pre-token boundary. Nothing, however, makes a pre-token become one token. Whether it does depends on frequency:
- frequent atoms (`\frac`) become single tokens;
- rare atoms (`987654321`, `{x^2+1}`, `x_{ij}^{(k)}`, project-specific identifiers) are split by BPE at frequency-driven, structure-blind points, which is exactly the "semantic fragmentation" the paper decries.

Worse, the code turns whole braced groups into one pre-token. `\sqrt{\frac{a}{b}}` → `\sqrt`, `{\frac{a}{b}}` **[measured]**, so the inner `\frac` is no longer protected at all. The guarantee in §4.4 cannot hold with any statistical subword learner. It needs either an explicit closed atom inventory (added tokens) or a different model of segmentation.

### 6.3 Coarser formal tokens work against token awareness, especially for numbers

The paper's own foundation [1] argues that merging properties into "an opaque, multi-character token" makes the model lose awareness of them. [1]'s abstract says atomically aligned formats "unlock strong generalization" **[verified: arXiv:2505.14178]**; there, *atomic* means fine-grained alignment with reasoning steps (digits, characters).

HMTT moves the other way:
- `123456789` becomes one token;
- `x^2` is fused with its exponent;
- `{x^2+1}` becomes one opaque pre-token.

For arithmetic, the evidence favors fine-grained digits with position information:
- right-to-left 3-digit chunking [verified: Singh & Strouse, arXiv:2402.14903];
- digit-position "Abacus" embeddings [verified: McLeish et al., arXiv:2405.17399];
- continuous number encodings for scientific text [verified: xVal, arXiv:2310.02989].

The number set is unbounded, so whole-number tokens mean most numbers are either out of vocabulary (and BPE-split left to right, the worst case per [2]) or occupy rarely trained embedding rows. Under-trained tokens are a known failure mode of large vocabularies [verified: Land & Bartolo, arXiv:2405.05417].

Finally, the paper adopts `GPT4_SPLIT_PATTERN` for prose, and that pattern chunks numbers into 1–3 digits. GSM8K numbers sit in prose, not in `$…$`, so the design cannot explain any GSM8K gain through "number atomicity".

### 6.4 Decoding is not lossless [measured]

Design principle 5 in `HMTT/README.md:225` says "Decoding should perfectly reconstruct the original text". `HMTT/IMPLEMENTATION_SUMMARY.md:162` claims "Lossless reconstruction". Neither holds.

**Collisions: different inputs get identical BPE input, hence identical IDs for *any* vocabulary.** The BPE model sees only `' '.join(pre_tokens)` after `WhitespaceSplit`. I checked both the whitespace-split word lists and the actual IDs.

| Input A | Input B | Identical IDs |
|---|---|---|
| `$x$ costs` | `x costs` | yes |
| `$a$ $b$` | `$a$$b$` | yes |
| `a\nb` | `a b` | yes |
| `` ```python\nprint(1)\n``` `` | `print(1)` | yes |
| `` ```python\nif a:\n    b = 1\nc = 2\n``` `` | same, with `    c = 2` indented (a different program) | yes |
| `café` / `is_prime` / `x = α` (ASCII fallback path) | `caf` / `is prime` / `x = ` | yes |

**Round trips: 0/5 exact.** Measured with `HMTTEncoder.encode` → `HMTTDecoder.decode` and a `VocabTrainer`-shaped `tokenizer.json` (BPE, `WhitespaceSplit`, no decoder, no byte fallback). Merges were learned on the HMTT corpus by a 30-line stdlib BPE, because the installed `tokenizers` has no trainer.

| Input | Decoded |
|---|---|
| `The equation $x^2 + y^2 = r^2$ describes a circle of radius r.` | `The equation x^2 + y^2 = r^2 describes a circle of radius r .` |
| `` Here is the code:\n```python\ndef square(x):\n    return x * x\n```\nIt returns the square. `` | `Here is the code : def square ( x ) : return x * x It returns the square .` |
| `Unseen: ∮ and 😀.` | `n s e e n : and .` |
| `A rare number $987654321$ once.` | `A ra re n umber 5 2 1 o n c e .` |

The third and fourth rows show two effects: `<unk>` is silently deleted, and spaces are inserted *inside* words.

**Loss mechanisms, each with a fix site:**

1. Delimiters (`$`, `$$`, environment names, fences, language tags, backticks) are discarded: `partitioner.py:72-98`.
2. Whitespace-only gaps between regions are dropped: `partitioner.py:117,131`.
3. Newlines, tabs and runs of spaces are dropped in prose (`nl_tokenizer.py:74`). All whitespace, including Python indentation, is dropped in math and code (`math_tokenizer.py:89-92`, `code_tokenizer.py:123-126`).
4. The BPE model has no word-boundary information (`continuing_subword_prefix` and `end_of_word_suffix` unset) and no decoder (`vocab_trainer.py:112-135`). Decoding therefore cannot tell piece boundaries from word boundaries and joins everything with spaces. This was measured on `tokenizers` 1.0.0; the 0.x fallback is also `tokens.join(" ")` **[unverified for 0.x]**.
5. There is no byte fallback, so unseen characters become `<unk>`, and `decode(skip_special_tokens=True)` removes it.
6. When `regex` is absent, the ASCII fallback deletes non-ASCII letters and `_` (`nl_tokenizer.py:23-29, 53-55`). `regex` is only an optional extra (`HMTT/setup.py:22-26`).

**Consequence for a model.** A model trained on HMTT IDs cannot emit:
- a `$…$` delimiter or a code fence (no token stream contains them);
- indented Python;
- an unseen symbol.

Generated code would fail to execute, generated LaTeX would lose its math-mode boundaries, and RLS could not check outputs, since it consumes structured requests (`src/rls/checker.py:95`, `check_request(request: dict)`) that must be parsed from exact text. **Lossless decoding is a prerequisite for every downstream use in Ananta.**

### 6.5 Partitioner errors [measured]

- **Currency is treated as math.** `It costs $5 and $10 today.` yields the math region `5 and `, and the math scanner then splits `and` into variables `a`, `n`, `d`.
- **Independent regex passes miss real regions.** `` Cost `$5` and $x$ here `` yields `[nl 'Cost ', code '$5', nl ' and $x$ here']`. The inline-math pass consumed the `$` of `$5`…, and overlap resolution then discarded that match, so `$x$` is never found (`partitioner.py:68-112`).
- **Fences without a trailing newline are mis-parsed.** For `` Calculate … using ```python sum(range(n+1))``` ``, the block pattern fails and the inline-code pattern matches instead. The code region becomes `python sum(range(n+1))`, with the language tag inside the code, and two stray backticks become a natural-language region on each side. `test_partition_mixed` (`tests/test_hmtt.py:62-72`) passes on this wrong output.
- **Missing delimiters:** no `\(…\)`, no starred environments, and no handling of escaped `\$` or of `%` comments.

### 6.6 Code tokenizer errors [measured]

- **`//` is always a comment.** Python floor division swallows the rest of the line: `q = x // 2  # floor` → `…, 'x', '// 2  # floor'` (`code_tokenizer.py:143`).
- **`#` comments are never detected.** The 2-character slice is compared with `'#'`: `# greet` → `'#', 'greet'` (`code_tokenizer.py:143`).
- **`**` is split into `*`, `*`.** It is missing from the two-character operator list (`code_tokenizer.py:195-197`). `:=` is split as well. The paper's own example, `solve(x**2 - 4)`, is therefore mis-tokenized.
- **Triple-quoted strings become `'""', '"doc"', '""'`**, and string prefixes (`r"…"`, `f"…"`) are not handled.
- **Indentation is lost** (§6.4).

### 6.7 Statefulness and "dynamic learning"

`tokenize(…, learn=True)` is the default and mutates tokenizer state while encoding:
- `math_tokenizer.py:82-83, 108-110` rebuilds a regex for each new command;
- `code_tokenizer.py:180-181` adds learned keywords.

The learned command set never changes math output **[measured: same tokens with and without learning]**, so it is pure cost. In code, learning flips `is_identifier("total")` to `False` after `total = count + value` has been tokenized **[measured]**. `is_keyword("hello")` is `True` because `A and B or C or D` binds as `(A and B) or C or D`, and D (`_looks_like_keyword`) is "short lowercase alphabetic" (`dynamic_analyzer.py:202-217`). The docs headline "No more hardcoding. Ever." (`HMTT/DYNAMIC_TOKENIZATION.md:249`), yet hardcoded lists remain (`vocab_trainer.py:44-59`, `dynamic_analyzer.py:174, 231`, `tfs_metric.py:50`, `decoder.py:215`).

### 6.8 TFS: problems with both definitions

**The paper's definition, `1 − N_frag/N_atomic`:**

1. **It only penalizes splitting**, never over-merging. A tokenizer that emits the whole input as one token scores 1.0. The metric has a degenerate optimum, and Table 1's "ideal" outputs (whole expressions as one token) sit at it.
2. **It is circular.** If HMTT's parser defines the atoms, HMTT scores ≈1 by construction. Baselines are penalized for boundary conventions (leading-space tokens such as `" x"`) rather than for anything about reasoning.
3. **It does not measure what matters for reasoning.** Models handle multi-token words well. What the literature links to reasoning is digit alignment for arithmetic [2], character access for spelling and reversal [1], segmentation *consistency* (the same atom tokenized the same way in every context) and compression (Rényi efficiency, arXiv:2306.16842). Common intrinsic metrics are not reliable predictors of downstream performance [verified: Ali et al., arXiv:2310.08754].

**The code's definition, `1 − (splits + merges) / len(text)` [measured]:**

| Case | Code TFS |
|---|---|
| `123456789` as one token | 1.0 |
| `123456789` as nine digit tokens | 1.0 |
| `$\frac{1}{x^2+1}$` as one token | 1.0 |
| `$\frac{1}{x^2+1}$` as one token per character | 1.0 |

The same single "merge" scores 0.857 in a 7-character text and 0.995 in a 212-character text. Normalizing by character length mixes units and pushes every long text toward 1. The "inappropriate merges" heuristic penalizes legitimate operators (`===`, `**=`, `>>=`) and `hello.`, but not `" hello."`, so any leading-space tokenizer evades it. `token_types` is accepted and ignored (`tfs_metric.py:61`).

### 6.9 The experimental protocol is confounded even if it were run

- **Unequal starting points.** Swapping a pretrained model's tokenizer with random embeddings and then SFT-ing compares *pretrained embeddings* (Native) against *embeddings learned from ~10⁴ SFT examples* (all others). That measures recovery from re-initialization, not tokenizer quality (>50B tokens are needed for tokenizer adaptation [verified: arXiv:2402.01035]).
- **What a fair test needs.** Either train small models from scratch at matched compute and matched *bytes* (not tokens), or transfer every arm's tokenizer with the same principled method, such as zero-shot tokenizer transfer [verified: Minixhofer et al., arXiv:2405.07883].
- **Tokenizer-agnostic language-model metric:** bits per byte, not per-token perplexity.
- **Training on benchmark training splits** invites contamination, and HumanEval has no training split.
- **Statistics:** seeds, confidence intervals and the shot and decoding settings must be reported.
- **Lossy decoding would cap the HMTT arm.** Multi-line Python in HumanEval, MBPP and MathCode-Syn cannot be emitted with indentation (§6.4).

### 6.10 How a model trained with HMTT should be evaluated

1. **Tokenizer-only checks:**
   - exact round trip on a fuzzed corpus;
   - fertility (tokens per byte) per domain;
   - boundary precision, recall and F1 against parser atoms;
   - segmentation consistency;
   - fraction of vocabulary rows that receive fewer than k training occurrences.
2. **Language-model checks:** held-out bits per byte on arXiv LaTeX, Python and prose at matched compute.
3. **Controlled synthetic tasks:**
   - multi-digit addition and multiplication with carries;
   - string reversal and character counting (the Symbolic-Reversal family);
   - LaTeX → Python (MathCode-Syn).
4. **Standard benchmarks:** GSM8K, MATH (or MATH-500), HumanEval and MBPP, with ≥3 seeds and CIs, decoding through the HMTT decoder.
5. **Ananta-specific:** rate of RLS-checkable outputs (decoded text that parses into an RLS request) and RLS verdict accuracy.

### 6.11 Engineering issues

- **Swallowed errors.**
  - `try/except ImportError` blocks hide the real failure (`vocab_trainer.py:12-20`, `encoder.py:10-14`, `decoder.py:9-13`).
  - `nl_tokenizer.py:53-55` silently downgrades to the lossy ASCII path.
  - `build_corpus_from_files` prints and skips unreadable files only when `verbose` is set (`corpus_builder.py:148-151`).
- **Scale.** The paper's 2.5 TB in 48 h on 64 cores is ≈14.5 MB/s sustained through per-character Python scanners. `corpus_builder.py:143-153` loads all files into memory first **[inferred: infeasible with this code]**.
- **Duplicated pipeline:** `encoder.py:119-148` and `corpus_builder.py:46-75`.
- **Misleading offsets.** `encode_with_offsets` returns offsets into the *space-joined pre-tokenized string*, not the input (`encoder.py:192-207`).
- **The top-level README overstates the code.**
  - "Every character in the input is assigned to one of three region types" (`README.md:22`): whitespace-only gaps are dropped.
  - Atomic pre-tokens "that later BPE merges cannot split" (`README.md:26`): merges cannot *cross* them, but BPE still splits rare pre-tokens into several tokens (§6.2).
  - `HMTTDecoder` "applies light regex cleanup" (`README.md:32`): `decode()` applies none; only `decode_tokens()` calls `_post_process`.
- **Tests that cannot fail:**
  - `test_tokenize_variable_subscript` accepts a split or an unsplit `x_i` (`tests/test_hmtt.py:87-93`);
  - `test_compute_tfs_perfect` only checks 0 ≤ score ≤ 1 (`:230-238`);
  - `test_integration` only checks non-emptiness (`:273-290`);
  - `test_partition_mixed` passes on a wrong partition.

  The suite is 23 passed, 2 failed **[measured]**. The two failures are the known `is_keyword` and TFS substring bugs.

---

## 7. Improvements for HMTT v2 (prioritized)

Each item gets a regression test that fails before the change. Several of those inputs are already in §6.

| Pri | Change | Files | Done check |
|---|---|---|---|
| **P0-1** | **Lossless, span-based pipeline.** Pre-tokenizers return `(start, end, kind)` spans over the original string and never delete: delimiters, whitespace, newlines and indentation become spans, with single leading spaces attached to words as in the GPT-4 pattern. Train byte-level BPE (`ByteLevel` pre-tokenizer and decoder, or `byte_fallback=True`) on pre-split words with `is_pretokenized=True`, so decoding is concatenation. Delete `_post_process`. | `partitioner.py:55-148`, `math_tokenizer.py:89-92`, `code_tokenizer.py:123-126`, `nl_tokenizer.py:74`, `encoder.py:83-89, 192-207`, `decoder.py:43-126`, `vocab_trainer.py:111-135` | A property test `decode(encode(s)) == s` over random Unicode and Markdown/LaTeX/Python mixes, plus the six collision rows in §6.4 as regression tests. All fail today. |
| **P0-2** | **One deterministic pipeline object.** Shared by `CorpusBuilder` and `HMTTEncoder`. No `learn=True` side effects. Delete the dynamic analyzers from the encode path (no effect on math output; they corrupt `is_keyword`/`is_identifier`). Use real keyword sources (`keyword.kwlist`, tree-sitter node types). | `corpus_builder.py:46-75`, `encoder.py:119-148`, `math_tokenizer.py:32-68`, `code_tokenizer.py:38-59, 177-181, 240-262`, `dynamic_analyzer.py` | The same output for the same text regardless of call order, and `test_is_keyword` passes by fixing the code. |
| **P0-3** | **Pin and fail loudly.** Pin `tokenizers>=0.20,<1.0` (or port to the 1.x API, which has no trainer). Remove the `ImportError` swallowing. Make `regex` a hard dependency and delete the ASCII fallback. | `HMTT/requirements.txt`, `HMTT/setup.py:19-26`, `vocab_trainer.py:12-20, 77-81`, `encoder.py:10-14`, `decoder.py:9-13`, `nl_tokenizer.py:22-58` | A CI test that runs train → encode → decode on a tiny corpus (no test covers this today). |
| **P0-4** | **Redefine TFS so it can fail.** Gold atom spans come from the parser; token spans come from offsets. Report split rate (atoms crossed by an internal token boundary), over-merge rate (tokens spanning more than one atom), boundary precision/recall/F1, fertility per domain and round-trip exactness. Normalize by atom count, not characters. No substring tests. | `HMTT/evaluation/tfs_metric.py` (rewrite), `tests/test_hmtt.py:227-270` | One-token-per-input and one-token-per-character both score badly; a digit-split number scores below 1. Today all three score 1.0. |
| **P1-5** | **Real LaTeX lexer.** Use `pylatexenc`'s `LatexWalker` (as the paper says) or a KaTeX-compatible lexer. Atoms are control sequences, characters and numbers; braces are their own tokens instead of whole braced groups. Support `\(…\)`, `\[…\]`, starred environments, `\$` and `%`. | `math_tokenizer.py:131-158`, `partitioner.py:35-45` | Regression tests for `\sqrt{\frac{a}{b}}`, `\mathbb{R}`, `\theta^{(t)}` and `\int_0^\infty e^{-x^2}dx` against the target segmentation. |
| **P1-6** | **Real code tokenizer.** Use py-tree-sitter leaf nodes with byte offsets. Keep whitespace and indentation spans. Pick the grammar from the fence info string. | `code_tokenizer.py:61-212`, `partitioner.py:48` | Tests for `x // 2`, `x ** 2`, `# comment`, `"""doc"""`, `f"{x}"`, `:=` and indentation-sensitive pairs. |
| **P1-7** | **Single-pass partitioner.** One left-to-right state machine over NL, inline math, display math, environments, fences and inline code. Handle escapes, capture the info string, and add a currency rule. | `HMTT/preprocessing/partitioner.py` | `` Cost `$5` and $x$ here `` finds math `x`; `It costs $5 and $10 today.` finds no math; fences without a newline parse correctly. |
| **P2-8** | **Choose the number policy by experiment.** One switchable policy shared by NL, math and code (today there are three different regexes: `nl_tokenizer.py:47`, `math_tokenizer.py:124`, `code_tokenizer.py:164-166`). Options: single digits, right-to-left ≤3-digit chunks, or whole numbers. Compare on arithmetic-carry probes with small models; consider Abacus-style position signals on the model side. | the three files above, plus a config | A report with seeds and CIs; the policy is adopted only if it wins. |
| **P2-9** | **Vocabulary construction.** Delete the no-op reserved lists, or turn them into real added tokens only if an experiment shows benefit. Unify the defaults (256,000 / 50,000 / 10,000 / paper 256,144). Sweep the size (e.g. 64k/128k/256k), measuring fertility and under-trained-row rates. Try superword merges for prose (SuperBPE, arXiv:2503.13423). | `vocab_trainer.py:44-63, 183-204`, `cli.py:211`, `examples/train_tokenizer.py:45` | One documented default, justified by a sweep table. |
| **P3-10** | **Integration with the Ananta model.** Do not swap DeepSeek-Math-7B's tokenizer with random embeddings. First measure the new TFS on DeepSeek-Math's *own* tokenizer over arXiv LaTeX and MATH; if it does not fragment what matters, HMTT's value is as a normalizer, not a vocabulary. Otherwise extend the vocabulary with a few hundred atoms using principled initialization (FOCUS-style or zero-shot tokenizer transfer), or run from-scratch small-model ablations. Wrap HMTT as a `PreTrainedTokenizerFast` for the trainer. | `src/training/train_ananta.py:172-191`, `src/training/easy_train.py:65-102`, new adapter in `HMTT/inference/` | Bits-per-byte and benchmark deltas over ≥3 seeds against the unmodified tokenizer at equal compute. |
| **P3-11** | **Build the benchmarks the paper describes.** MathCode-Syn generator: sympy-sampled formulas → LaTeX → reference function → 10 random-input tests with tolerance → 800/100/100 split, with published seeds. Also the Symbolic-Reversal and arithmetic-carry probes. | new `HMTT/benchmarks/` (or `experiments/`) | The generator is deterministic from a seed; reference solutions pass 100% of their tests. |
| **P3-12** | **RLS hookup.** RLS takes structured requests (`src/rls/checker.py:95`). The P1-5 LaTeX parse can emit RLS polynomial terms directly from decoded model output. P0-1 is a hard prerequisite. | `src/rls/checker.py`, new glue module | The decoded output parses into an RLS request, with an end-to-end test on one polynomial identity. |

---

## 8. Cited works: status and follow-up value

**Paper references that resolve to unrelated papers [verified: arXiv abstract pages]:**

| Ref | As cited | What the ID actually is |
|---|---|---|
| [4] | Yuan et al., "How well do LLMs perform in Arithmetic tasks?", arXiv:2309.09362 | Ziaei & Schmidgall, "Language models are susceptible to incorrect patient self-diagnosis in medical applications" |
| [6] | Schmidt et al., "Tokenization Is More Than Compression", arXiv:2402.10437 | Basmajian & Suzzi Valli, "Counting cusp excursions of reciprocal geodesics". The real paper is arXiv:2402.18376. |
| [18] | Zhang et al., "The Curse of CoT…", arXiv:2501.01234 | "Impact of QCD sum rules coupling constants on neutron stars structure" |
| [41] | Zouhar et al., "Tokenizer Choice For LLM Training…", arXiv:2403.15788 | "Time-dependent localized patterns in a predator-prey model". The real paper is Ali et al., arXiv:2310.08754. |
| [42] | "Date Fragments…", arXiv:2505.12345 | "UniEdit: A Unified Knowledge Editing Benchmark for LLMs" |

**Misattributed authors [verified]:**
- [2] "Nogueira et al." is Singh & Strouse (arXiv:2402.14903).
- [5] "Allal et al., *Tokenization is an understudied and often neglected component of modern LLMs*" is Dagan, Synnaeve & Rozière, *Getting the most out of your tokenizer for pre-training and domain adaptation* (arXiv:2402.01035).
- [20] "Zheng et al." is Ballon, Algaba & Ginis (arXiv:2502.15631).
- [22] "Bhatt et al." is Niyogi & Bhattacharya (arXiv:2404.14395).

**Titles changed from the draft's own "Works cited":**
- [17] 2502.03275: draft "Mixing Latent and Text Tokens for Improved Language Model Reasoning"; PDF "Latent Trace Abstractions…".
- [21] 2504.07433: draft "From Token to Line…"; PDF "LSR-MCTS…".
- [34] 2506.15889: draft "Entropy-Driven Pre-Tokenization for Byte-Pair Encoding"; PDF "…for Chinese Byte-Pair Encoding".
- [44] 2502.01184: draft "FragmentNet: Adaptive Graph Fragmentation…"; PDF "…A Graph-to-Sequence Foundation Model…".

**Odd supports:**
- [27] (a vulnerability-prediction paper) is cited for tree-sitter ASTs.
- [29] (the Gemma 3 report) is cited for RL reward models.
- [30] (Hermes 3) is cited for the Llama 3.1 base.
- [37] (an Airbyte blog post) carries the central reframing claim in §1.

Before any resubmission, rebuild the reference list from primary sources.

**Worth reading for v2 (all verified on arXiv unless marked):**

| Work | Why it matters for HMTT v2 |
|---|---|
| Zhang et al. 2025, *Tokenization Constraints in LLMs*, arXiv:2505.14178 (cited correctly as [1]) | Token awareness: atomic, fine-grained alignment helps symbolic procedures. Argues for finer, not coarser, formal tokens. |
| Singh & Strouse 2024, *Tokenization counts*, arXiv:2402.14903 | Right-to-left digit chunking improves frontier-model arithmetic. Input to P2-8. |
| Dagan, Synnaeve & Rozière 2024, arXiv:2402.01035 | Code-tokenizer design. Tokenizer adaptation needs >50B tokens, which rules out the paper's protocol. |
| Minixhofer, Ponti & Vulić 2024, *Zero-Shot Tokenizer Transfer*, arXiv:2405.07883 | A principled way to compare or switch tokenizers on a pretrained model (P3-10). |
| Schmidt et al. 2024, *Tokenization Is More Than Compression*, arXiv:2402.18376 | Fewer tokens is not better per se; pre-tokenization matters. |
| Ali et al. 2023/24, *Tokenizer Choice For LLM Training*, arXiv:2310.08754 | Intrinsic metrics (fertility, parity) do not reliably predict downstream performance. Relevant to P0-4. |
| Zouhar et al. 2023, *Tokenization and the Noiseless Channel*, arXiv:2306.16842 | Rényi efficiency as a principled intrinsic metric (BLEU correlation 0.78). Replaces Eq. (1). |
| McLeish et al. 2024, *Transformers Can Do Arithmetic with the Right Embeddings*, arXiv:2405.17399 | Digit-position embeddings; the alternative to whole-number tokens. |
| Golkar et al. 2023, *xVal*, arXiv:2310.02989 | Continuous number encoding for scientific language models. |
| Land & Bartolo 2024, *Fishing for Magikarp*, arXiv:2405.05417 | Under-trained tokens in large vocabularies; a risk for 256k vocabularies full of rare formal atoms. |
| Liu et al. 2025, *SuperBPE*, arXiv:2503.13423 | Superword tokens improve 8B models at equal compute. Option for the prose stream. |
| Pagnoni et al. 2024, *Byte Latent Transformer*, arXiv:2412.09871 | Tokenizer-free dynamic patching that matches token-based models at scale. The "learnable structural tokenizer" direction of §7.4, already realized. |
| Niyogi & Bhattacharya 2024, *Paramanu-Ganita*, arXiv:2404.14395 | 208M math model with a domain tokenizer; a template for cheap from-scratch ablations. |
| Gao et al. 2020, *The Pile*, arXiv:2101.00027 | 825 GiB total; corrects the corpus description. |
| Tree-sitter, `pylatexenc`, KaTeX lexer | Parsers for P1-5 and P1-6. **[unverified: choose by tests]** |

---

## 9. Draft (.docx) vs PDF: material differences

- **Header.** The draft has placeholder authors and affiliations and is dated "December 2025". The PDF names the author and is dated July 16, 2025. The numbers in Tables 3 and 4 and the TFS values are identical in both.
- **Eq. (1).** The information-theoretic paragraph and Eq. (1) are **absent from the draft**; they were added in the PDF.
- **Figures.** Both figures are text placeholders in the draft. Figure 2's placeholder specifies "four points, one for each tokenizer". The PDF's Figure 2 is an unrelated-looking scatter (§3.3).
- **Metric definitions.** Draft §5.3 defines the metrics precisely: MathCode-Syn is correct iff the function "passes all unit tests", and Pass@1 is "the first generated code solution". The PDF drops these definitions.
- **Ablation wording.** Draft §6.2 says "We trained two additional variants of the HMTT model…". The PDF drops that sentence.
- **Discussion.** The draft has a single "Limitations and Future Work" section, which mentions extending HMTT to SMILES and MusicXML. The PDF adds §7.2 (agentic and RL integration), §7.3 (failure cases and ethics) and §7.4, and drops the SMILES/MusicXML example.
- **References.** The draft's references are a web "Works cited" list: Medium, Hacker News, YouTube, Scribd, a Google search URL, all "accessed on July 16, 2025". The PDF converts these into academic citations, and the conversion introduced the errors listed in §8.
- **Token Awareness date.** The draft attributes Token Awareness to "Zhang et al. (2024)"; the PDF says 2025, which is correct.

---

## Appendix: how the measurements were made

Everything ran from the repo's `.venv` with `PYTHONDONTWRITEBYTECODE=1`. Nothing in the repo was modified, and nothing was installed.

```bash
cd ananta-oss
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider tests/test_hmtt.py -q   # 23 passed, 2 failed
```

The probe scripts are at the paths below. They live in a session scratchpad and may be cleared.
- `<scratch>/hmtt_probe/probe_pretok.py`: pre-tokenizer, partitioner and TFS cases.
- `<scratch>/hmtt_probe/probe_roundtrip.py`: stdlib BPE, a `VocabTrainer`-shaped `tokenizer.json`, collisions, round trips and the Pearson r values.

The collision check needs no trained vocabulary; it reproduces with a few lines:

```python
import sys; sys.path.insert(0, ".")
from HMTT.training.corpus_builder import CorpusBuilder
cb = CorpusBuilder()
bpe_words = lambda s: " ".join(cb.process_document(s)).split()   # exactly what WhitespaceSplit hands to BPE
a = "```python\nif a:\n    b = 1\nc = 2\n```"
b = "```python\nif a:\n    b = 1\n    c = 2\n```"
assert bpe_words(a) == bpe_words(b)   # two different programs -> identical token ids under any vocabulary
```

Paper figures were checked by rendering pages 4, 7, 13 and 14 with `pdftoppm` and extracting the page-14 image with `pdfimages`. Citation checks used arXiv abstract pages, the tiktoken source, Meta's Llama 3.1 model card, the HF tokenizers v0.20.3 trainer docs and minbpe's `regex.py`.
