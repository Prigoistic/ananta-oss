# Errata and correction proposal: "Bridging the Semantic Gap: A Hybrid Math-Text Tokenizer for Enhanced Logical Reasoning in Large Language Models"

| | |
|---|---|
| Paper | `<local papers>/hybrid_tokenizer.pdf`, 20 pp., dated July 16, 2025 |
| Companion docs | Digest `docs/research/papers/hmtt.md` (its `src/ananta/hmtt/` file:line refs predate the lossless rewrite); survey `docs/research/literature/tokenization.md`; design doc `docs/design/2026-12-22-ananta-end-to-end-design.md` §8 |
| Code state compared | `HMTT/` working tree on `codex/rls-exact-checker`, 2026-12-22 (lossless span pipeline + byte-level BPE; `tests/test_hmtt.py` 47 passed). The code has since moved to `src/ananta/hmtt/`, and the paths below follow it |
| Review date | 2026-12-22 |
| Purpose | Every error in paper order, with an independent check, the current literature, ready-to-paste corrected text and a severity. Written for the author as a revision checklist. |

**Tags.** **[verified]** = checked in this review against a primary source (arXiv listing/abstract or HTML full text, official model card, official dataset split listing, library source) or re-measured with the repo's `.venv` Python. **[inferred]** = my reasoning from verified facts, or a fact I could not open a primary source for. Every **[verified]** tag names its source.

**Categories.** `MATH` math error · `FACT` impossible or false setup fact · `INCON` internal inconsistency · `UNSUP` unsupported result · `CITE` citation error.

**Severity.** **S1 critical**: invalidates a headline claim or result. **S2 major**: a wrong statement a reviewer would reject the paper for, but local. **S3 minor**: wrong but does not change conclusions. **S4 editorial**.

## 0. Verdict in five lines

1. The idea (route LaTeX, code and prose to structure-aware pre-tokenizers, then train one BPE vocabulary) is a legitimate, testable hypothesis. The paper does not test it: Tables 3–4, the TFS values, Figure 2 and the Pearson-style claim have no runs behind them (Appendices C and D are placeholders, Figure 2 plots other data), and several reported numbers are not reachable on the stated test sets (E-38). **[verified]**
2. The theory section's central equation is wrong: every tokenizer it criticizes is invertible, so `H(S|T) = 0` for them; the paper's own whitespace-join step (§4.2.4) is what would make `H(S|T) > 0` (E-06, E-25). **[verified]**
3. Table 1 and the worked tokenizations in §2 do not match what the named tokenizers produce (E-10–E-12, E-14, E-16). **[verified: re-measured]**
4. The literature published since mid-2024 mostly points the *other* way on numbers (finer digits help small/from-scratch models) and says gains from tokenizer swaps on a pretrained model need tens of billions of tokens or a transfer method, not ~16k SFT examples (E-15, E-32). **[verified]**
5. Of 44 references, 5 arXiv IDs resolve to unrelated papers, 4 more name the wrong authors, 10 have wrong titles or omit known authors, 4 do not support the sentence citing them and 2 cannot be resolved (E-55). **[verified]**

## 1. Method of this review

- Paper text: `pdftotext -layout` plus page renders of pp. 7 and 14 (`pdftoppm`). Underscores lost by `pdftotext` were restored from the renders.
- Facts: arXiv API/abstract and HTML pages; Meta's `llama-models/models/llama3_1/MODEL_CARD.md`; `openai/tiktoken` `tiktoken/model.py`; Hugging Face `datasets-server` split sizes for `openai/openai_humaneval`, `google-research-datasets/mbpp`, `openai/gsm8k`, `EleutherAI/hendrycks_math`; `EleutherAI/proof-pile-2` dataset card; `karpathy/minbpe` `minbpe/regex.py`.
- Re-measurement: repo `.venv` (Python 3.12, `tokenizers` 0.23.3). Real tokenizer files: `Xenova/gpt-4` (`cl100k_base`), `Xenova/gpt-4o` (`o200k_base`), `NousResearch/Meta-Llama-3.1-8B-Instruct` (an ungated mirror of Llama 3.1's tokenizer; vocab 128,256), `unsloth/gemma-3-1b-it` (Gemma 3 tokenizer, which the Gemma 3 report says is Gemini 2.0's; vocab 262,145). Scripts: `<scratch>/scripts/{table1,pieces,numbers}.py` (scratchpad; may be cleared — the outputs needed are quoted below).
- Nothing in the repo was modified except this file. No web search was made for the author.

### 1.1 Re-measured tokenizations used throughout [verified: `scripts/table1.py`]

All four tokenizers round-trip every probe exactly (`decode(encode(s)) == s` → `True` for 44/44 probe × tokenizer pairs).

| Input | Llama 3.1 (= `cl100k_base` = `o200k_base` on every probe) | Gemma 3 / Gemini 2.0 SentencePiece |
|---|---|---|
| `\frac{1}{x^2+1}` | `\` `frac` `{` `1` `}{` `x` `^` `2` `+` `1` `}` (11) | same (11) |
| `123456789` | `123` `456` `789` (3) | `1` … `9` (9 single digits) |
| `for i in range(n):` | `for` ` i` ` in` ` range` `(n` `):` (6) | `for` ` i` ` in` ` range` `(` `n` `):` (7) |
| `is_prime(num)` | `is` `_prime` `(num` `)` (4) | `is` `_` `prime` `(` `num` `)` (6) |
| `num_iterations` | `num` `_iterations` (2) | `num` `_` `iterations` (3) |
| `1000` | `100` `0` (2) | `1` `0` `0` `0` (4) |
| `x = 1.235` | `x` ` =` ` ` `1` `.` `235` (6) | `x` ` =` ` ` `1` `.` `2` `3` `5` (8) |
| `log_2(x) + log_2(x-2) = 3` | `log` `_` `2` `(x` `)` ` +` ` log` `_` `2` `(x` `-` `2` `)` ` =` ` ` `3` (16) | 18, `(` and `x` separate |
| `\int_0^\infty e^{-x^2} dx` | `\` `int` `_` `0` `^\` `in` `fty` ` e` `^{-` `x` `^` `2` `}` ` dx` (14) | 13 (`\infty` → `infty`) |
| `solve(x**2 - 4)` | `solve` `(x` `**` `2` ` -` ` ` `4` `)` (8) | 9 |

### 1.2 Current HMTT pre-tokenization of the same inputs [verified: `scripts/pieces.py`, current working tree]

Pieces bound BPE merges, so the piece count is a lower bound on HMTT's token count under any vocabulary.

| Input | HMTT pieces (kind: text) |
|---|---|
| `$\frac{1}{x^2+1}$` | delim `$` · `\frac` · `{1}` · `{x^2+1}` · delim `$` |
| `$123456789$` | `$` · `123456789` · `$` |
| `Pay 123456789 now` | `Pay` · ` 123456789` · ` now` (prose regex keeps whole numbers) |
| `$\int_0^\infty e^{-x^2} dx$` | `$` · `\int` `_` `0` `^` `\infty` ` ` `e^{-x^2}` ` ` `d` `x` · `$` (10 math pieces) |
| `$\log_2(x) + \log_2(x-2) = 3$` | 21 math pieces: `\log` `_` `2` `(` `x` `)` ` ` `+` … |
| `solve(x**2 - 4)` (fenced) | `solve` `(` `x` `*` `*` `2` ` ` `-` ` ` `4` `)` (`**` split) |
| `$\sqrt{\frac{a}{b}}$` | `\sqrt` · `{\frac{a}{b}}` (inner `\frac` not an atom) |
| `It costs $5 and $10 today.` | `$5 and $` read as math; `and` → `a` `n` `d` |

These rows were measured on the lossless pipeline of PR #3. PR #6 fixes the `**` and `$5 and $10` rows: `**` is one piece and the currency sentence is prose.

---

## 2. Errata in paper order

Format per entry: **location** · quoted original · category · severity · verification · literature · corrected text.

### Abstract and §1 Introduction

#### E-01 · Abstract · "improving accuracy on the MATH benchmark by over 12 percentage points"
- **Category** `MATH`/`INCON` · **Severity** S3 (the number itself is withdrawn under E-38).
- **Verification [verified: arithmetic on Table 3]** 47.8 − 36.1 (best baseline, "Gemini") = **11.7**; 47.8 − 35.2 (Native) = 12.6. "Over 12" holds only against the second-best baseline.
- **Corrected text** — see the replacement abstract in §5 of this document. If any number stays, write "by 11.7 points over the strongest baseline".

#### E-02 · Abstract, §1 contribution 4, §8 · "consistently and significantly outperforms all baselines"; "Extensive empirical validation demonstrating …"
- **Category** `UNSUP` · **Severity** S1.
- **Verification [verified: PDF pp. 19–20]** No seeds, variances, confidence intervals or significance tests are reported. Appendix C, which was to hold "mean performance and standard deviation over multiple runs to ensure statistical significance", reads "This section would contain …". "Significantly" therefore has no statistical basis, and E-38 shows the table values were not produced by runs.
- **Corrected text (contribution 4)** "4. A pre-registered experimental protocol, at small scale, for testing whether structure-aware pre-tokenization improves math and code modelling at matched bytes and compute (Section 5). Results are reported only where runs exist."

#### E-03 · §1 · "The contributions of this work are fourfold:" followed by five items
- **Category** `INCON` · **Severity** S4. **[verified: p. 2]**
- **Corrected text** "The contributions of this work are:" (and renumber after E-02 and E-04 are applied).

#### E-04 · §1 contribution 2 · "The design, implementation, and public release of the Hybrid Math-Text Tokenizer (HMTT), a novel, open, and reproducible tokenizer"
- **Category** `FACT` · **Severity** S2.
- **Verification [verified: `git log -- HMTT`]** The first HMTT commit in the repository is `1a165da`, 2025-11-23, four months after the paper's date. No trained vocabulary, MathCode-Syn data or Symbolic-Reversal data exists in the repository today. The released code is a pre-tokenizer whose components differ from §4 (see §4 of this document).
- **Corrected text** "2. The design of HMTT and an open-source implementation of its lossless pre-tokenization pipeline and byte-level BPE trainer (repository link), with property tests for exact round-trip decoding."

#### E-05 · §1 last paragraph · "about representing reasoning problems faithfully to the model in the first place [37]"
- **Category** `CITE` · **Severity** S3. [37] is an Airbyte company blog post ("LLM Tokenization: Everything You Need to Know"). It carries the paper's central reframing and is also cited in §7.1 for the capacity argument. **[verified: reference list p. 19]**
- **Corrected text** Drop [37]; cite Zhang et al. 2025 [1] (token awareness, arXiv:2505.14178) and Singh & Strouse 2024 (arXiv:2402.14903), which make the representational argument with experiments.

### §2.1 Information obfuscation in subword tokenizers

#### E-06 · §2.1, Eq. (1) · "a standard BPE tokenizer creates a sequence where the mutual information I(t_i; t_{i+1}|S) is artificially high … increasing the entropy of the reasoning chain, H(Y|T) … 𝓛_frag = H(S|T) > 0 … where a perfect tokenizer would yield H(S|T) = 0"
- **Category** `MATH` · **Severity** S1 (it is the paper's only formal argument).
- **Verification**
  1. *Invertibility.* Byte-level BPE (GPT-2 lineage: `cl100k_base`, `o200k_base`, Llama 3) and SentencePiece with byte fallback are lossless: S = decode(T). Then H(S|T) = 0 exactly. **[verified: all 4 baseline tokenizers round-trip all 11 probes, §1.1]**
  2. *Mutual-information term.* For any deterministic tokenizer, T = f(S); conditioned on S every t_i is a constant, so I(t_i; t_{i+1} | S) = 0 for every tokenizer, BPE or HMTT. It cannot be "artificially high". **[verified: definition]**
  3. *Answer entropy.* If T ↔ S is a bijection, H(Y|T) = H(Y|S) for every target Y (conditioning on equivalent variables). Swapping one lossless tokenizer for another cannot change H(Y|T). What changes is how hard p(Y|T) is to *learn* from finite data with a given architecture. **[verified: derivation]**
  4. *The paper's own pipeline is the lossy one.* §4.2.4 joins pre-tokens "separated by whitespace", which makes an inserted space indistinguishable from a real one; the pre-rewrite code also discarded delimiters and indentation and had 0/5 round trips and distinct inputs mapping to identical IDs (digest §6.4). So under the paper's design as written, HMTT is the tokenizer with H(S|T) > 0. **[verified: digest measurements; current code fixed this, §4 of this document]**
- **Literature.** Tokenization effects are about learnability and inductive bias, not information loss: Zouhar et al. 2023 (Rényi efficiency, arXiv:2306.16842) [verified]; Schmidt et al. 2024, fewer tokens is not better per se (arXiv:2402.18376) [verified]; Rajaraman, Jiao & Ramchandran 2024, transformers on Markov data need tokenization to reach near-optimal loss, an inductive-bias, not information, argument (arXiv:2404.08335) [verified: listing; that its NeurIPS 2024 title is the paper's [35] is inferred]; Geh et al. 2024: non-canonical tokenizations carry signal (arXiv:2408.08541) [verified].
- **Corrected text (replace the paragraph from "From an information-theoretic perspective" through Eq. (1)):**
  > Standard byte-level BPE is invertible: the original string S is recoverable from its tokens T, so H(S|T) = 0 and no information is lost at the input layer. The cost of a tokenizer is instead one of *learnability*. A tokenizer fixes which units the model must learn to compose: when the boundaries of a formal unit (a digit's place, an operator, an identifier) fall inside or across tokens, the model must learn the mapping from token sequences to those units from data, and how much data that takes depends on the tokenizer's inductive bias [1, 6, 35]. We therefore measure tokenizers by (i) exact round-trip, which must hold, (ii) bits per byte of a model trained at fixed compute, and (iii) boundary agreement with parser-defined units (Section 5.3). Our hypothesis is that aligning token boundaries with formal units reduces the data needed to reach a given accuracy; it is a claim about sample efficiency, not about information loss.

#### E-07 · §2.1 · "Byte-Pair Encoding (BPE) and its variants like WordPiece, are statistical in nature [7, ?, ?]"
- **Category** `CITE` · **Severity** S4. Two unresolved BibTeX keys. **[verified: p. 3]**
- **Corrected text** "[7, Schuster & Nakajima 2012 (WordPiece), Kudo 2018 (unigram LM)]" — or drop the two `?`.

#### E-08 · §2.1 · "BPE, for instance, begins with a vocabulary of individual bytes … [10]"
- **Category** `FACT`/`CITE` · **Severity** S4. Sennrich et al. [7] start from characters; starting from the 256 bytes is the byte-level variant introduced with GPT-2 and used by minbpe [10]. **[verified: arXiv:1508.07909 abstract describes character-sequence merges]**
- **Corrected text** "Byte-level BPE, the variant used by GPT-2 and its successors, begins with the 256 byte values and iteratively merges the most frequent adjacent pair [7, 10]."

#### E-09 · §2.1 · "If a property essential for a task … is obscured by being merged into an opaque, multi-character token, the model loses awareness of that property [1]."
- **Category** `INCON` · **Severity** S2.
- **Verification** The quoted sentence is a fair summary of [1] **[verified: arXiv:2505.14178 abstract: BPE impedes symbolic computation "by merging or obscuring atomic reasoning units"; "atomically-aligned formats unlock strong generalization"]**. [1]'s "atomic" alignment means *finer* units (characters, digits); its experiments vary input formatting for API models (GPT-4o-mini, Claude 3.5 Sonnet, Qwen Turbo, o1) **[verified: arXiv HTML §6.1]**. HMTT's design goes the other way: whole numbers (`123456789`, ` 123456789` in prose), fused exponents (`e^{-x^2}`) and whole braced groups (`{x^2+1}`, `{\frac{a}{b}}`) become single pre-tokens (§1.2). By the paper's own foundation, HMTT should *reduce* token awareness for digits and sub-expressions.
- **Corrected text (append after the sentence):** "Token awareness argues for token boundaries that expose the units a procedure operates on. For arithmetic this means digits; for symbolic manipulation, individual operators and symbols. HMTT therefore aims to align boundaries with formal units, not to fuse formal units into larger tokens."

#### E-10 · §2.1 · "a standard BPE tokenizer might see the number 123456789 frequently enough in its training data to split it into tokens like ['123', '456', '789'] [4]"
- **Category** `FACT` (wrong mechanism) + `CITE` · **Severity** S2.
- **Verification** The output is right for GPT-4-family and Llama 3 tokenizers (§1.1), but frequency has nothing to do with it: the pre-tokenization regex `\p{N}{1,3}` cuts every digit run into ≤3-digit chunks before BPE runs **[verified: `minbpe/regex.py` line 19, `GPT4_SPLIT_PATTERN`]**. It is the same regex the paper adopts for prose in §4.2.3 (see E-23). The Gemini-family SentencePiece tokenizer splits every digit (`1`…`9`) **[verified: §1.1; Gemma 3 report: "split digits"]**. [4] arXiv:2309.09362 is "Language models are susceptible to incorrect patient self-diagnosis in medical applications" (Ziaei & Schmidgall) **[verified: arXiv]**.
- **Corrected text** "GPT-4-family and Llama 3 tokenizers split every digit run into chunks of at most three digits during pre-tokenization, left to right, so `123456789` becomes `123 | 456 | 789` regardless of how often it occurs [2, 10]. Gemini-family tokenizers instead split numbers into single digits [Gemma 3 report]. Left-to-right chunking misaligns chunk boundaries with place value: `1234` becomes `123 | 4`, while `234` is a single token [2]."

#### E-11 · §2.1 · "a variable num_iterations might be fragmented into ['num', '_', 'iter', 'ations']"
- **Category** `FACT` · **Severity** S3.
- **Verification [verified: §1.1]** Llama 3.1, `cl100k_base`, `o200k_base`: `num | _iterations`; Gemma 3: `num | _ | iterations`. No tested tokenizer splits `iterations`.
- **Corrected text** "…a variable such as `num_iterations` is split into `num | _iterations` by the Llama 3 tokenizer, so the identifier and its morphemes `num`, `iterations` are not each represented by a single token." (or replace with a measured example of a rarer identifier and state the tokenizer and version).

#### E-12 · §2.1 · Table 1 "Examples of Semantic Fragmentation by Standard Tokenizers"
- **Category** `FACT` + `INCON` · **Severity** S2.
- **Verification [verified: §1.1, measured]**

  | Row | Paper | Measured |
  |---|---|---|
  | `\frac{1}{x^2+1}`, Llama 3 | `'\\','fr','ac','{',…` | `\` `frac` `{` `1` `}{` … — `frac` is **one** token |
  | `123456789`, "GPT-4o (cl100k base)" | `123 456 789` | Correct output, wrong encoding name: GPT-4o uses `o200k_base` (see E-33) |
  | `for i in range(n):`, Gemini | `' for'` (leading space) … `'('`,`'n'`,`'):'` | `for` (no leading space at string start) … `(` `n` `):` — otherwise matches Gemma 3 |
  | `is_prime(num)`, Llama 3 | `is` `_` `prime` `(` `num` `)` | Llama 3: `is` `_prime` `(num` `)`. The paper's row is what the **Gemma/Gemini** tokenizer produces |

  The "HMTT Ideal Output" column contradicts HMTT's own §4.2.2: `\frac{1}{x^2+1}` as one token and `for i in range(n):` as one token would require whole expressions and whole statements as atoms, whereas §4.2.2 lists commands, symbols, identifiers, numbers, keywords and operators as the atoms. The current code produces `\frac | {1} | {x^2+1}` and `for | ␠ | i | ␠ | in | …` (§1.2). Under the paper's own TFS, a one-token-per-expression output scores a perfect 1.0, which is the metric's degenerate optimum (E-37).
- **Corrected text** Replace Table 1 with a generated table: name tokenizer files and versions, show measured pieces with explicit spaces (`␠`), and in the HMTT column show the *intended* boundary set, e.g. `\frac | { | 1 | } | { | x | ^ | 2 | + | 1 | }`, `for | ␠i | ␠in | ␠range | ( | n | ) | :`, `is_prime | ( | num | )`, `1 | 2 | … | 9` (under the digit policy, E-15). Caption: "Token boundaries produced by four public tokenizers (files and versions in Appendix A), and the boundaries HMTT's pre-tokenizer enforces. All four baseline tokenizers decode exactly to the input."

### §2.2 The arithmetic anomaly

#### E-13 · §2.2 · "As demonstrated by Nogueira et al. (2024), most arithmetic operations … are executed right-to-left … [2]" and "reversing the order of digits in a number before feeding it to the model … [2]"
- **Category** `CITE` · **Severity** S2.
- **Verification [verified: arXiv:2402.14903]** [2] is by **Singh & Strouse**. It compares left-to-right and right-to-left *3-digit chunking* in GPT-3.5/4, enforcing R2L with commas at inference, and finds R2L "leads to largely improved performance". It also finds that "the model is able to convert between tokenizations easily", so CoT-style approaches recover performance, and that "the gap between tokenization directions decreases when models are scaled". It does not study digit reversal. Digit reversal comes from Lee et al. 2023 (arXiv:2307.03381) and Zhang-Li et al. 2024, "Reverse That Number!" (arXiv:2403.05845) **[verified: arXiv]**. [2] also notes that LLaMA (1/2) and PaLM use single-digit tokenization.
- **Corrected text**
  > Singh and Strouse [2] show that GPT-3.5 and GPT-4, whose tokenizers chunk numbers into 1–3 digits from the left, do markedly better on addition when the chunks are aligned from the right (enforced by inserting commas), and that errors under left-to-right chunking follow stereotyped patterns. The gap shrinks as models scale, and models can convert between chunkings when asked to. Emitting digits least-significant first also helps small models learn arithmetic [Lee et al. 2023; Zhang-Li et al. 2024].

#### E-14 · §2.2 · "When a number like 1000 is split into tokens such as 10 and 00 … [4]"
- **Category** `FACT` + `CITE` · **Severity** S3.
- **Verification [verified: §1.1]** Llama 3.1, `cl100k_base`, `o200k_base`: `100 | 0`. Gemma 3: `1 | 0 | 0 | 0`. [4] is the wrong arXiv ID (E-10).
- **Corrected text** "When `1000` is split left to right into `100 | 0` (Llama 3, GPT-4o), the final digit is separated from its place-value group, while `100` and `1000` share no token boundary structure [2]."

#### E-15 · §2.2 + §4.1 principle 1 · "By failing to treat numbers as atomic units with inherent place-value structure, standard tokenizers set the model up for failure" / "a multi-digit number … can be represented by a single, indivisible token"
- **Category** `UNSUP` (contradicted by the literature) · **Severity** S2.
- **Verification and literature**
  - From-scratch training: base-10 (single-digit) tokenization "is consistently more data-efficient than a base 10² or 10³ system across training data scale, model sizes", while fine-tuning performance is very similar **[verified: Zhou et al., arXiv:2409.17391]**. Whole-number tokens are base 10^∞: an open, unbounded vocabulary where most numbers are rare.
  - Position signals, not fused tokens, deliver length generalization: Abacus embeddings (arXiv:2405.17399), position coupling (arXiv:2405.20671) **[verified]**; fragile across seeds (arXiv:2402.09371) **[verified]**.
  - Even pretrained models handle character-level input: character-level segmentation improves string manipulation and code understanding by up to +14%, and right-aligned digit grouping improves large-number arithmetic by +33% **[verified: Zheng et al., arXiv:2506.19004]**.
  - Single-token continuous encodings (xVal, arXiv:2310.02989 **[verified]**) do help numerically dense scientific data, but they give up exact surface form and are a separate design, not "atomic BPE tokens".
  - The paper's own "Gemini" arm already splits every digit (§1.1), so the baseline family closest to digit-level tokenization exists in Table 3.
- **Corrected text (§2.2 last two sentences)**
  > The evidence favours exposing digits, not fusing them: single-digit tokens are more data-efficient than 1–3-digit chunks when training from scratch [Zhou et al. 2024], and place-value information is best supplied by position signals aligned to digit significance [McLeish et al. 2024; Cho et al. 2024]. HMTT therefore tokenizes numbers as single digits in every region and leaves place value to the model, and treats the number policy as an experimental variable (Section 5).

  **§4.1 principle 1** — replace "(e.g., a LaTeX command, a function name in code, a multi-digit number) can be represented by a single, indivisible token" with "(e.g., a LaTeX command, an identifier, an operator) is never split by a token boundary, and token boundaries fall on unit boundaries; numbers are split into digits".

### §2.3 Degradation of Chain-of-Thought fidelity

#### E-16 · §2.3 · "if a step in a proof concludes that x = 1.235, but this is tokenized into a disjointed sequence like ['x', '=', '1', '.', '23', '5']"
- **Category** `FACT` · **Severity** S3.
- **Verification [verified: §1.1]** Llama 3.1/OpenAI: `x | ␠= | ␠ | 1 | . | 235`; Gemma 3: `x | ␠= | ␠ | 1 | . | 2 | 3 | 5`. No tokenizer tested produces `23 | 5`; with `\p{N}{1,3}` the fractional part is chunked from the left, so `235` is whole.
- **Corrected text** Use a measured case and name the tokenizer, e.g. "`x = 1.2345` becomes `… 1 | . | 234 | 5` under the Llama 3 tokenizer" (re-measure before printing), or drop the example.

#### E-17 · §2.3 · "This hierarchical cascade of errors explains why simply prompting for longer reasoning chains or allocating more 'reasoning tokens' … can fail to improve accuracy, and may even be detrimental [1]" (with [18], [19], [20])
- **Category** `UNSUP` + `CITE` · **Severity** S3.
- **Verification** Ballon, Algaba & Ginis ([20], listed as "Zheng, T., et al.") find that accuracy declines as reasoning chains grow, "even when controlling for difficulty", and that the decline is smaller for more proficient models **[verified: arXiv:2502.15631]**. They do not study tokenization; the "explains why" link is the paper's conjecture. [18] arXiv:2501.01234 is "Impact of QCD sum rules coupling constants on neutron stars structure" **[verified: arXiv]**.
- **Corrected text** "We conjecture that token-level misalignment contributes to such failures; longer reasoning chains are known to correlate with lower accuracy even at fixed difficulty [20], but whether tokenization contributes to this has not been tested."

### §3 Related work

#### E-18 · §3.1 · "Allal et al. (2024) conducted extensive experiments training BPE tokenizers on code-heavy corpora [5]" and reference [5] "Allal, L. B., et al. (2024). Tokenization is an understudied and often neglected component of modern LLMs."
- **Category** `CITE` · **Severity** S2 (and the cited work rules out the paper's protocol, E-32).
- **Verification [verified: arXiv:2402.01035]** Authors are **Gautier Dagan, Gabriel Synnaeve, Baptiste Rozière**; title "Getting the most out of your tokenizer for pre-training and domain adaptation". The reference's "title" is the abstract's first sentence. (L. B. Allal is an author of The Stack v2/StarCoder 2, arXiv:2402.19173 **[verified]**.) The abstract's key finding for this paper: "when fine-tuning on more than 50 billion tokens, we can specialize the tokenizer of a pre-trained LLM to obtain large gains in generation speed and effective context size".
- **Corrected text** "Dagan et al. (2024) [5] show that tokenizer size, pre-tokenization regex and training data significantly affect generation speed, effective context and HumanEval/MBPP performance of code models, and that a pre-trained model's tokenizer can be profitably replaced only when fine-tuning on more than 50 billion tokens."

#### E-19 · §3.1 · "The 'Paramanu-Ganita' project (2025) … Despite its small size, this model outperformed much larger general-purpose models on benchmarks like GSM8K and MATH. This result strongly suggests that a high-fidelity tokenization scheme … can be more impactful than simply scaling model size."
- **Category** `CITE` + `UNSUP` · **Severity** S2.
- **Verification [verified: arXiv:2404.14395]** Authors **Niyogi & Bhattacharya**, 2024 (not "Bhatt et al., 2025"). The 208M model was pretrained from scratch on 31.5B tokens of a curated math corpus, with a math-and-code BPE tokenizer, *then* CoT-instruction-tuned on MetaMathQA. The abstract reports gains on GSM8K (≈30 points over generalist 7B LLMs) and 6–8 points on MATH. There is no tokenizer ablation, so the result cannot isolate tokenization from domain pretraining and MetaMathQA fine-tuning.
- **Corrected text** "Niyogi and Bhattacharya (2024) [22] pretrain a 208M-parameter model from scratch on 31.5B tokens of mathematical text with a math- and code-specialised BPE tokenizer and report GSM8K and MATH accuracy above several 7B general-purpose models after CoT instruction tuning. Because the tokenizer, the pretraining corpus and the fine-tuning data change together, the contribution of the tokenizer alone is not identified."

#### E-20 · §3.1 · "This provides a more robust guarantee of structural preservation, moving beyond statistical likelihood to syntactic correctness."
- **Category** `INCON` · **Severity** S2.
- **Verification** Pre-tokens only *bound* BPE merges (merges never cross a pre-token boundary); whether a pre-token becomes one token is still decided by merge frequency (see E-29). The guarantee that holds is one-directional: **no token straddles a parser unit boundary**. That is a real, checkable property **[verified: current code trains BPE per piece, `src/ananta/hmtt/training/vocab_trainer.py`, so it holds by construction]**.
- **Corrected text** "This guarantees that no token crosses a boundary between parser-defined units. Whether each unit becomes a single token still depends on BPE merge statistics."

#### E-21 · §3.2 · "HMTT could significantly improve the sample efficiency and final performance of tool-augmented models" (and "[2, 23]" for ToRA's bypassing arithmetic)
- **Category** `UNSUP` (speculation stated as likely) + `CITE` · **Severity** S4.
- **Verification** ToRA [23] is correctly described (ICLR 2024; tool-integrated trajectories; ToRA-7B 44.6% on MATH) **[verified: arXiv:2309.17452]**. [2] does not discuss tool use.
- **Corrected text** "…HMTT may improve the sample efficiency of tool-augmented models; we leave this untested." Drop [2] from that sentence.

#### E-22 · §3.3 · reference metadata for [17], [24]
- **Category** `CITE` · **Severity** S4.
- **Verification [verified: arXiv]** [17] 2502.03275 is "Token Assorted: Mixing Latent and Text Tokens for Improved Language Model Reasoning", Su et al. (not "Anonymous", not "Latent Trace Abstractions"). [24] 2502.12448 is "From Principles to Applications: A Comprehensive Survey of Discrete Tokenizers in Generation, Comprehension, Recommendation, and Information Retrieval", Jia et al. [25] (Liu et al., WebConf 2024, arXiv:2403.08206) and [26] (Wu et al., SeTok, ICLR 2025, arXiv:2406.05127) are correct. Content descriptions in §3.3 are fair.
- **Corrected text** See the reference table (E-55).

### §4 HMTT: design, corpus, encoding

#### E-23 · §4.2.3 vs §4.1 principle 1 · "we adopt the GPT4_SPLIT_PATTERN [10, 11]. This pattern has been shown to be highly effective at … isolating numbers"
- **Category** `INCON` · **Severity** S2.
- **Verification [verified: `minbpe/regex.py`]** The pattern contains `\p{N}{1,3}`: it splits every digit run into ≤3-digit chunks, left to right — the fragmentation Table 1 attributes to GPT-4o and §2.2 blames for arithmetic errors. Numbers in GSM8K problems are in prose, not in `$…$`, so under the paper's own design they go through this regex and get exactly the baseline's treatment. The design therefore cannot explain a GSM8K gain via number atomicity. (The current code no longer uses this pattern; see §4 of this document.)
- **Corrected text** "Prose is split with a GPT-style regex (leading space attached to the following word). Digit runs are split by the shared number policy of Section 4.5 in every region, so a number is tokenized the same way in prose, math and code."

#### E-24 · §4.2.2 · "The parser generates an Abstract Syntax Tree (AST) for the code block [27]"; "we utilize a modified subset of the pylatexenc library"
- **Category** `CITE` (+ code mismatch, §4 of this document) · **Severity** S3.
- **Verification** [27] is "Vulnerability Prediction From Source Code Using Machine Learning" (IEEE Access), which is not a source for tree-sitter **[verified: reference list]**. Neither `pylatexenc` nor tree-sitter is used by the code (`grep -r pylatexenc` and `tree_sitter` return nothing in `src/ananta/hmtt/`) **[verified: current tree]**.
- **Corrected text** Cite tree-sitter directly (Brunsfeld et al., tree-sitter, GitHub, with version) and `pylatexenc` (Faist, with version) — and only if they are used; otherwise describe the implemented lexers (§4 of this document).

#### E-25 · §4.2.4 · "These strings are separated by whitespace, creating a unified stream of pre-tokens ready for BPE vocabulary training."
- **Category** `MATH` (makes the tokenizer non-invertible) + `INCON` with §2.1 · **Severity** S2.
- **Verification** If pre-tokens are joined with spaces and BPE is trained after whitespace splitting, the inserted separators cannot be distinguished from spaces in the text, and spaces inside atoms (string literals, comments) are re-split. Distinct inputs then share token sequences: the pre-rewrite implementation mapped `$x$ costs` and `x costs`, or two Python programs differing only in indentation, to identical IDs **[verified: digest §6.4 measurements]**. This is the H(S|T) > 0 that Eq. (1) attributes to BPE.
- **Corrected text**
  > Pre-tokenization produces a list of pieces that tile the input exactly: concatenating the pieces reproduces the original string, including delimiters, whitespace and indentation. Each piece is passed to byte-level BPE as a separate word, so merges never cross a piece boundary, and decoding is concatenation of token bytes: decode(encode(s)) = s for every string s.

#### E-26 · §4.3 · "General Text (40%): A 1-terabyte subset of The Pile"
- **Category** `FACT` (impossible) · **Severity** S2.
- **Verification [verified: arXiv:2101.00027 abstract]** The Pile is "an 825 GiB English text corpus" (≈ 886 GB, 0.89 TB). A 1 TB subset cannot exist.
- **Corrected text** State what was actually used, e.g. "General text: N GB sampled from <named corpus and version> (sampling procedure in Appendix A)". For a laptop-scale tokenizer study, a few GB per domain suffices.

#### E-27 · §4.3 · "Mathematics & Science (30%): A 750-gigabyte collection of LaTeX source files (.tex) harvested from a snapshot of the arXiv preprint server … cs.AI, cs.CL, math, and physics"
- **Category** `FACT` (implausible) · **Severity** S2.
- **Verification** The arXiv LaTeX corpus used to train Llemma (RedPajama's arXiv subset, cleaned) is **29B tokens** **[verified: EleutherAI/proof-pile-2 dataset card]**. At roughly 3–4 bytes per token for LaTeX, that is ≈ 0.1 TB for all categories **[inferred]**. 750 GB of `.tex` from four category groups would be several times all of arXiv's LaTeX text. "Science" categories are also mislabelled: cs.AI and cs.CL are not math-intensive categories.
- **Corrected text** "Mathematics: N GB of LaTeX source from arXiv (categories …, snapshot date …), comments stripped, deduplicated; or the arXiv subset of Proof-Pile-2 (29B tokens)."

#### E-28 · §4.3 · "We selected a large vocabulary of 256,144 tokens … for example, Llama 3 uses 128k tokens and Google's Gemini family uses a 262k token vocabulary [12, 29]."
- **Category** `CITE` + `UNSUP` · **Severity** S3.
- **Verification** Llama 3: "a vocabulary with 128K tokens … combines 100K tokens from the tiktoken tokenizer with 28K additional tokens" **[verified: arXiv:2407.21783 HTML]**; measured 128,256. 262k: the Gemma 3 report ([29]) says "We use the same tokenizer as Gemini 2.0 … The resulting vocabulary has 262k entries" **[verified: arXiv:2503.19786 HTML]**; the Gemini 1 report [14] gives no vocabulary size **[verified: full-text search of arXiv:2312.11805 HTML]**. 256,144 is not explained anywhere; 262,144 = 2¹⁸ is the Gemma figure, and 256,144 may be a conflation of "256k" with 262,144 **[inferred]**.
- **Literature** The compute-optimal vocabulary grows with compute; models of 33M–3B parameters were studied **[verified: Tao et al., arXiv:2407.13623]**. For a small model a 256k vocabulary puts most parameters in embeddings and leaves many rows under-trained, a known failure mode **[verified: Land & Bartolo, arXiv:2405.05417]**. Ananta's design doc fixes 8k–32k for v2 (design §8).
- **Corrected text** "Vocabulary size is chosen by a sweep (8k, 16k, 32k) at fixed compute, scored by per-domain bits per byte and the fraction of vocabulary rows seen fewer than k times in training [Tao et al. 2024; Land & Bartolo 2024]."

#### E-29 · §4.4 step 4 · "Because the formal units were treated as single, indivisible 'words' during training and the vocabulary is large, they are overwhelmingly likely to exist as single entries in the vocabulary"
- **Category** `MATH` · **Severity** S2.
- **Verification** Counting argument: there are 9 × 10⁸ nine-digit numbers alone and 256,144 vocabulary entries, so almost all numbers that §4.2.2 makes atomic cannot be single entries; the same holds for braced groups (`{x^2+1}`) and identifiers, which are unbounded sets. Pre-tokens that are not in the vocabulary are split by BPE at frequency-driven points — exactly the "semantic fragmentation" of §2. **[verified: arithmetic; BPE semantics]**
- **Corrected text** "Frequent formal units (e.g., `\frac`, `\alpha`, `range`) become single tokens; rare units are split by BPE, but never across a unit boundary."

#### E-30 · §4.4 · "This hybrid process guarantees that a mathematical expression like ∫₀^∞ e^{−x²} dx is mapped to a single token or a very short sequence of semantic tokens"
- **Category** `MATH`/`INCON` · **Severity** S2.
- **Verification** Under §4.2.2's own atom list (commands, symbols, numbers, structured identifiers) the expression has at least 8 atoms (`\int`, `_`, `0`, `^`, `\infty`, `e^{-x^2}` or its parts, `d`, `x`), so it cannot be one token. The current code yields 10 math pieces, hence ≥ 10 tokens under any vocabulary **[verified: §1.2]**. Llama 3.1 uses 14 tokens and Gemma 3 uses 13 **[verified: §1.1]**: HMTT is not "very short" by comparison.
- **Corrected text** "…is split at the boundaries `\int | _ | 0 | ^ | \infty | e | ^ | { | - | x | ^ | 2 | } | d | x` (spaces kept as their own pieces), so no token mixes the integral sign with its limits or the integrand."

### §5 Experimental design

#### E-31 · §5.1 · "We selected Llama 3.1 8B as our foundational architecture [30]. This model represents the state of the art in open-source LLMs as of late 2025, offering … a large 128k token context window"
- **Category** `INCON` + `CITE` · **Severity** S3.
- **Verification** The paper is dated July 16, 2025; "late 2025" is in its future. Llama 3.1 was released **July 23, 2024**, with 128k context **[verified: Meta `llama3_1/MODEL_CARD.md`]**. [30] is the Hermes 3 report (a fine-tune of Llama 3.1), not the source for the base model; the source is "The Llama 3 Herd of Models", arXiv:2407.21783 **[verified]**.
- **Corrected text** "We use Llama 3.1 8B (released July 2024; 128k-token context) [Grattafiori et al. 2024]."

#### E-32 · §5.1 · "the token embedding layer and the final language modeling head are resized to … 256,144. The new embeddings are initialized randomly before the model undergoes fine-tuning" + "the fine-tuning dataset is a balanced mixture of examples drawn from the training splits of all our evaluation benchmarks"
- **Category** `FACT` (protocol cannot produce the claimed comparison) · **Severity** S1.
- **Verification**
  - The SFT pool available from the named training splits is GSM8K 7,473 + MATH 7,500 + MBPP 374 (+90 validation) + MathCode-Syn 800 ≈ **16k examples**; HumanEval contributes none **[verified: HF split listings; App. B]**.
  - Replacing all 128,256 pretrained embedding rows and the LM head with 256,144 random rows discards the model's input/output lexicon; recovering it is a continued-pretraining problem. Dagan et al. find tokenizer replacement pays off only above **50B** fine-tuning tokens **[verified: arXiv:2402.01035]**. Zero-shot tokenizer transfer exists precisely because naive re-initialization fails; prior heuristics "are often at chance" in that setting (survey `tokenization.md` §4.1) and OMP transplantation beats zero/mean init, WECHSEL, FOCUS and ZeTT, and "identifies mismatched numerical tokenization schemes as a critical" obstacle for math **[verified: Goddard & Neto, arXiv:2506.06607]**. Subword-composition initialization beats averaging and FOCUS-style methods for vocabulary extension **[verified: Joshi et al., arXiv:2608.03494]**.
  - The arms are therefore not "identical models" differing in tokenizer: Native keeps pretrained embeddings; the three swapped arms start from random rows and ~16k examples. Any result measures recovery from re-initialization **[inferred]**. Under this protocol the GPT-4o and Gemini arms landing within 0.5 points of Native on GSM8K is itself implausible **[inferred]**.
- **Corrected text (fair protocols; pick one)**
  > (a) *From scratch, matched bytes.* Small decoder-only models (e.g., 10–50M parameters) are trained from scratch with each tokenizer on the same byte stream, at matched FLOPs, and compared in per-domain bits per byte with ≥ 3 seeds and bootstrap confidence intervals.
  > (b) *Transfer.* For a pretrained base, every swapped arm is initialized with the same transfer method (e.g., subword-composition or OMP) and receives the same continued-pretraining budget before identical SFT; the native arm receives the same continued pretraining.

#### E-33 · §5.1 · "we adapt the Llama 3.1 8B model to use OpenAI's cl100k base tokenizer (100k vocabulary), which is used by GPT-4o [13, 32]" (also Table 1)
- **Category** `FACT` · **Severity** S2.
- **Verification [verified: `openai/tiktoken` `tiktoken/model.py`]** `"gpt-4o-": "o200k_base"`; `cl100k_base` maps to `gpt-4-`, `gpt-3.5-turbo-`. GPT-4o's tokenizer has a 200k vocabulary. [13] (the GPT-4o launch blog) does not name an encoding. On all 11 probes in §1.1 `cl100k_base` and `o200k_base` segment identically **[verified]**, so the Table 1 *output* is unaffected; the arm's name and vocabulary size are wrong.
- **Corrected text** "…to use OpenAI's `o200k_base` encoding (200k vocabulary), used by GPT-4o [tiktoken]" — or keep `cl100k_base` and call the arm "GPT-4 (cl100k_base)".

#### E-34 · §5.1 · "we adapt the Llama 3.1 8B model to use Google's 262k vocabulary SentencePiece tokenizer, as used in the Gemini model family [29, 14]"
- **Category** `FACT` · **Severity** S3.
- **Verification** Gemini's tokenizer is not released. The only public 262k tokenizer is Gemma 3's, which the Gemma 3 report says is Gemini 2.0's **[verified: arXiv:2503.19786]**; measured vocabulary 262,145 **[verified]**. It splits digits individually (§1.1), which matters for interpreting this arm.
- **Corrected text** "…use the Gemma 3 tokenizer (SentencePiece, 262k vocabulary, digit-split; the Gemma 3 report states it is the Gemini 2.0 tokenizer) [29]."

#### E-35 · §5.1 · "drawn from the training splits of all our evaluation benchmarks"
- **Category** `FACT` · **Severity** S2.
- **Verification** HumanEval has only a test split of **164** problems **[verified: `openai/openai_humaneval` split listing; arXiv:2107.03374 calls it "a new evaluation set"]**. Symbolic-Reversal has no released splits (E-36). MBPP has train 374 / validation 90 / test 500 / prompt 10 **[verified]**; GSM8K 7,473 / 1,319 **[verified]**; MATH 7,500 / 5,000 **[verified: sum of the 7 subject configs]**.
- **Corrected text** "SFT data: the training splits of GSM8K (7,473), MATH (7,500), MBPP (374) and MathCode-Syn (800). HumanEval (164 problems, test only) is used for evaluation only." Report decoding (greedy vs sampled, n samples for pass@1), prompts and shot counts.

#### E-36 · §5.2 Table 2 · "Symbolic-Reversal | Symbolic Manipulation | Reverse a given string of characters. | Exact Match | Zhang et al. (2025) [1]"
- **Category** `CITE` · **Severity** S3.
- **Verification [verified: arXiv:2505.14178 HTML §6]** [1] does not release a benchmark called Symbolic-Reversal. It generates 1,000 random instances per length bucket for counting, sorting and reversing, and evaluates API models (reversing: GPT-4o-mini only) under different input formats.
- **Corrected text** "Symbolic-Reversal: string reversal instances generated following the protocol of Zhang et al. [1] (lengths …, 1,000 per bucket, our generator and seed in Appendix B)."

#### E-37 · §5.3 Eq. (2) · "TFS(E) = 1 − N_frag/N_atomic … N_atomic is the total number of atomic semantic units … (e.g., the number of nodes in an AST for code …). N_frag is the count of these atomic units that the tokenizer fragments into two or more tokens."
- **Category** `MATH` + `INCON` · **Severity** S2.
- **Verification**
  1. *Degenerate optimum.* Only splits are penalized; a tokenizer emitting the whole input as one token has N_frag = 0 and TFS = 1. The "HMTT Ideal Output" column of Table 1 sits at this optimum. **[verified: definition; current code still scores one-token output 1.0, `scripts/numbers.py`]**
  2. *AST nodes.* Internal AST nodes (e.g., a `for_statement` or `call` node) span several leaves. Under the literal definition every internal node is "fragmented" by any tokenizer that does not emit whole statements as one token, including HMTT, whose code atoms are leaves. The definition contradicts the reported HMTT TFS of 0.96 unless only leaves count. **[verified: definition]**
  3. *Circularity.* If HMTT's parser defines the atoms, HMTT scores ≈ 1 by construction, and baselines are penalized for boundary conventions (leading spaces) rather than for anything about reasoning **[inferred]**.
- **Literature.** TokEval defines structure-sensitive intrinsic metrics, including digit place-value boundary alignment, and validates them against controlled pretraining in bits per byte and math/code benchmarks **[verified: Meister, arXiv:2608.18062]**. Intrinsic metrics like fertility are not reliably predictive on their own **[verified: Ali et al., arXiv:2310.08754]**.
- **Corrected text**
  > Let A be the set of gold unit spans produced by a reference lexer that is *independent* of the tokenizer under test, restricted to leaf units, and B the set of token boundaries. We report the **split rate** (fraction of units with a token boundary strictly inside), the **over-merge rate** (fraction of tokens spanning more than one unit), **boundary precision/recall/F1** between B and unit boundaries, and **digit alignment** (fraction of digit boundaries that are token boundaries). Exact round trip is a precondition. These intrinsic metrics are reported alongside, never instead of, bits per byte.

### §6 Results and analysis

#### E-38 · §6.1 Table 3 · all 24 values; "demonstrate a clear and significant advantage"
- **Category** `UNSUP` · **Severity** S1.
- **Verification**
  1. *No runs are documented.* Appendix C is a placeholder ("This section would contain the complete, unabridged tables of results … over multiple runs"). No logs, checkpoints, seeds or code for any arm exist in the repository; the repository's training code uses DeepSeek-Math's own tokenizer (digest §3.3) **[verified: PDF p. 20; repository]**.
  2. *Values unreachable on the stated test sets.* With one evaluation per problem, accuracy is k/n. **[verified: `scripts/numbers.py`]**

     | Benchmark (n) | Reported values | Reachable as k/n rounded to 0.1? |
     |---|---|---|
     | HumanEval (164) | 72.1, 71.8, 72.5, 76.3 | **none** (nearest: 72.0, 72.6, 76.2, 76.8) |
     | MBPP full test (500) | 75.5, 74.9, 75.1, 78.2 | only 78.2 (steps of 0.2) |
     | MathCode-Syn (100) | 38.9, 37.1, 39.5, 55.4 (+ 41.0, 51.8 in Table 4) | only 41.0 (steps of 1.0) |
     | GSM8K (1,319), MATH (5,000) | all | yes |

     Pass@1 estimated from several samples per problem could produce non-grid values, but the paper reports no sample counts, and the draft defined Pass@1 as "the first generated code solution" (digest §9).
  3. *Even if real, MathCode-Syn differences are near noise.* At n = 100, 55.4% has a 95% interval of about ±9.7 points; HMTT vs Gemini (55.4 vs 39.5) is ≈ 2.3 standard errors unpaired, with one seed **[verified: binomial arithmetic]**.
- **Corrected text** Remove Table 3 (§3 of this document lists everything to withdraw); the replacement experiments are in §5.3.

#### E-39 · §6.1 · "Llama-3.1-8B-HMTT achieves state-of-the-art performance for its model class across all benchmarks."
- **Category** `FACT` · **Severity** S2.
- **Verification [verified: Meta `llama3_1/MODEL_CARD.md`, instruction-tuned table]** Llama 3.1 8B Instruct: GSM8K (8-shot CoT, em_maj1@1) **84.5**, MATH (0-shot CoT, final_em) **51.9**, HumanEval (0-shot pass@1) **72.6**, MBPP++ base (0-shot pass@1) **72.8**. The paper's HMTT GSM8K (82.5) and MATH (47.8) are *below* the unmodified instruct model; settings differ, but "state of the art for its class" does not hold even within Llama 3.1 8B. The Native arm's HumanEval (72.1) is within 0.5 of Meta's 72.6.
- **Corrected text** Delete the sentence.

#### E-40 · §6.1 · "HMTT provides a remarkable 12.6 percentage point absolute improvement over the next-best baseline (Gemini)"
- **Category** `MATH` · **Severity** S3. 47.8 − 36.1 = **11.7**; 12.6 is the gap to Native **[verified]**. Moot once Table 3 is withdrawn.

#### E-41 · §6.1 · "HMTT, by preserving each character as an atomic unit, makes the task trivial." (Symbolic-Reversal 98.9% vs < 13%)
- **Category** `INCON` · **Severity** S1 (for this result).
- **Verification** HMTT does not preserve characters as units: it is a 256k-entry BPE whose pieces include whole words, whole numbers (` 123456789`), fused exponents and braced groups (§1.2). Reversal input is prose or a raw string, so it goes through the NL stream exactly like the Native arm's regex+BPE. Of the four tokenizers, the Gemma/Gemini one is the most character-like on digits (§1.1). Published results say character-level segmentation helps string manipulation (+14%) **[verified: arXiv:2506.19004]** and atomically aligned formats help reversal **[verified: arXiv:2505.14178]**; neither predicts that a *coarser* tokenizer reaches 98.9%.
- **Corrected text** Withdraw the result. If reversal is kept as a probe: "Character-level tasks such as reversal depend on access to characters; we expect, and test, that tokenizers with finer units do better [1, Zheng et al. 2025]."

#### E-42 · §6.1 · "the degree of improvement from HMTT is directly proportional to the degree to which a task suffers from the tokenization bottleneck"
- **Category** `UNSUP` · **Severity** S3. No per-task measure of "suffering" is defined or reported; "directly proportional" has no fitted quantity. **[verified: §6.1]**
- **Corrected text** Delete, or replace with a stated hypothesis and its test: "We hypothesise that gains are larger on tasks whose text has a higher baseline split rate (§5.3); we test this by regressing per-task bits-per-byte gains on split rate."

#### E-43 · §6.2 Table 4 · "The results clearly indicate … This proves that simply training on a math-and-code corpus is insufficient"
- **Category** `UNSUP` · **Severity** S1.
- **Verification** Same evidence status as Table 3 (E-38). The draft's sentence "We trained two additional variants of the HMTT model" was removed in the PDF (digest §9) **[verified: digest]**. "w/o Formal Stream (256k vocab)" also changes the number policy and the pre-tokenizer at once, so it would not isolate "structure" even if run **[inferred]**.
- **Corrected text** Withdraw. Replace with the planned ablation grid (§5.3 of this document, E1–E3): {regex-only BPE, region-routed BPE} × {digit policy} × {vocab 8k/16k/32k}, at matched bytes and FLOPs.

#### E-44 · §6.3 "A Tale of Two CoTs" · "The baseline model's internal representation is a mess of fragmented tokens (shown by the backticks). It has to reason over ['log', '_', '2'] instead of a single log_2 concept." / "The HMTT model … operates on semantically coherent units"
- **Category** `UNSUP` + `INCON` · **Severity** S2.
- **Verification**
  1. The backtick lists are a typographic rendering, not the Llama 3 tokenization. Measured: `log | _ | 2 | (x | ) | ␠+ | ␠log | …` (16 tokens); the paper shows `(` and `x` as separate tokens and drops the leading spaces **[verified: §1.1]**.
  2. HMTT's own pipeline splits `\log_2(x) + \log_2(x-2) = 3` into **21** pieces, `\log | _ | 2 | ( | x | ) | …`, i.e. *at least as fine* as Llama 3. Nothing in HMTT produces a single `log_2` unit **[verified: §1.2]**.
  3. The baseline's factoring step is wrong — (x−4)(x+1) = x² − 3x − 4 ≠ x² − 2x − 8 — but both models give the correct final answer 4. The example shows no outcome difference **[verified: algebra]**.
  4. The problem was not found in the MATH algebra or intermediate-algebra splits by full-text search **[inferred: HF datasets-server search, top 20 hits per split]**; "a representative problem from the MATH dataset" needs a problem ID.
- **Corrected text** Remove §6.3, or replace with real model outputs (problem ID, decoding settings, both full transcripts) and the actual token boundaries printed by each tokenizer.

#### E-45 · §6.4 + Figure 2 · "The HMTT tokenizer achieved an average TFS of 0.96 … Native, GPT-4o, and Gemini … 0.45, 0.48, and 0.43 … The plot shows a near-linear relationship … better semantic preservation … is a strong predictor of improved reasoning performance."
- **Category** `UNSUP` + `INCON` · **Severity** S1.
- **Verification**
  1. *Figure 2 does not show the described data.* The rendered figure is a scatter of a few hundred points; x-axis "Tokenizer Fidelity Score (TFS)" spans 0–180 although Eq. (2) bounds TFS to [0, 1]; log-scale y-axis "Downstream Task Accuracy" exceeds 100; legend "HMTT"/"Baselines". The text describes 4 tokenizers × 2 benchmarks. The word "graphicx" (a LaTeX package name) appears as body text above it **[verified: page-14 render]**. The draft's Figure 2 was a text placeholder ("There would be four points …") (digest §9).
  2. *Correlation.* With the paper's own numbers, Pearson r(TFS, MATH) = **+0.986** over 4 points, but **−0.945** over the three baselines; for MathCode-Syn, +0.980 and **−0.986** **[verified: `statistics.correlation`, `scripts/numbers.py`]**. The positive correlation is produced by one point; among baselines, higher TFS goes with *lower* accuracy.
  3. TFS on MathCode-Syn is said to have been computed but is not reported **[verified: p. 14]**.
  4. Correlation over tokenizers, each paired with one model, cannot establish "predictor": tokenizer and model arms co-vary in vocabulary size, initialization and (for HMTT) pre-tokenization **[inferred]**.
- **Corrected text** Withdraw Figure 2 and the TFS values. Replacement: "We will report, for ≥ 8 tokenizer variants trained from scratch at matched compute, the rank correlation between each intrinsic metric (§5.3) and per-domain bits per byte, with bootstrap intervals."

### §7 Discussion, §8 Conclusion

#### E-46 · §7.1 · "an LLM's capacity for robust reasoning in a specific domain is upper-bounded by the degree of semantic alignment … A misaligned tokenizer … increases the complexity and entropy of the input sequence from the model's perspective [34, 36] … HMTT's success stems from … a clean, low-entropy representation"
- **Category** `UNSUP` + `MATH` + `CITE` · **Severity** S2.
- **Verification**
  - "Upper-bounded by the degree of alignment" names no quantity that is bounded and no measure of alignment, so it cannot be tested as stated **[inferred]**.
  - "Entropy of the input sequence" is invariant across lossless tokenizers (E-06): the entropy of the source string does not depend on how it is cut. Per-token entropy changes with token length, which is why comparisons must be per byte **[verified: definition]**.
  - [34] (Hu et al., arXiv:2506.15889) is about entropy-guided pre-tokenization for **Chinese** word segmentation; [36] (Zhao et al., arXiv:2505.16256) is a learned image+text lossless compressor. Neither discusses reasoning or formal-language tokenization **[verified: arXiv abstracts]**. [35] (Rajaraman et al., arXiv:2404.08335) does support a learnability argument: transformers on k-th order Markov data fail to learn without tokenization and become near-optimal with it **[verified]**.
  - "HMTT's success" presupposes the withdrawn results.
- **Corrected text**
  > **Tokenization–Reasoning Alignment Hypothesis (to be tested).** At fixed model size, data and compute, a tokenizer whose boundaries agree more with the units of a formal domain (digits, operators, identifiers, LaTeX control sequences) yields lower bits per byte on that domain and higher accuracy on procedures over those units. The hypothesis predicts that boundary F1 and digit alignment (§5.3) are positively associated with per-domain bits-per-byte gains across tokenizer variants; it is falsified if region-routed pre-tokenization does not beat a plain regex BPE at matched bytes and FLOPs. Tokenization is known to shape what transformers learn efficiently [35], and structure-sensitive intrinsic metrics correlate with math and code accuracy in controlled pretraining [TokEval, Meister 2026].

#### E-47 · §7.2 · "HMTT acts as a powerful enabler. By treating code identifiers, keywords, and operators as atomic tokens, HMTT drastically simplifies the task of generating correct code." / "HMTT provides a much cleaner, more stable representation for the reasoning process … [29] … [20, 38, 39]"
- **Category** `UNSUP` + `CITE` · **Severity** S3.
- **Verification** No agentic or RL experiment exists. [29] (Gemma 3 report) is cited for reward-model RL in general; [20] (Ballon et al.) is about reasoning-chain length, not RL; [38] arXiv:2506.13404 is "Effective Learning for Small Reasoning Models: An Empirical Study on 0.5B Reasoning LLMs", Zhuang et al. (not "Exploring the Boundaries of Small Reasoning Language Models"); [39] "Anonymous (2024). Metareasoning for Large Language Models. NAACL 2025" could not be resolved — the nearest arXiv match is De Sabbata et al., "Rational Metareasoning for Large Language Models", arXiv:2410.05563, whose venue I did not verify **[verified: arXiv for [38] and the 2410.05563 listing; [39] resolution inferred]**. Grammar-aware tokenization is a real open need for code models **[verified: TokDrift, arXiv:2510.14972]**, which is a better motivation than the RL claim. The Hermes 3 `<SCRATCHPAD>`/`<REASONING>` tags [30] are correctly cited **[verified: arXiv:2408.11857 HTML]**.
- **Corrected text** "We expect boundary alignment to matter for tool-integrated reasoning and RL fine-tuning, where generated code must parse; TokDrift shows that code LLMs' behaviour shifts under semantics-preserving changes that only alter tokenization [Li et al. 2025]. We leave these settings to future work."

#### E-48 · §7.3 · "extending the tokenizer to new languages like Hindi requires a careful process of training a new SentencePiece model and merging it with the base tokenizer [31]" and the ethics citations [41], [42]
- **Category** `UNSUP` (overclaim) + `CITE` · **Severity** S3.
- **Verification** Train-and-merge is one method; continued BPE training on new data avoids its unreachable/unused tokens **[verified: Purason et al., arXiv:2512.03989]**, and subword-composition initialization is the best of 20+ strategies for Hindi extension **[verified: Joshi et al., arXiv:2608.03494]**. [31] is a personal GitHub repo (exists **[verified: HTTP 200]**). [41] arXiv:2403.15788 is "Time-dependent localized patterns in a predator-prey model"; the cited title is Ali et al., arXiv:2310.08754, not "Zouhar et al." **[verified]**. [42] arXiv:2505.12345 is "UniEdit"; "Date Fragments" is Bhatia, Peyrard & Zhao, arXiv:2505.16088, which studies fragmentation of digit-string dates and historical/future dates, not non-Gregorian calendars **[verified]**.
- **Corrected text** "…extending to a new script is done by continued BPE training or by merging a separately trained vocabulary, followed by initialization of the new embeddings, for which subword-composition methods work best [Purason et al. 2025; Joshi et al. 2026]." and "…fragmentation of dates correlates with accuracy drops of up to 10 points on uncommon dates [Bhatia et al. 2025]."

#### E-49 · §7.4 · "Towards Learnable Structural Tokenizers … SeTok … FragmentNet [44]"
- **Category** `CITE` (+ missing prior art) · **Severity** S3.
- **Verification** [44] arXiv:2502.01184 is "FragmentNet: Adaptive Graph Fragmentation for Graph-to-Sequence Molecular Representation Learning", Samanta et al. **[verified]**. Learned segmentation for text already exists at scale: BLT, entropy-based byte patches, matching tokenized LLMs in a FLOP-controlled study up to 8B **[verified: arXiv:2412.09871]**; H-Net, dynamic chunking learned end to end **[verified: arXiv:2507.07955]**.
- **Corrected text** Add: "Learned segmentation of text is already practical: BLT segments bytes into patches by next-byte entropy and matches token-based models at 8B [Pagnoni et al. 2024], and H-Net learns content-dependent chunking end to end [Hwang et al. 2025]. Structure-aware objectives for such segmenters are the natural next step for formal text."

#### E-50 · §8 Conclusion · "Through extensive experiments on a fine-tuned Llama 3.1 8B model, we demonstrated that HMTT provides substantial and consistent performance gains … along with the strong correlation found between … TFS and downstream accuracy, provide compelling evidence for the Tokenization-Reasoning Alignment Hypothesis." / "…is not merely an optimization but a prerequisite…"
- **Category** `UNSUP` · **Severity** S1 (restates E-38, E-43, E-45).
- **Corrected text** See the replacement conclusion in §5 of this document.

### Figures and appendices

#### E-51 · Figure 1 · edge labels "1", "2", "B", "X", "3 5", "6" with no legend
- **Category** `INCON` · **Severity** S4 **[verified: page-7 render]**. Redraw from the current pipeline: partitioner → {prose regex, LaTeX lexer, code lexer, delimiter pieces} → pieces tile input → byte-level BPE per piece → byte-level decoder.

#### E-52 · Appendix A · "pylatexenc … tree-sitter … Python, Java, C++, and JavaScript … vocabulary size of 256,144, a min frequency of 2, and the standard GPT4_SPLIT_PATTERN … 48 hours on a machine with 64 CPU cores and 512 GB of RAM"
- **Category** `UNSUP` · **Severity** S2.
- **Verification** None of these components or runs exists in the repository (E-24; §4 of this document). 2.5 TB in 48 h is ≈ 14.5 MB/s sustained through pre-tokenizers that are written in pure Python **[inferred: arithmetic, code inspection]**.
- **Corrected text** Replace with the real configuration: file names, library versions (`tokenizers` 0.22–0.23, `regex`), corpus bytes per domain, vocabulary size, wall-clock time and machine (e.g., Apple M4).

#### E-53 · Appendix B · MathCode-Syn "1,000 problems … 10 unit tests … 800 training, 100 validation, and 100 test examples"
- **Category** `UNSUP` · **Severity** S2.
- **Verification** No generator or data exists in the repository **[verified]**. The correctness criterion ("passes all unit tests" in the draft) was dropped from the PDF (digest §9). A 100-item test set gives ±≈10-point 95% intervals near 50% (E-38).
- **Corrected text** "MathCode-Syn is generated by `<script>` from seed `<s>`: SymPy-sampled formulas over {polynomial, trigonometric, exponential} → LaTeX via `sympy.latex` → reference function → 10 random-input tests with relative tolerance 1e-6. A solution is correct iff it passes all 10 tests. Splits: 8,000/1,000/1,000 (larger test split so ±3-point intervals)."

#### E-54 · Appendices C and D · "This section would contain …" / "This section would provide …"
- **Category** `UNSUP` · **Severity** S1 (they are the promised evidence for Tables 3–4). **[verified: p. 20]** Delete until results exist.

### References

#### E-55 · Reference list · status of all 44 entries
- **Category** `CITE` · **Severity** S2 overall (five IDs point to unrelated papers; reviewers check these first).
- **Verification** Every arXiv ID below was resolved through the arXiv API or abstract page in this review **[verified]** unless marked.

| Ref | As printed | Status | Correct entry |
|---|---|---|---|
| [1] | Zhang, X., et al. 2025, arXiv:2505.14178 | OK | — |
| [2] | Nogueira, R., et al. 2024, arXiv:2402.14903 | **Wrong authors** | Singh, A. K. & Strouse, D. (2024). Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs. arXiv:2402.14903 |
| [3] | OpenAI 2023, GPT-4 Technical Report, arXiv:2303.08774 | OK | — |
| [4] | Yuan, Z., et al. 2023, arXiv:2309.09362 | **Wrong ID** (2309.09362 = Ziaei & Schmidgall, patient self-diagnosis) | Yuan, Z., et al. (2023). How well do Large Language Models perform in Arithmetic tasks? arXiv:2304.02015 |
| [5] | Allal, L. B., et al. 2024, "Tokenization is an understudied…", arXiv:2402.01035 | **Wrong authors and title** | Dagan, G., Synnaeve, G. & Rozière, B. (2024). Getting the most out of your tokenizer for pre-training and domain adaptation. arXiv:2402.01035 |
| [6] | Schmidt, C. W., et al. 2024, arXiv:2402.10437 | **Wrong ID** (2402.10437 = cusp excursions of geodesics) | Schmidt, C. W., et al. (2024). Tokenization Is More Than Compression. arXiv:2402.18376 |
| [7] | Sennrich et al. 2016, ACL | OK (arXiv:1508.07909) | — |
| [8] | Kudo & Richardson 2018, EMNLP demos | OK | — |
| [9] | Ganesalingam 2013, Springer | OK [inferred: not opened] | — |
| [10], [11] | Karpathy, minbpe | OK (pages resolve) | — |
| [12] | Meta AI 2024, Llama 3 blog | Weak | Add Grattafiori, A., et al. (2024). The Llama 3 Herd of Models. arXiv:2407.21783 |
| [13] | OpenAI 2024, Hello GPT-4o | Does not support the tokenizer claim | Cite `openai/tiktoken`, `tiktoken/model.py` (`gpt-4o` → `o200k_base`) |
| [14] | Gemini Team 2023, arXiv:2312.11805 | OK, but gives no vocabulary size | — |
| [15], [16] | Wei et al. 2022; Kojima et al. 2022, NeurIPS | OK [inferred: not opened] | — |
| [17] | Anonymous 2025, "Latent Trace Abstractions…", arXiv:2502.03275 | **Wrong title and authors** | Su, D., et al. (2025). Token Assorted: Mixing Latent and Text Tokens for Improved Language Model Reasoning. arXiv:2502.03275 |
| [18] | Zhang, X., et al. 2025, "The Curse of CoT…", arXiv:2501.01234 | **Wrong ID and authors** (2501.01234 = QCD sum rules / neutron stars) | Zheng, T., et al. (2025). The Curse of CoT: On the Limitations of Chain-of-Thought in In-Context Learning. arXiv:2504.05081 |
| [19] | OpenAI 2024, "Reasoning with Language Models", documentation | Unspecific | Give URL and access date |
| [20] | Zheng, T., et al. 2025, arXiv:2502.15631 | **Wrong authors** | Ballon, M., Algaba, A. & Ginis, V. (2025). The relationship between reasoning and performance in large language models — o3 (mini) thinks harder, not longer. arXiv:2502.15631 (Sci. Rep. 2026) |
| [21] | Anonymous 2025, "LSR-MCTS…", arXiv:2504.07433 | **Wrong title and authors** | Lu, T., et al. (2025). From Token to Line: Enhancing Code Generation with a Long-Term Perspective. arXiv:2504.07433 |
| [22] | Bhatt, H., et al. 2025, arXiv:2404.14395 | **Wrong authors and year** | Niyogi, M. & Bhattacharya, A. (2024). Paramanu-Ganita… arXiv:2404.14395 |
| [23] | Gou et al. 2024, ToRA, ICLR | OK (arXiv:2309.17452) | — |
| [24] | Anonymous 2025, "A Survey on Discrete Tokenizers for Language Models", arXiv:2502.12448 | **Wrong title and authors** | Jia, J., et al. (2025). From Principles to Applications: A Comprehensive Survey of Discrete Tokenizers in Generation, Comprehension, Recommendation, and Information Retrieval. arXiv:2502.12448 |
| [25] | Liu, Q., et al. 2024, WebConf | OK (arXiv:2403.08206) | — |
| [26] | Wu, S., et al. 2025, SeTok, ICLR | OK (arXiv:2406.05127, ICLR 2025) | — |
| [27] | Harrell et al. 2020, vulnerability prediction | **Does not support** tree-sitter ASTs | Cite tree-sitter (GitHub, version) |
| [28] | Hugging Face tokenizers | OK | Add version |
| [29] | "Gemini Team, Google (2025). Gemma 3 Technical Report" | **Wrong team name**, no ID | Gemma Team (2025). Gemma 3 Technical Report. arXiv:2503.19786 |
| [30] | Nous Research 2024, Hermes 3, arXiv:2408.11857 | OK for §7.2 tags; **wrong** as the Llama 3.1 source in §5.1 | Teknium, R., Quesnelle, J. & Guang, C. (2024) |
| [31] | Dawande 2024, GitHub | Resolves; non-archival | — |
| [32] | gpt-tokenizer, GitHub | Resolves; a JS port, not a primary source for GPT-4o's encoding | Use tiktoken |
| [33] | Anonymous 2025, "On the Biology of a Large Language Model" | **Authors missing** | Lindsey, J., et al. (2025), Transformer Circuits Thread [inferred: authorship from memory; page resolves] |
| [34] | Anonymous 2025, "Entropy-Guided Pre-Tokenization for Chinese Byte-Pair Encoding", arXiv:2506.15889 | **Wrong title and authors** | Hu, Y., et al. (2025). Entropy-Driven Pre-Tokenization for Byte-Pair Encoding. arXiv:2506.15889 |
| [35] | Anonymous 2024, "An Analysis of Tokenization: Transformers under Markov data", NeurIPS | **Authors missing** | Rajaraman, N., Jiao, J. & Ramchandran, K. (2024). arXiv:2404.08335 ("Toward a Theory of Tokenization in LLMs"; NeurIPS title inferred) |
| [36] | Anonymous 2025, "DualComp: A Unified Model for Image and Text Compression", arXiv:2505.16256 | **Wrong title and authors** | Zhao, Y., et al. (2025). DualComp: End-to-End Learning of a Unified Dual-Modality Lossless Compressor. arXiv:2505.16256 |
| [37] | Airbyte 2024, blog | Non-scholarly source for a central claim (E-05) | Remove |
| [38] | Anonymous 2025, "Exploring the Boundaries of Small Reasoning Language Models", arXiv:2506.13404 | **Wrong title and authors** | Zhuang, X., et al. (2025). Effective Learning for Small Reasoning Models: An Empirical Study on 0.5B Reasoning LLMs. arXiv:2506.13404 |
| [39] | Anonymous 2024, "Metareasoning for Large Language Models", NAACL 2025 | **Unresolved** | Possibly De Sabbata, C. N., et al. Rational Metareasoning for Large Language Models. arXiv:2410.05563 [inferred] |
| [40] | Anonymous 2020, "Mathematical Language Processing", ACL Anthology | **Unresolvable** (no authors, no ID) | Replace or remove |
| [41] | Zouhar, V., et al. 2024, "Tokenizer Choice For LLM Training…", arXiv:2403.15788 | **Wrong ID and authors** (2403.15788 = predator-prey model) | Ali, M., et al. (2024). Tokenizer Choice For LLM Training: Negligible or Crucial? arXiv:2310.08754 |
| [42] | Anonymous 2025, "Date Fragments…", arXiv:2505.12345 | **Wrong ID and authors** (2505.12345 = UniEdit) | Bhatia, G., Peyrard, M. & Zhao, W. (2025). Date Fragments: A Hidden Bottleneck of Tokenization for Temporal Reasoning. arXiv:2505.16088 |
| [43] | Meta AI 2024, Llama 3 model card | OK | — |
| [44] | Anonymous 2025, "FragmentNet: A Graph-to-Sequence Foundation Model…", arXiv:2502.01184 | **Wrong title and authors** | Samanta, A., et al. (2025). FragmentNet: Adaptive Graph Fragmentation for Graph-to-Sequence Molecular Representation Learning. arXiv:2502.01184 |

Counts: 5 IDs resolve to unrelated papers ([4], [6], [18], [41], [42]); 4 entries name wrong authors on a correct ID ([2], [5], [20], [22]); 10 have wrong titles, a wrong team name or "Anonymous" for known authors ([17], [21], [24], [29], [33], [34], [35], [36], [38], [44]); 4 do not support the sentence citing them ([13], [27], [30] in §5.1, [37]); 2 cannot be resolved ([39], [40]); 3 are weak or unspecific ([12], [19], [32]). In all, 28 of 44 references need a change. Rebuild the list from primary sources with a reference manager; do not convert web "Works cited" entries by hand (digest §9 shows that conversion introduced these errors).

---

## 3. Claims to withdraw or reframe as hypotheses

| Claim | Where | Action | Reason |
|---|---|---|---|
| Table 3 (24 values) and every number derived from it: "+12.6", "nearly 16 pp", "98.9% vs < 13%", "state-of-the-art for its model class" | Abstract, §1, §6.1, §8 | **Withdraw** | No runs (App. C placeholder); values unreachable on HumanEval/MBPP/MathCode-Syn test sizes; protocol invalid (E-32, E-38–E-41) |
| Table 4 ablation, "proves … parsers essential", "3–4 points from vocabulary" | §6.2 | **Withdraw** | No runs; confounded variants (E-43) |
| TFS values 0.96 / 0.45 / 0.48 / 0.43 | §6.4 | **Withdraw** | No computation recorded; TFS definition has a degenerate optimum and counts internal AST nodes (E-37, E-45) |
| Figure 2 | §6.4 | **Withdraw** | Plots other data: TFS axis 0–180, accuracy > 100 (E-45) |
| Pearson-style "strong positive correlation", "near-linear", "strong predictor" | Abstract, §1 item 5, §6.4, §8 | **Withdraw** | n = 4; r = +0.986 driven by one point, −0.945 among baselines (E-45) |
| "A Tale of Two CoTs" | §6.3 | **Withdraw** (or replace with real transcripts) | Rendering is not tokenization; HMTT's own pieces are finer; same final answer (E-44) |
| Eq. (1), H(S|T) > 0 for BPE | §2.1 | **Withdraw; replace** with learnability framing | False for every lossless tokenizer (E-06) |
| "Overwhelmingly likely" single tokens; "guarantees" for ∫₀^∞ e^{−x²}dx | §4.4 | **Withdraw; replace** with the boundary guarantee | Counting argument; ≥ 10 pieces (E-29, E-30) |
| Whole-number atomic tokens fix arithmetic | §2.2, §4.1 | **Reframe as an experimental arm** (expected to lose) | Contradicted by from-scratch evidence (E-15) |
| Tokenization-Reasoning Alignment Hypothesis ("upper-bounded") | §7.1, §8 | **Reframe** as the testable hypothesis in E-46 | Not testable as stated |
| Structure-aware pre-tokenization improves formal reasoning | Abstract, §1 | **Reframe as the main hypothesis** H1: region-routed, lexer-bounded BPE beats plain regex BPE in per-domain bits per byte at matched bytes and FLOPs | This is the paper's real, testable idea (design doc §8 E3) |
| HMTT benefits agents and RL | §7.2 | **Reframe** as future work | No experiment (E-47) |
| MathCode-Syn as a released benchmark | §1 item 3, App. B | **Reframe** as a specification until the generator is released | Not in the repository (E-53) |

---

## 4. Where the current code now differs from the paper

State of `src/ananta/hmtt/` on 2026-12-22 (working tree, uncommitted rewrite; `git diff --stat src/ananta/hmtt/`: 25 files, +601 / −2,811). All **[verified]** by reading the files and running `scripts/pieces.py` and `tests/hmtt/test_hmtt.py` (47 passed).

| Topic | Paper | Code now | Consequence for the paper |
|---|---|---|---|
| Losslessness | Implied; §4.2.4 whitespace-joins pre-tokens | **Lossless span pipeline**: `src/ananta/hmtt/preprocessing/pipeline.py` `pretokenize()` returns `Piece(kind, text, start)` that tile the input; delimiters (`$`, fences + language tag) are `delim` pieces; whitespace and indentation are kept. Property tests (`hypothesis`) assert `decode(encode(s)) == s` | Replace §4.2.4 (E-25); Eq. (1) critique now applies only to the old design |
| BPE | HF BPE over whitespace-split pre-tokens, `GPT4_SPLIT_PATTERN` | **Byte-level BPE** (`ByteLevel(add_prefix_space=False, use_regex=False)` pre-tokenizer + `ByteLevel` decoder), each piece one BPE word, byte alphabet as `initial_alphabet` (`src/ananta/hmtt/training/vocab_trainer.py`). No `<unk>` possible | Describe as "byte-level BPE trained per piece; merges never cross piece boundaries" |
| Special tokens | — | `⟨pad⟩ ⟨s⟩ ⟨/s⟩ ⟨mask⟩` (characters outside the byte alphabet, so literal text can't collide) | Mention in Appendix A |
| Prose stream | `GPT4_SPLIT_PATTERN` (`\p{N}{1,3}`) | GPT-2-style regex with ` ?\p{N}+`: **whole digit runs** (`' 123456789'` is one piece) (`src/ananta/hmtt/preprocessing/nl_tokenizer.py:16`) | Neither matches the literature-backed digit policy (E-15); paper must state the actual regex |
| LaTeX | `pylatexenc`-based parser, syntax tree | Hand-written scanner (`src/ananta/hmtt/preprocessing/math_tokenizer.py`); whole braced groups are one piece (`{x^2+1}`, `{\frac{a}{b}}`); `\mathbb{R}` → `\mathbb` + `{R}`; `e^{-x^2}` fused; numbers whole | §4.2.2 describes a component that does not exist |
| Code | tree-sitter ASTs for 4 languages | Regex lexer (`src/ananta/hmtt/preprocessing/code_tokenizer.py`); no tree-sitter anywhere. Since PR #6 the fence language picks the lexer (Python `#` comments; C-family `//` and `/* */`; none for unknown languages) and operators match longest first, so `**` is one piece | §4.2.2 and App. A describe components that do not exist |
| Partitioner | `$…$`, `$$…$$`, `equation`; fences | Adds `\[…\]`, other environments, inline backticks; Since PR #6: one left-to-right scan with pandoc's dollar rule, backslash escapes and CommonMark code spans; `It costs $5 and $10 today.` is prose | Fixed in PR #6; a block-level pass is still open |
| Vocabulary size | 256,144 | `VocabTrainer` default 256,000; CLI default 50,000; design doc plans 8k–32k, start 16k | Paper and code disagree; design doc supersedes both |
| TFS | `1 − N_frag/N_atomic`, parser atoms | `1 − (atomic_splits + inappropriate_merges)/len(text)` (`archive/hmtt-v1/evaluation/tfs_metric.py`): atoms from regexes; split detection now uses real token boundaries and requires tokens to concatenate to the text; merges = punctuation/operator heuristics. One token for `\frac{1}{x^2+1}` scores **1.0**; per-character or Llama-3 tokens score 0.867 **[verified: `scripts/numbers.py`]** | Different formula, still has the degenerate optimum; **design doc §8 retires TFS** in favour of round-trip, per-domain BPB, split rate, over-merge rate, boundary F1, digit alignment |
| Dynamic keyword "learning" | — (code-only in v1) | Deleted (`dynamic_analyzer.py` removed) | — |
| Model integration | Llama-3.1-8B-HMTT | None: no module outside `src/ananta/hmtt/` and `tests/` imports HMTT (`grep -rn HMTT src` empty) | All §5–6 model results lack an implementation |
| Benchmarks | MathCode-Syn, Symbolic-Reversal | Absent | E-53 |
| Dependencies | — | `tokenizers>=0.22,<1.0`, `regex` required (the `hmtt` extra in `pyproject.toml`); `.venv` has 0.23.3 | Put versions in App. A |

---

## 5. What the corrected paper can honestly claim today

**Supported now**

1. A problem statement with evidence from others: tokenization choices measurably affect arithmetic and symbolic tasks in LLMs (Singh & Strouse 2024; Zhang et al. 2025; Zhou et al. 2024; Zheng et al. 2025) and code-model robustness (TokDrift 2025). **[verified]**
2. A design: region-routed, lexer-bounded pre-tokenization whose pieces tile the input, feeding byte-level BPE trained per piece, so that (a) decoding is exact and (b) no token crosses a piece boundary. Both are properties of the released code, property-tested. **[verified]**
3. A measurement, reproducible today: on 11 formal-text probes, the Llama 3.1, `cl100k_base`, `o200k_base` and Gemma 3 tokenizers are all lossless; Llama-family/OpenAI tokenizers chunk digits left to right into ≤3-digit groups, and Gemma 3 splits digits singly (§1.1). **[verified]**
4. A pre-registered evaluation plan: per-domain bits per byte at matched bytes and FLOPs with small from-scratch models; intrinsic boundary metrics validated against BPB; synthetic probes (carry arithmetic, reversal, LaTeX→Python). **[inferred: plan; consistent with design doc §8 and survey §8.5]**

**Not supported now:** any downstream accuracy gain, any TFS value, any correlation, any claim about Llama 3.1 8B.

### 5.1 Replacement abstract (paste-ready)

> Subword tokenizers are trained for compression and are blind to the syntax of mathematics and code: digit runs are chunked left to right, and token boundaries need not coincide with operators, identifiers or LaTeX control sequences. Prior work shows such choices affect arithmetic and symbolic performance. We present the Hybrid Math-Text Tokenizer (HMTT), which partitions text into prose, LaTeX and code regions, splits each region with a lexer into pieces that tile the input exactly, and trains a single byte-level BPE vocabulary in which merges never cross a piece boundary. HMTT is lossless by construction, which we verify with property tests. We replace the information-loss framing common in this literature with a learnability hypothesis: at fixed compute, aligning token boundaries with formal units should lower bits per byte on formal text and improve procedures over those units. We specify a protocol to test it with small models trained from scratch at matched bytes and FLOPs, together with boundary-alignment metrics (split rate, over-merge rate, boundary F1, digit alignment) and a synthetic LaTeX-to-Python benchmark. We release the tokenizer and the protocol; results will be reported only from completed runs.

### 5.2 Replacement conclusion (paste-ready)

> We argued that the tokenizer is a design variable for formal reasoning, not a solved preprocessing step, and that its cost is one of learnability rather than information loss: standard byte-level BPE is invertible, but its boundaries need not align with the units a procedure operates on. HMTT makes boundary alignment explicit while staying lossless. Whether alignment improves learning at small scale is an empirical question; Section 5 gives the experiments that decide it, including the outcome that would falsify our hypothesis: region-routed pre-tokenization failing to beat a plain regex BPE at matched bytes and compute.

### 5.3 Replacement for §5–6 (experiments to run on the M4 before any number is printed)

Aligned with design doc §8 and survey §8.5. All arms trained from scratch, same byte stream, matched FLOPs, ≥ 3 seeds, 95% bootstrap CIs, per-domain bits per byte as the primary metric.

| ID | Question | Arms | Decides |
|---|---|---|---|
| E0 | Round trip | every tokenizer | gate: exact on a fuzzed corpus |
| E1 | Number policy | single digits / R2L 3-digit / L2R 3-digit / whole numbers | digit policy; carry-arithmetic probe accuracy |
| E2 | Vocabulary size | 8k / 16k / 32k | size; under-trained-row rate |
| E3 | **Core thesis** | regex-only byte-level BPE vs HMTT region-routed BPE | keep or drop routing |
| E4 | Intrinsic metrics | split rate, over-merge, boundary F1, digit alignment across ≥ 8 variants | which metric predicts BPB (Spearman, bootstrap) |
| E5 | Downstream | MathCode-Syn (1,000-item test), reversal, GSM8K-style arithmetic | only after E0–E3 |

---

## 6. Counts

By category (an entry with two categories counts in its primary one, listed first):

| Category | Entries | Count |
|---|---|---|
| `MATH` math error | E-01, E-06, E-25, E-29, E-30, E-37, E-40 | 7 |
| `FACT` impossible or false setup fact | E-04, E-08, E-10, E-11, E-12, E-14, E-16, E-26, E-27, E-32, E-33, E-34, E-35, E-39 | 14 |
| `INCON` internal inconsistency | E-03, E-09, E-20, E-23, E-31, E-41, E-51 | 7 |
| `UNSUP` unsupported result | E-02, E-15, E-17, E-21, E-38, E-42, E-43, E-44, E-45, E-46, E-47, E-48, E-50, E-52, E-53, E-54 | 16 |
| `CITE` citation error | E-05, E-07, E-13, E-18, E-19, E-22, E-24, E-28, E-36, E-49, E-55 (E-55 alone covers 28 of 44 references) | 11 |
| **Total** | | **55** |

By severity:

| Severity | Entries | Count |
|---|---|---|
| S1 critical | E-02, E-06, E-32, E-38, E-41, E-43, E-45, E-50, E-54 | 9 |
| S2 major | E-04, E-09, E-10, E-12, E-13, E-15, E-18, E-19, E-20, E-23, E-25, E-26, E-27, E-29, E-30, E-33, E-35, E-37, E-39, E-44, E-46, E-52, E-53, E-55 | 24 |
| S3 minor | E-01, E-05, E-11, E-14, E-16, E-17, E-24, E-28, E-31, E-34, E-36, E-40, E-42, E-47, E-48, E-49 | 16 |
| S4 editorial | E-03, E-07, E-08, E-21, E-22, E-51 | 6 |
| **Total** | | **55** |
