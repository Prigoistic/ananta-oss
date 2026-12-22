# Tokenization for math, code and formal text: literature survey and HMTT v2 recommendations

| | |
| --- | --- |
| Scope | Number tokenization and arithmetic; tokenizer effects on math/code reasoning; byte-level and tokenizer-free models; tokenizer transfer and vocabulary extension; structure-aware (AST/LaTeX) tokenization; bits-per-byte evaluation; tokenizers for formal languages (Lean). |
| Window | 2024 to 22 December 2026, with older foundations where they still set the bar. |
| Method | Each arXiv paper cited was opened at its abstract page (arxiv.org/abs/…) during this review. Claims are tagged **[verified]** when the abstract (or the arXiv listing) states them, and **[inferred]** when they are my reasoning, a reading of results not in the abstract, or recalled detail not confirmed in this session. Numbers are the authors' reported results. Nothing was replicated. Fetched content was treated as data, not instructions. |
| Context | `docs/research/papers/hmtt.md` established that the HMTT paper's results were not from experiments, the current pipeline is lossy (0/5 round trips, ID collisions), and TFS has a degenerate optimum (one token per input scores 1.0). v2 is planned as a typed, lossless atom stream with a structured channel that RLS (`src/ananta/rls/checker.py`, `check_request(dict)`) can consume. Target: a from-scratch small model trained on an M4 laptop. |
| Date | 2026-12-22 |

## Bottom line

1. **Numbers: digits, not whole numbers.** From-scratch evidence consistently favours single-digit tokens (base 10 over 10³; 2409.17391), with digit-position signals (Abacus, position coupling) driving length generalization. HMTT v1's whole-number tokens run against all of it. Output tokenization is what the model is supervised on (2609.01386), so the policy must apply to generation too.
2. **Structure helps when it aligns boundaries, not when it fuses units.** Code models are sensitive to subword–grammar misalignment (TokDrift, 2510.14972), and structure-sensitive intrinsic metrics (digit, line-break handling) correlate with task accuracy (TokEval, 2608.18062). No 2024–2026 paper shows gains from coarse AST/LaTeX *units* as tokens.
3. **Byte-level models are not the right base for a laptop-scale model.** Byte models trail BPE at low compute (2605.12928, 2609.12303), and an 8k byte-level BPE beat a byte-patch model at 350M on math and code BPB (2611.31790). H-Net is the one compute-matched counterexample, at budgets above a laptop's. Keep byte fallback inside the tokenizer instead.
4. **Transfer methods matter only at the edges** for a from-scratch model: vocabulary growth between versions (continued BPE, sub-token-mean init) and cross-tokenizer distillation from a math or Lean teacher (2503.20083).
5. **Evaluate in per-domain bits per byte**, computed over identical byte spans, and only after exact round trip holds. Replace TFS with split rate, over-merge rate, boundary F1, digit alignment, consistency and under-trained-row rate (§8.4).
6. **Recommended v2 defaults to test first**: lossless byte-level BPE bounded by lexer atoms; single digits everywhere; a 16k vocabulary (sweep 8k–32k); per-token type, depth and digit-position features as the structured channel, with exact rationals for RLS. Deciding experiments E0–E5 are in §8.5.

## 1. Number tokenization and arithmetic

### 1.1 Granularity and direction

- **Base 10 beats base 10³ when training from scratch; the gap vanishes in fine-tuning.** Zhou et al. compare 1-digit with 1–3-digit tokenization as numeral systems. A base-10 system is "consistently more data-efficient than a base 10² or 10³ system across training data scale, model sizes under from-scratch training", while fine-tuning performance is very similar. They attribute this to higher token frequency. [verified: arXiv:2409.17391] This is the most direct evidence for a from-scratch small model, which is Ananta's case.
- **Number Cookbook (NUPA).** A benchmark of 17 numerical tasks × 4 representations. Small models trained with different tokenizers, PEs and formats show which techniques help. Techniques designed for NUPA "prove ineffective for finetuning" pretrained models. [verified: arXiv:2411.03766] The full text reportedly finds that 3-digit tokenizers hurt sub-billion models in and out of domain. [inferred: from a search summary of the full text, not from the abstract]
- **Right-to-left chunking matters when chunks are used.** GPT-3.5/4 tokenize numbers left to right in 1–3-digit chunks. Forcing right-to-left chunking (commas at inference) "leads to largely improved performance"; errors under L2R are stereotyped; the gap narrows with scale. [verified: arXiv:2402.14903]
- **Output order.** Emitting the least significant digit first improves accuracy while using about a third of the training tokens of the previous best method. [verified: arXiv:2403.05845] Teaching small transformers from random init: simple formatting changes (including reversal) and chain-of-thought data greatly improve accuracy and sample efficiency. [verified: arXiv:2307.03381]
- **Separators between digits.** For 4×4 multiplication without CoT in small Llama-style models trained from scratch, inserting a space token between digits raised exact match from 1% to 89%; the separator slot carries the carry state. [verified: arXiv:2610.06605]
- **Tokenization as output supervision.** Output tokenization, not input tokenization, largely determines task performance, training dynamics and internals in a controlled numeric task. Only ~10% of 120 surveyed *CL numeric-reasoning papers report the numeric tokenization of the models they evaluate. [verified: arXiv:2609.01386] For HMTT this means the number policy must be applied to the *generated* side too, and every experiment must report it.
- **Single digits cost tokens.** BitTokens report that single-digit tokenization performs best among text schemes on nanoGPT-2 models, "albeit with the highest token cost". [inferred: search summary of the full text; the abstract only says BitTokens let small models learn basic arithmetic nearly perfectly — verified: arXiv:2510.06824]
- **Base choice and carry locality.** In Collatz-style tasks, bases in which each output digit depends on few neighbouring input digits need several times fewer training integers to generalize. [verified: arXiv:2604.13082]
- **Fragmentation of structured numerals.** Dates split as `202|503|12` correlate with drops of up to 10 points on uncommon dates. [verified: arXiv:2505.16088]

### 1.2 Position signals for digits

- **Abacus embeddings.** Adding an embedding of each digit's position relative to the start of its number. Trained on 20-digit numbers for one GPU-day, up to 99% on 100-digit addition; also helps sorting and multiplication. [verified: arXiv:2405.17399]
- **Position coupling.** Same position ID for digits of the same significance. 1–30-digit training generalizes to 200-digit addition; also N×2 multiplication. [verified: arXiv:2405.20671] A multi-level version with task scratchpads gives 2–3× length generalization on multi-operand addition and multiplication. [verified: arXiv:2410.15787]
- **Fragility.** Length generalization on addition reaches 2.5× with the right format and PE, but varies strongly with seed and data order. [verified: arXiv:2402.09371] Any HMTT arithmetic probe needs several seeds.
- **NumeroLogic.** Prefixing the digit count (`{2:42}`) tells a causal model the place value up front; helps arithmetic and MMLU. [verified: arXiv:2404.00459] Triadic Suffix Tokenization proposes 3-digit triads with explicit magnitude markers. [verified: arXiv:2604.11582] The abstract describes the scheme and says it "should ensure stable convergence"; I found no experimental result in the abstract. [inferred]

### 1.3 Continuous and single-token numbers

- **xVal**: one `[NUM]` token whose embedding is scaled by the value; better OOD generalization on scientific datasets when training from scratch. [verified: arXiv:2310.02989] It gives up exact digits for large or high-precision numbers. [inferred]
- **FoNE**: each number as one token with Fourier features, two dims per digit; on 6-digit addition, 64× less data than subword/digit embeddings to reach 99%. [verified: arXiv:2502.09741]
- **BitTokens**: one token per number from its IEEE-754 bits; small models learn basic arithmetic nearly perfectly. [verified: arXiv:2510.06824]
- **Losses**: Number Token Loss (regression-like loss on number tokens) [verified: arXiv:2411.02083]; Digit Entropy Loss (2026) argues NTL over-sharpens and distance losses over-flatten digit distributions, and extends to decimals. [verified: arXiv:2605.20369] These are model-side and compatible with digit tokens.

### 1.4 What models learn internally

- LLMs represent numbers per digit, as circular base-10 features. [verified: arXiv:2410.11781] Digit-position-specific circuits exist regardless of tokenization strategy. [verified: arXiv:2508.02513] Input embeddings of number tokens carry precise sinusoidal value structure. [verified: arXiv:2506.08966]
- LMs learn arithmetic as a hierarchy of symbol shortcuts; multiplication shows a U-shaped per-digit accuracy. [verified: arXiv:2410.15580] Multi-operand addition fails where a one-digit lookahead cannot resolve cascading carries, under every tokenization tested. [verified: arXiv:2502.19981]
- A 2026 survey: digit-aware tokenization and Abacus embeddings help models trained from scratch but are unavailable to users of pretrained models. [verified: arXiv:2608.13129]

### 1.5 Implications for HMTT

- HMTT v1 makes `123456789` one token. Every from-scratch result above points the other way. [inferred]
- For a from-scratch small model the evidence-backed default is **single digits on both input and output, in every region (prose, math, code)**, with a model-side digit-position signal (Abacus-style) as the main lever. Right-to-left 3-digit chunking is the fallback if sequence length becomes the binding constraint. [inferred]
- Single-token continuous schemes (xVal, FoNE, BitTokens) are not lossless over the text (`1.50` vs `1.5`, `0x1F`), so they conflict with a lossless atom stream unless the surface form is kept alongside. They belong in the structured channel, not the text channel. [inferred]

## 2. Tokenizer effects on math and code reasoning

### 2.1 What the controlled studies say

- **Tokenizer choice matters, and fertility is a poor proxy.** 24 LLMs at 2.6B: tokenizer choice "can significantly impact" downstream performance and training cost, while fertility and parity "are not always predictive". [verified: arXiv:2310.08754]
- **Fewer tokens is not better per se.** PathPiece (minimum-token segmentation) does not beat BPE; pre-tokenization choices matter, and BPE is a good vocabulary initializer. [verified: arXiv:2402.18376] This kills "compression ratio" as HMTT's headline metric.
- **Rényi efficiency** (α = 2.5) correlated 0.78 with BLEU across MT tokenizers versus −0.32 for compressed length. [verified: arXiv:2306.16842] It is an MT result; its transfer to math/code LMs is unestablished. [inferred]
- **TokEval (Aug 2026)** is the closest prior art to a TFS replacement. Metrics beyond fertility include UTF-8 character-boundary integrity and *digit place-value boundary alignment*. Controlled pretraining varied only the tokenizer's training mix, pre-tokenization and algorithm; models were scored in bits per byte and on math and code. Information-theoretic metrics predicted language modelling (Spearman ρ up to 0.80); structure-sensitive metrics (digit and line-break handling) correlated with task accuracy. [verified: arXiv:2608.18062]
- **Code: pre-tokenization regex, size and data matter.** Dagan et al. ablate BPE code tokenizers for HumanEval/MBPP from scratch and from pretrained models; size, pre-tokenization regex and training data all affect speed, effective context and accuracy; switching a pretrained model's tokenizer pays off above ~50B fine-tuning tokens. [verified: arXiv:2402.01035]
- **Code: grammar misalignment.** TokDrift builds semantics-preserving rewrites that change only tokenization (whitespace, identifier naming). Across nine code LLMs (some >30B), minor formatting changes cause substantial behaviour shifts; the problem starts in early embeddings, where subword boundaries miss grammar token boundaries. Authors call for grammar-aware tokenization. [verified: arXiv:2510.14972]
- **Leading whitespace.** Under grammar-constrained output, formats whose tokens include leading whitespace improve accuracy 5–10%, most for small models. [verified: arXiv:2502.14969] A lossless HMTT must keep the GPT-style "space attached to the next word" convention, not strip spaces. [inferred]
- **LaTeX in the vocabulary.** Falcon-H1's report says the team revisited tokenization among other design choices [verified: arXiv:2507.22448]; a search summary of the full text says adding common LaTeX commands to the vocabulary gave a consistent improvement for a 1B model. [inferred: not in abstract; check §tokenizer of the report before citing]
- **arXiv-LaTeX small model.** A 1.36B model trained from raw arXiv LaTeX on 2×A100 reports that "tokenization impacts symbolic stability" and that preprocessing choices strongly affect usable token volume. [verified: arXiv:2602.17288]

### 2.2 Granularity, awareness and robustness

- **Token awareness.** BPE merges can obscure atomic reasoning units; CoT cannot recover what the tokenization hides; atomically aligned formats let small models beat larger ones on structured symbolic tasks. [verified: arXiv:2505.14178] This is HMTT's own foundation, and it argues for *finer* atoms in math (digits, single symbols), not coarser ones.
- **Models tolerate non-canonical splits and can gain from them.** Instruction-tuned models keep up to 93.4% of performance under random tokenizations and 90.8% under character-level. Character-level segmentation improves string manipulation and code understanding by up to +14%; right-aligned digit grouping improves large-number arithmetic by +33%. [verified: arXiv:2506.19004]
- **Stochastic segmentation in pretraining.** StochasTok randomly splits tokens during training and improves character counting, substring identification and math tasks, at little cost. [verified: arXiv:2506.01687] BPE-dropout-style regularization mitigates typo and format sensitivity. [verified: arXiv:2406.11687]
- **Non-canonical tokenizations carry signal.** Finding the most likely tokenization or the marginal is computationally hard, but aggregating non-canonical tokenizations improves benchmarks. [verified: arXiv:2408.08541] For evaluation, this means per-token log-likelihood of the canonical sequence is only a lower bound on the string probability. [inferred]

### 2.3 Vocabulary size

- **Optimal vocabulary grows with compute.** IsoFLOP fits on 33M–3B models: larger models deserve larger vocabularies; most LLMs are under-sized. [verified: arXiv:2407.13623] The converse matters for Ananta: a small from-scratch model on a laptop sits at the small end, where a large vocabulary wastes parameters on the embedding/unembedding and leaves rows under-trained. [inferred]
- **Decoupled input vocabularies.** Scaling only the *input* vocabulary (multi-gram embeddings) gives a log-linear loss improvement at no extra compute, matching double-sized baselines. [verified: arXiv:2501.16975] This suggests keeping the output vocabulary small (digit-level, atom-level) while adding cheap n-gram input embeddings. [inferred]
- **Under-trained tokens.** Tokens that are nearly absent in training ("glitch tokens") are common across models and detectable from weights. [verified: arXiv:2405.05417] Any atom reserved for a closed inventory (LaTeX commands, Lean notation) must be checked for occurrence counts in the actual corpus.
- **SuperBPE.** Superword merges across whitespace encode text with up to 33% fewer tokens at a 200k vocabulary, with 8B from-scratch models. [verified: arXiv:2503.13423] For a laptop-scale model with a 16–32k vocabulary this is a prose-only option; superwords must never cross an atom or region boundary in math/code. [inferred]

## 3. Byte-level and tokenizer-free models

### 3.1 Architectures

- **MegaByte**: fixed-size byte patches, a global model across patches and a local model within; competitive with subword models on long-context LM. [verified: arXiv:2305.07185]
- **SpaceByte**: a byte Transformer with larger blocks applied only after boundary bytes such as spaces; roughly matches tokenized Transformers at fixed compute. [verified: arXiv:2404.14408] Its "boundary byte" rule is brittle for math and code, where spaces do not mark units. [inferred]
- **MambaByte**: byte-level Mamba SSM, competitive with subword Transformers; speculative decoding with tokenized drafting gives 2.6× speedup. [verified: arXiv:2401.13660]
- **BLT (Byte Latent Transformer)**: patches segmented by next-byte entropy; first FLOP-controlled byte-level scaling study to 8B parameters and 4T bytes; matches tokenized LLMs at scale and scales better at fixed inference cost. [verified: arXiv:2412.09871] Search summaries of the full text say BLT starts worse than BPE at 1B and overtakes it near 7B. [inferred: not in abstract]
- **H-Net (dynamic chunking)**: learned, content-dependent segmentation trained end to end. Compute- and data-matched, a one-stage byte-level H-Net beats a strong BPE Transformer; two stages match a token Transformer twice its size; gains are larger for languages and modalities with weak tokenization heuristics (code, DNA, Chinese per the full abstract). [verified: arXiv:2507.07955] Follow-ups: H-Net++ for Persian (0.159 BPB reduction vs a BPE GPT-2) [verified: arXiv:2508.05628]; ATDC, a compression-ratio curriculum that stabilizes dynamic chunking [verified: arXiv:2605.30080].
- **AU-Net**: byte → word → multi-word pooling in an autoregressive U-Net; shallow hierarchies tie strong BPE baselines under compute control. [verified: arXiv:2506.14761]
- **T-FREE**: words embedded as sparse activations over character trigrams; >85% fewer embedding/head parameters at competitive performance. [verified: arXiv:2406.19223]

### 3.2 Byteification and distillation

- **Bolmo (Dec 2025)**: converts subword models into byte-level models in two stages with little extra training; competitive on standard benchmarks and strong on character-level tasks at 1B and 7B. [verified: arXiv:2512.15586]
- **Token→byte distillation**: two-stage recipe retains most of Llama/Qwen/OLMo teacher performance with ~125B bytes. [verified: arXiv:2602.01007]
- **Breaking the Token Ceiling (Sep 2026)**: ~1B models up to 1T bytes. Token models win at low FLOPs but plateau; byte models start worse and overtake with more compute; distilled byte models match distilled token models with one-sixth of the data. [verified: arXiv:2609.12303]

### 3.3 Does this suit a small model on a laptop?

- **The compute regime is the deciding variable, and a laptop is the low end.**
  - Compute-matched AR byte models converge toward BPE only with scale. [verified: arXiv:2605.12928]
  - At ~1B, token models win at low FLOPs. [verified: arXiv:2609.12303]
  - **Matched-twin at 350M / 10B bytes (Nov 2026):** byte-level 8k BPE beat a MegaByte-style byte-patch model in bits per byte by 5.2% overall, 6.1% on math and 9.3% on code (one seed, one size). The byte model won on CharBench (53.7% vs 40.0%). The same paper lists evaluation pitfalls that flipped conclusions: bits per token reported as bits per byte, inconsistent byte denominators, and context extrapolation past the BPE training context. [verified: arXiv:2611.31790]
- **H-Net is the exception**: its abstract reports a compute- and data-matched win for byte-level over BPE. [verified: arXiv:2507.07955] Its smallest configurations and training budgets are still well above what an M4 laptop trains in days, and dynamic chunking needs extra stabilization (ATDC). [inferred]
- **Throughput on an M4.** A byte model processes ~3–4× more positions per byte of text than a 16–32k BPE model; the hierarchical models recover this only with custom kernels (chunking, SSM layers) that are CUDA-first. On MPS/MLX this cost is paid in full. [inferred]
- **Conclusion for HMTT v2**: do not adopt a tokenizer-free architecture as the base. Keep a byte-level fallback inside the tokenizer (every byte has an ID, so nothing is ever `<unk>`), which gives the losslessness the byte models offer without the compute. Treat a small H-Net as a later ablation arm, scored in bits per byte against the same bytes. [inferred]

## 4. Tokenizer transfer and vocabulary extension

### 4.1 Methods

- **FOCUS**: initializes new-token embeddings as sparsemax combinations of overlapping tokens chosen by similarity in an auxiliary static embedding space; beats random init and earlier methods. [verified: arXiv:2305.14481]
- **Zero-shot tokenizer transfer (ZeTT)**: a hypernetwork predicts embeddings for any new tokenizer; prior heuristics are often at chance in this setting; close to original performance on cross-lingual and coding tasks with shorter sequences; the residual gap closes with <1B tokens of continued training. [verified: arXiv:2405.07883]
- **Dagan et al.**: specializing a pretrained model's tokenizer pays off when fine-tuning on >50B tokens (speed and effective context); also covers from-scratch code models. [verified: arXiv:2402.01035]
- **Cross-tokenizer distillation (ALM)**: approximate likelihood matching distils across fundamentally different tokenizers, including subword → byte transfer and *a maths-specialised teacher into a small general model with a different tokenizer*. [verified: arXiv:2503.20083]
- **OMP transplantation**: training-free; each new token is a sparse combination of shared anchor tokens; beats zero/mean init, WECHSEL, FOCUS and ZeTT zero-shot; **mismatched numerical tokenization schemes are a critical obstacle to preserving math reasoning**. [verified: arXiv:2506.06607]
- **TokAlign**: one-to-one token-ID alignment from co-occurrence, then progressive fine-tuning; recovers vanilla performance in ~5k steps. [verified: arXiv:2506.03523]
- **Dynamic tokenization retrofit**: batch-level merging plus a hypernetwork; up to 17% shorter sequences for Mistral-7B pre-fill with minimal loss. [verified: arXiv:2411.18553]
- **Continued BPE training (Dec 2025)**: extend a tokenizer by continuing the merge process rather than appending a separately trained vocabulary, which avoids unreachable or unused tokens; plus leaf-based pruning. [verified: arXiv:2512.03989]
- **In-place tokenizer expansion (Jul 2026)**: continue BPE merges so every new token has an exact decomposition into source tokens; copy carried-over rows; initialize new rows as the mean of their sub-tokens; two-stage adaptation (embeddings only, then full continued pretraining). The abstract notes that on compact models the embedding and LM-head matrices are a material share of per-token decode bandwidth, which is why on-device models ship small vocabularies. [verified: arXiv:2607.15232]
- **Initialization study (Aug 2026)**: >20 strategies for Hindi extension of a 30B-A3B model. Subword-composition methods beat vocabulary averaging and FOCUS-style external methods; input and output embeddings prefer different initializations; the best pipeline needs >6× fewer continued-pretraining steps than mean-all; initialization loss and initialization BPB are unreliable predictors of convergence. [verified: arXiv:2608.03494]

### 4.2 What this means for HMTT v2

- Ananta's target is now a from-scratch small model, so transfer is not the main path. It matters in three places. [inferred]
  1. **Growing the vocabulary between model versions.** Use continued BPE merges with exact decompositions and sub-token-mean initialization (2512.03989, 2607.15232), not a freshly trained vocabulary. This requires v2's merge list to be append-only and versioned. [inferred]
  2. **Distilling from a pretrained math or Lean model** with a different tokenizer. ALM (2503.20083) makes this possible without sharing a vocabulary. [inferred]
  3. **If Ananta ever moves to a pretrained base**, keep its tokenizer and add a few hundred atoms with subword-composition init, then decide by a short continued-pretraining probe (~50–500 steps), not by initialization loss (2608.03494). Make the number policy match the base's, since number-scheme mismatch is what breaks math under transfer (2506.06607). [inferred]
- The HMTT paper's protocol (swap in a new tokenizer with random embeddings, then SFT on ~10⁴ examples) is ruled out by every result in this section. [inferred]

## 5. Structure-aware tokenization (AST, LaTeX) and constrained decoding

### 5.1 Code structure

- **Structure enters through objectives more often than through vocabularies.** AST-T5 uses AST-aware segmentation and AST-aware span corruption on top of ordinary subword tokens; it beats similar-sized LMs, especially on code-to-code tasks (+2 EM Bugs2Fix, +3 EM Java→C#). [verified: arXiv:2401.03003] TreeDiff masks whole AST-node spans in diffusion LMs: +13.3% relative over random masking. [verified: arXiv:2508.01473]
- **Subword boundaries do not align with AST entities.** TokDrift traces formatting sensitivity to that misalignment and calls for grammar-aware tokenization. [verified: arXiv:2510.14972] TokenScope maps tokens to AST entities for analysis. [verified: arXiv:2607.01235; the non-alignment remark is from a search summary of the body — inferred]
- I found no 2024–2026 paper that trains an LM on a strictly AST-leaf-aligned vocabulary and shows a controlled downstream gain. [inferred: absence after three targeted searches; not proof]

### 5.2 LaTeX

- **AdaBPE (Oct 2026)**: BPE with frequency thresholds adapted by candidate length and by type (formal vs general), using LaTeX as the case; LaTeX command structure is largely independent of whitespace; consistent gains in encoding efficiency and downstream LM performance on domain content. [verified: arXiv:2610.32921]
- **TeXBLEU**: a BPE tokenizer trained on arXiv LaTeX underlies an evaluation metric for LaTeX expressions. [verified: arXiv:2409.06639]
- **Falcon-H1** adds common LaTeX commands to its vocabulary (see §2.1; the gain is from the report body, not the abstract). [inferred]
- **TokSuite (Dec 2025)**: fourteen otherwise-identical models with different off-the-shelf tokenizers, plus a robustness benchmark. [verified: arXiv:2512.20757] A search summary says LaTeX-style formatting and whitespace perturbations sharply cut math accuracy across tokenizers. [inferred: not in abstract]
- **Takeaway**: the usable evidence supports (a) keeping LaTeX control sequences as atoms (`\frac`, `\sqrt`, `\alpha`) because they are frequent, closed-class units, and (b) *not* fusing operands, braces or numbers into them. That is the opposite of HMTT v1's braced-group pre-tokens. [inferred]

### 5.3 Constrained decoding interacts with the vocabulary

- Constrained decoding that ignores subword alignment with the grammar significantly impairs accuracy; DOMINO aligns constraints with subwords at near-zero overhead. [verified: arXiv:2403.06988]
- Grammar-constrained decoding distorts the model's distribution; ASAp samples in proportion to the model's conditional given the grammar. [verified: arXiv:2405.21047]
- SynCode builds a DFA mask store from a CFG for sound and complete syntactic decoding (JSON, Python, Go). [verified: arXiv:2403.01632]
- **For HMTT v2's structured channel** this is the strongest argument for atom-aligned output tokens: if every token is a whole lexer atom (or a byte inside an unrecognized span), then the grammar's terminals are unions of tokens and the mask needs no "bridge token" handling. An RLS request grammar (polynomial terms, numerals, identifiers) is small enough to compile into such a mask. [inferred]

## 6. Evaluation in bits per byte

### 6.1 Why BPB

- An LM is a lossless compressor; compression gives a tokenizer-independent view of LM quality, scaling and tokenization. [verified: arXiv:2309.10668] Across 31 LLMs and 12 benchmarks (knowledge, code, math), benchmark scores correlate almost linearly with compression of external corpora. [verified: arXiv:2404.09937]
- Per-token perplexity is not comparable across tokenizers; tokenization lengths for the same content differ up to 15× across languages. [verified: arXiv:2305.15425] The same holds across HMTT variants that differ only in number policy. [inferred]
- TokEval scores its controlled pretraining in bits per byte, "a tokenizer-agnostic version of perplexity". [verified: arXiv:2608.18062]

### 6.2 How to compute it correctly

- **Definition.** BPB = (Σ over tokens of −log₂ p(token | prefix)) / (number of UTF-8 bytes of the *original* text scored). This is only valid if decode(encode(text)) == text, because otherwise the numerator scores a different string from the one in the denominator. HMTT v1 fails this precondition (0/5 round trips). [inferred]
- **Pitfalls that flipped conclusions in a 2026 matched-twin study:** bits per token reported as bits per byte; inconsistent byte denominators; context extrapolation past the BPE model's training context. The fix is to score identical byte ranges with matched-span sliding windows, and to use paired bootstrap CIs. [verified: arXiv:2611.31790]
- **Canonical vs marginal probability.** BPB from the canonical tokenization is an upper bound on the string's true code length (the marginal over tokenizations is higher-probability). [verified for the non-uniqueness and hardness of the marginal: arXiv:2408.08541] The gap is usually small. [verified: same abstract, "in most cases indistinguishable"] Report canonical BPB and say so. [inferred]
- **Tokenization bias at prompt boundaries.** BPE/MPE induce a next-byte sampling bias that more data cannot remove; exact byte-level probabilities can be recovered from a tokenized LM without retraining (18% FIM improvement). [verified: arXiv:2406.16829, arXiv:2410.09303] Relevant when HMTT prompts end mid-atom, for example a partial numeral. [inferred]
- **Fertility, compression and Rényi efficiency are diagnostics, not objectives** (§2.1). Initialization loss and initialization BPB were unreliable predictors of convergence in vocabulary extension; a short training probe was reliable. [verified: arXiv:2608.03494]

### 6.3 Per-domain BPB is the unit of comparison

- The 350M matched-twin study reports BPB separately for text, code and math, and the gaps differed (4.9%, 9.3%, 6.1%). [verified: arXiv:2611.31790] HMTT's thesis is domain-specific, so a single pooled BPB would hide exactly the effect it claims. [inferred]

## 7. Tokenizers for formal languages (Lean)

- **The literature has no controlled Lean tokenization study.** Two arXiv searches and one extended web search found none for 2024–2026. Provers inherit the tokenizer of whatever base model they fine-tune. [inferred: absence of evidence]
- **LeanDojo / ReProver** is cheap (one GPU-week) and open; its benchmark has 98,734 Mathlib theorems with a novel-premise split. [verified: arXiv:2306.15626] The paper's body says ByT5 (byte-level) was chosen because Lean's heavy Unicode use is awkward for T5's tokenizer, and suggests customized or tokenizer-free models. [inferred: from the full text via search, not the abstract]
- **NanoProof (Oct 2026)**: an end-to-end reproducible, from-scratch Lean 4 prover. 50.8% pass@16 on miniF2F-test at ~90× less compute than HTPS and ~7× less than ABEL. [verified: arXiv:2610.11605] Its body reportedly uses the GPT-2 tokenizer extended with dedicated tokens for symbols occurring ≥1,000 times in Mathlib. [inferred: search summary of the HTML; check before citing] This is the closest precedent for Ananta: a small from-scratch model, a general BPE, plus a frequency-thresholded closed inventory of formal symbols.
- **LeanTree** factorizes Lean 4 proof states into independent branches for white-box search, reducing context. [verified: arXiv:2507.14722] **Lean world models (Dec 2026)** train provers to predict goal states and error messages along with tactics; +5.2 points pass@32 on miniF2F at 8B. [verified: arXiv:2612.34760] Both make goal-state text (`⊢`, hypotheses `h : …`, `∀ x ∈ s,`) a large share of training tokens, so the tokenizer must handle Lean's Unicode notation compactly and losslessly. [inferred]
- **Lean-specific hazards for a tokenizer** [inferred]:
  - Lean notation is user-extensible; the true lexer depends on the open namespaces and notation in scope. A static pre-tokenizer can only approximate it, so it must fall back to bytes, never to `<unk>`.
  - Unicode identifiers and symbols (`α`, `ℝ`, `∑`, `≤`, `⁻¹`, `ᵀ`) are multi-byte; byte-level BPE without a symbol-aware pre-split will merge them unpredictably with neighbours.
  - Whitespace and indentation are syntactic in tactic blocks (like Python). Lossless whitespace spans are mandatory.
  - Names like `Nat.succ_le_of_lt` are long dotted identifiers; segmenting on `.` and `_` keeps premise names compositional and aids retrieval. That is a hypothesis to test, not an established result.
- **For Ananta specifically**: the near-term formal target is RLS (exact SOS certificates and proof trees over rational polynomials), not Lean. `formal/AnantaFormal` exists as a Lean project. A Lean region type should be designed into v2's region taxonomy now (cheap), with its atom inventory chosen by Mathlib frequency later. [inferred]

## 8. Recommendations for HMTT v2 (from-scratch small model, M4 laptop)

Everything in this section is **[inferred]**: it is my synthesis of §§1–7 and of `docs/research/papers/hmtt.md`, not a tested result. Each decision has a deciding experiment in §8.5.

### 8.1 Shape of v2: a typed, lossless atom stream

1. **The text channel is a sequence of token IDs whose concatenated decodings equal the input bytes exactly.** Byte-level BPE with a 256-byte base alphabet, so nothing is ever `<unk>`. Whitespace, delimiters (`$`, `\(`, fences, info strings), newlines and indentation are kept as tokens. `decode(encode(s)) == s` is a property test over fuzzed Unicode/Markdown/LaTeX/Python/Lean and is a release gate.
2. **One deterministic single-pass lexer** assigns every byte to a region (`prose`, `math`, `code:<lang>`, `lean`, `rls`) and an atom kind (`digit`, `latex_cmd`, `brace`, `operator`, `identifier`, `whitespace`, `delimiter`, `other`). Unrecognized spans fall back to `other` bytes, never to deletion.
3. **BPE merges never cross an atom boundary.** BPE learns only *within* atoms that are open-class (prose words with their leading space, code and Lean identifiers, string and comment bodies). Closed-class atoms (LaTeX control sequences, operators, Lean symbols) enter the vocabulary only if their corpus count clears a threshold (NanoProof-style ≥1,000 is a reasonable start; check rows with the under-trained-token test, arXiv:2405.05417). Below threshold they stay as bytes.
4. **The structured channel is per-token side information plus parsed objects.** Per token: region type, atom kind, digit index counted from the right within its number (Abacus/position-coupling style), bracket depth, and byte span. Per parsed span: exact value of numerals as a rational `[num, den]` (the format `src/ananta/rls/polynomial.py` already uses) and, for `rls` regions, the parsed request dict. The model consumes the per-token fields as added embeddings; RLS consumes the parsed objects directly, without re-parsing generated text.
5. **Merge list is append-only and versioned**, so later vocabulary growth uses continued BPE with exact decompositions and sub-token-mean init (arXiv:2512.03989, 2607.15232).

### 8.2 Number policy

- **Default: one token per digit, in every region and on both input and output.** Digits are an atom kind that BPE may not merge. `,` `.` `_` `e` `/` stay separate tokens. Evidence: base 10 beats base 10²/10³ from scratch (2409.17391); single digits best in small from-scratch models (2510.06824 body, 2411.03766 body); digit separators make carries learnable (2610.06605); output tokenization is what the model is actually trained on (2609.01386).
- **Model side: digit-position embeddings** (index from the right, i.e. significance) from the structured channel. This is the main lever for length generalization (2405.17399, 2405.20671, 2410.15787). It costs one small embedding table.
- **Fallback arm: right-to-left 3-digit chunks** (2402.14903, 2506.19004), adopted only if it matches single digits on the arithmetic probes and BPB within CI while saving meaningful sequence length on the real corpus.
- **Out of the text channel: xVal, FoNE, BitTokens.** They are not lossless over surface forms (`1.50` vs `1.5`) and are approximate for large rationals, while RLS needs exact rationals. If wanted, the exact value goes in the structured channel, not as a replacement token.
- **Synthetic arithmetic data uses reversed (least-significant-first) answers only as an ablation**, because it changes the surface text; the structured channel's right-indexed digit position gives the model the same significance information without altering the text.

### 8.3 Vocabulary size

- **Range: 8k–32k; start at 16k.** Reasons: the optimal vocabulary shrinks with compute (2407.13623); on compact models the embedding and LM head are a material share of parameters and decode bandwidth (2607.15232); at 350M an 8k byte-level BPE already beat a byte-patch model on code and math BPB (2611.31790); single-digit numbers and a closed atom inventory remove the main pressures that push vocabularies past 100k. For a d=512 model with tied embeddings, 16k rows cost ~8M parameters, 32k ~16M; at 30–60M total parameters 32k is already a third of the model or more.
- **Cheap capacity without a bigger output softmax**: if the sweep favours the top of the range, try a decoupled large *input* n-gram embedding with a small output vocabulary (2501.16975) before raising V.

### 8.4 Metrics that replace TFS

TFS is retired: its paper form scores a one-token-per-input tokenizer 1.0 and the code's form scores 1.0 for both one-token and one-token-per-character segmentations (hmtt.md §6.8). Replace it with a tokenizer report with these fields, each of which must fail on a known-bad tokenizer in a unit test:

| Metric | Definition | Role |
|---|---|---|
| Round-trip exactness | fraction of fuzzed and real documents with `decode(encode(s)) == s` | gate; must be 100% |
| Per-domain BPB | Σ −log₂ p / UTF-8 bytes of the original text, matched-span windows, per region type (prose, LaTeX, Python, Lean, RLS) | primary LM metric; paired bootstrap CIs (2611.31790) |
| Atom split rate | fraction of gold lexer atoms crossed by an internal token boundary, normalized by atom count | replaces TFS's "fragmentation" |
| Atom over-merge rate | fraction of tokens spanning >1 gold atom | the half TFS lacked; must be 0 by construction in v2 and is a regression check |
| Boundary P/R/F1 | token boundaries vs gold atom boundaries | single summary of the two above |
| Digit place-value alignment | fraction of number tokens whose boundaries fall at fixed significance positions (TokEval-style, 2608.18062) | 1.0 for single digits; distinguishes L2R from R2L chunks |
| Segmentation consistency | for each atom type, fraction of occurrences tokenized identically across contexts | catches context-dependent splits (leading-space variants are reported separately) |
| Fertility | tokens per byte, per region | cost and sequence-length budget, not quality (2310.08754, 2402.18376) |
| Under-trained rows | fraction of vocabulary rows with < k occurrences in the training corpus | vocabulary-size check (2405.05417) |
| Rényi efficiency (α = 2.5) | per 2306.16842 | diagnostic only |
| Task metrics | arithmetic exact match in-distribution and at 1.5–2× length; carry-position error profile; RLS-checkable output rate (generated `rls` spans that parse into a valid request); RLS verdict accuracy; MathCode-Syn pass rate | decide policies |

Every reported result states the numeric tokenization used (2609.01386).

### 8.5 Experiments that decide them

All arms share data order, optimizer, seeds and bytes seen; compare at matched bytes and matched FLOPs; ≥3 seeds; paired bootstrap 95% CIs. Model sizes are chosen to fit an M4 laptop in hours, not days: ~10–30M parameters, 0.2–1B training tokens. That size is an estimate; measure tokens/s on the actual machine (MLX or PyTorch MPS) before fixing budgets.

| # | Question | Arms | Decided by | Adopt rule |
|---|---|---|---|---|
| E0 | Is the tokenizer correct and are the metrics sane? (no training) | v2 tokenizer; GPT-4-style regex byte-BPE; HMTT v1; degenerate tokenizers (one token per document, one per byte) | round trip; every §8.4 intrinsic metric | v2 = 100% round trip; degenerate tokenizers must score worst on split or over-merge; blocks everything else |
| E1 | Number policy | single digit; R2L-3; L2R-3; whole numbers (v1) — × digit-position embedding on/off | arithmetic exact match (+, ×, multi-operand) at train length and 1.5–2× length; numeric-span BPB; carry error profile | single digit unless R2L-3 is within CI on both accuracy and numeric BPB while cutting total corpus tokens by ≥5% |
| E2 | Vocabulary size | 8k, 16k, 32k (same lexer, same number policy) | per-domain BPB at matched FLOPs; under-trained rows; tokens/s | smallest size within CI of the best per-domain BPB |
| E3 | Does region routing earn its keep? (HMTT's core thesis) | v2 lexer + atom-bounded BPE vs a plain GPT-4-style regex byte-BPE with the same digit rule and vocabulary size | LaTeX/Python/Lean BPB; MathCode-Syn; RLS-checkable rate | keep routing only if it wins on at least one structured domain without losing prose BPB beyond CI |
| E4 | Structured channel on the model side | token embedding only vs + region/atom-kind/depth/digit-position embeddings | same as E3, plus arithmetic length generalization | keep each field that helps; drop the rest |
| E5 | Stochastic segmentation | StochasTok-style random splits of prose/identifier tokens on vs off (2506.01687) | character-level probes, BPB | adopt if probe gains come at no BPB cost |
| E6 (later) | Tokenizer-free baseline | small byte-level H-Net at matched bytes | per-domain BPB, char probes, wall-clock on M4 | revisit only if it wins BPB at laptop compute |

Order: E0 → E1 and E2 (independent, can share runs) → E3 → E4 → E5. E6 waits until the token pipeline is stable.

### 8.6 What not to do

- Do not report compression ratio or fertility as quality.
- Do not compare per-token perplexity across tokenizers.
- Do not swap a pretrained model's tokenizer with random embeddings and fine-tune briefly (§4.2).
- Do not add a closed-atom token without checking its corpus count.
- Do not let BPE merge across region or atom boundaries, and do not let it merge digits.
