# Digest: "Ananta: A Self-Learning LLM for Symbolic and Scientific Reasoning"

| | |
| --- | --- |
| Source | `<local papers>/AnantaASelf-LearningLLMforSymbolicandScientificReasoning.pdf`, 7 pages, two-column LaTeX |
| Author | Priyam Ghosh is the sole author on the PDF. README.md cites it as "Ghosh et al." |
| Date | The title page says "12-03-2025". The PDF was created on 2025-06-06 (pdfTeX). The paper cites May 2025 AlphaEvolve sources [5, 6], so 12 March 2025 is too early. 3 December 2025 would postdate the file. The text was most likely written in early June 2025, the same week as the pipeline commits `f4ff9fa` through `edacfe1` (3–4 June 2025). |
| Public copy | ResearchGate publication 392438202, linked from README.md |
| Role among the four papers | The overview. HMTT, RLS and SLEB each have a separate paper. Going by their ResearchGate IDs, this is the earliest of the four. |
| Digest basis | All seven pages were read, using both text extraction and rendered page images, and both figures were viewed. The repo was checked at branch `codex/rls-exact-checker` (base `1031759`, plus uncommitted RLS work). I did not search the web about the author or the papers. I used a few external facts only as sanity checks, and they are marked **[ext]**. |
| Digest date | 2026-12-22 |

Blockquotes are verbatim from the paper, except that line-break hyphenation is undone and quotes are straightened. Everything outside blockquotes is assessment.

## Bottom line for the design lead

1. **No reported number was measured.** The Results section says so in parentheses: "the data curated are based on simulations and not real data". The repo agrees. The LoRA pipeline never produced a checkpoint, and commit `edacfe1` on 2025-06-04 reads "Haulting work cause not enough hardware limitation".
2. **The architecture is a block diagram plus prose.** The Symbolic Reasoner, Algorithm Generator, differentiable Memory Bank, "dedicated heads", "reasoning heads" and learned stop policy have no specified interface, loss, data or training signal.
3. **The recipe is worth keeping.** In order: curriculum, LoRA SFT, verification training, RL, then repeated fine-tuning on outputs "filtered for correctness". Algorithm 1 adds a propose → verify → revise loop. With a sound verifier (RLS), these map onto today's standard practice: verifier-in-the-loop search, expert iteration (STaR and rejection-sampling fine-tuning), and RL with verifiable rewards.
4. **The paper has no energy-based learning (SLEB), no ontology and no "Recursive Logic Subsystem".** Here, "recursive logic modeling" means iterative self-refinement at inference time. SLEB, the RLS name and the knowledge-update loop all come from later documents (§b11).
5. **The paper names its own weak point:** "Ananta still relies on heuristic reward models during RLHF; truly automated verification ... could further improve guarantees. Future work could integrate theorem provers or numeric solvers as internal critics." That future work is the author's current vision, and RLS v1 (`src/rls/`) is its first concrete piece.

## Thesis

Ananta is pitched as one ~10B-parameter decoder-only Transformer. The pretrained base is not named. It is adapted with LoRA and extended with three modules: a Symbolic Reasoner (algebra rules, equation consistency, unit analysis), an Algorithm Generator (code or pseudocode) and a differentiable Memory Bank of intermediate expressions. Together they are meant to let a single model "derive physical equations and generate algorithms from first principles" without the external evaluators AlphaEvolve relies on. Training has five phases:

1. Start from a general pretrained LLM.
2. LoRA SFT on math and physics corpora, ordered by a "symbolic curriculum" from easy to hard.
3. "Symbolic verification training" with "self-consistency objectives".
4. RLHF with PPO against a reward model that scores symbolic correctness and completeness.
5. Bootstrapping on earlier outputs that are filtered for correctness.

Inference is "recursive logic modeling": each output is fed back with the problem, intermediate results go to the Memory Bank, and a learned policy decides when to stop. Algorithm 1 formalizes this as propose → `VerifyStep` → accept or `AdjustPrompt`, repeated until convergence. A hybrid math-text tokenizer targets arithmetic tokenization failures, using digit or magnitude number tokens, distinct operator tokens and a `[MATH]` mode token. The paper claims large gains over GPT-4, PaLM 2 and DeepSeek-R1, but says those numbers are simulated.

## a. Section-by-section summary

| Section | Content |
| --- | --- |
| Abstract | Ananta "uniquely integrates self-supervised learning and reinforcement learning techniques". The key innovations are symbolic curriculum learning, recursive logic modeling and hybrid math-text tokenization. It is compared against DeepSeek-R1, AlphaEvolve and GPT-4, and is said to show "higher symbolic consistency and derivation completeness while maintaining competitive accuracy". |
| 1 Introduction | LLMs still fail at multi-step math and physics derivations, and Ananta adds "a symbolic logic engine for deriving formulas, and an algorithm generator". It restates the three innovations and lists the datasets (DeepMind Mathematics, GSM8K, MathQA, arXiv derivations) and baselines (GPT-4, DeepSeek-R1, AlphaEvolve). Contributions: (1) model and training strategy, (2) methods for curriculum, recursion and tokenization, (3) diagrams, pipeline and pseudocode, (4) "comprehensive experiments". |
| 2 Related work | Covers CoT [11] and self-consistency [12], RLHF/InstructGPT [10], DeepSeek-R1 [4] and AlphaEvolve [5, 6]. It contrasts AlphaEvolve's "automated evaluation to guide an LLM agent" with Ananta's goal of giving "a single model ... the intrinsic ability to derive solutions via internal logic modules". It also covers LoRA [9], curriculum learning [13] and number tokenization [8]. Metamath and HOList are named without citations. |
| 3.1 Architecture | Transformer core plus Symbolic Reasoner, Algorithm Generator and Memory Bank, with a hybrid embedding space, dedicated symbolic-syntax attention heads and LoRA in "reasoning heads". The rest of the core is frozen. Figure 1. |
| 3.2 Symbolic curriculum | Staged, easy-to-hard fine-tuning, with batches that interleave difficulty and shift toward harder problems over time. |
| 3.3 Recursive logic modeling | Iterative refinement. Each output is fed back with the problem, the Memory Bank stores intermediate results, and a learned policy decides when to stop. It refers to a "Figure ??" that does not exist. |
| 3.4 Hybrid tokenization | Numeric tokens (digits or magnitude tokens), distinct operator tokens and a `[MATH]` mode token. |
| 3.5 Training pipeline | Five phases: pretraining, SFT, symbolic verification training, RLHF/PPO and iteration. Figure 2 shows only three of them. |
| 3.6 Algorithm derivation module | Algorithm 1, the propose/verify/revise loop, with the `F = ma` → `m = F/a` example. |
| 4.1 Datasets | "DeepMind Mathematics (MATH)" (1053 test problems), GSM8K, MathQA, and a new benchmark of 500 physics derivations from arXiv. Claims "strict train/test splits". |
| 4.2 Baselines | GPT-4, "our implementation" of DeepSeek-R1-Zero and R1, AlphaEvolve ("Direct evaluation is not available") and PaLM 2. |
| 4.3 Metrics | Accuracy, symbolic consistency, derivation completeness, novel reasoning and efficiency. |
| 5 Results | Headline numbers (§c), followed by the simulation caveat. It refers to a "Table ??" that does not exist. |
| 6 Discussion | Ablation claims: curriculum "crucial", recursion −15%, tokenization +20%. Limitation: heuristic reward models. Future work: theorem provers and numeric solvers "as internal critics", and scaling. |
| 7 Conclusion | Claims "substantial gains" and that "All code, models, and data are made available". No links are given. |
| References | 13 entries. Errors are noted in §h. |

**Figures.** Both are raster images (1024×1536 px) with captions baked in.

- **Figure 1**, "High-level architecture of Ananta", has four rounded boxes. TRANSFORMER CORE sits at the top. SYMBOLIC REASONER and MEMORY BANK sit below it, each with an arrow pointing up into the core. ALGORITHMIC GENERATOR sits at the bottom, joined to both middle boxes by plain lines, and two curved arrows run from its sides back up into the core. No arrow leaves the core, so the figure does not show how the core invokes the modules. No tensors, tool-call format or interfaces are shown.
- **Figure 2**, "Overall training pipeline", has three stacked boxes: "Generic language pretraining" → "Domain-specific fine-tuning with symbolic curriculum" → "Reinforcement learning (RLHF with PPO)". It leaves out phase 3 (symbolic verification training) and phase 5 (iteration) from §3.5.

## b. Proposed architecture and training regime

### b1. Base model and adaptation

> The core is a standard pre-trained language model (e.g., a decoder-only Transformer with on the order of 10B parameters).

> The Transformer core uses a hybrid embedding space: textual tokens and mathematical tokens (numbers, operators, symbols) are embedded in a unified but structured manner (Section 3.4). The attention layers are shared but include dedicated heads that attend to symbolic syntax. During training, we freeze the majority of core weights and apply LoRA (Low-Rank Adaptation) layers in the reasoning heads, following Hu et al. [9], to efficiently adapt to math-intensive tasks.

The paper does not name a base model or give LoRA rank, targets or hyperparameters. The repo picked `deepseek-ai/deepseek-math-7b` (§e).

### b2. Reasoning modules (§3.1)

> **Symbolic Reasoner**: A module interfaced to the Transformer that enforces formal logic and physics constraints. It can apply algebraic manipulation rules, verify equation consistency, and perform unit analysis. During training, the model learns to invoke this reasoner for verification steps.

> **Algorithm Generator**: A code-generation subnetwork that outputs computational steps (in pseudocode or code) to solve problems. It allows Ananta to produce algorithms for tasks like numerical simulation or optimization, not just formulas.

> **Memory Bank**: A differentiable memory storing intermediate symbolic expressions and partial derivations. Recursive queries to this memory enable multi-step reasoning across the generation process.

### b3. Tokenizer (§3.4)

> Standard tokenization often treats numbers and math symbols as generic text, which can harm reasoning [8]. We adopt a hybrid strategy:
> - **Numeric tokens**: Each integer and common fraction symbol is tokenized into digits or magnitude tokens (e.g., powers of ten). We also experiment with digit-by-digit tokenization (similar to PaLM) vs. chunked tokenization (similar to GPT-4) as investigated by Singh and Strouse [8].
> - **Symbol tokens**: Mathematical operators and punctuation (e.g. +, −, ∫, =) each have distinct tokens.
> - **Math-mode context token**: We prefix mathematical expressions with a special token (e.g., [MATH]) to signal the model to switch parsing mode.
>
> This hybrid scheme reduces ambiguity between, e.g., the number '10' and the token sequence '1' '0', and encourages the model to learn arithmetic properties.

The paper does not choose between digit tokens and magnitude tokens. It says only that both are tried.

### b4. Curriculum (§3.2)

> Initially, the model is fine-tuned on simple math facts and linear algebra problems. Then it is exposed to progressively harder topics (e.g., polynomial solving, calculus). Each stage uses a dataset curated for its difficulty level. For instance, early stages use arithmetic problems from GSM8K and small algebraic tasks, followed by geometry and differential equations from adapted subsets of the MATH dataset [1]. In practice, training batches interleave tasks by difficulty, gradually shifting the distribution to higher complexity.

There is no difficulty measure, pacing function, stage length or mixing ratio.

### b5. Training phases (§3.5), including the self-supervised stage

> 1. **Pretraining**: Start from a general LLM pretrained on diverse web text and code, establishing language and basic reasoning skills.
> 2. **Supervised Fine-tuning (SFT)**: Fine-tune on math-specific corpora. This includes the DeepMind Mathematics dataset [1], GSM8K [2], MathQA [3], and collections of solved problems from arXiv and MITx. We also incorporate a small set of curated physics textbooks and derivation examples. LoRA adapters are enabled here to learn the specialized tasks efficiently [9].
> 3. **Symbolic Verification Training**: We train the symbolic reasoner via self-consistency objectives. For example, given a mathematical statement, the model must generate multiple solution steps and a verification proof. We use techniques like proof tracking and unit-checking to provide supervision.
> 4. **Reinforcement Learning**: Finally, we apply RLHF with Proximal Policy Optimization (PPO) to align Ananta's outputs with correct reasoning. A reward model scores solutions based on symbolic correctness and completeness. This mirrors the approach in InstructGPT [10] but focusing on reasoning.
> 5. **Iteration**: The process can iterate: outputs from an earlier Ananta model are collected, filtered for correctness, and used to further fine-tune (bootstrapping).

- **Self-supervised stage.** Phase 3 and Algorithm 1 (titled "Self-supervised equation derivation") are the only candidates. Neither defines a loss. "Self-consistency" [12] is a decoding method (majority vote over samples), not a training objective.
- **RL stage.** The reward comes from a reward model that "scores solutions based on symbolic correctness and completeness". The paper does not say how that model is trained or what data it uses. §6 calls it "heuristic". No verifier sits in the reward path. The only verifier in the paper is `VerifyStep` inside Algorithm 1.
- **Self-learning loop.** Phase 5 is filter-for-correctness then fine-tune, which is STaR, rejection-sampling fine-tuning or expert iteration under another name. The paper does not say what does the "filtering".

### b6. Inference: recursive logic modeling (§3.3) and Algorithm 1 (§3.6)

> Ananta's inference is iterative. Given an input problem, it generates an initial solution attempt, then recursively refines it. Concretely, after each generation step, the output (e.g., a partial derivation or proof step) is fed back into the model along with the original problem. The Memory Bank stores these intermediate results. The model uses a learned policy to decide when to terminate or continue reasoning.

> In each step, the model proposes a derivation d, which is checked for validity (e.g., algebraic simplification or physics law consistency). If valid, it is added to the current derivation; otherwise, the model revises its strategy. This loop continues until convergence. In practice, VerifyStep uses the symbolic reasoner to check algebraic manipulation or unit consistency. For example, if E contains a physics law F = ma, proposing d : m = F/a would be verified and accepted. This dynamic allows the LLM to learn to produce correct reasoning steps on its own, guided by symbolic checks.

```
Algorithm 1  Self-supervised equation derivation in Ananta
Require: Initial expression E0, domain knowledge rules R
Ensure:  Derived expression E* satisfying target property
 1: E ← E0
 2: while not Converged(E) do
 3:   d ← Ananta-LM.generate(E, R)      {Propose next step}
 4:   if VerifyStep(E, d, R) then
 5:     E ← E ∪ {d}                      {Accept valid derivation}
 6:   else
 7:     AdjustPrompt(E, d)               {Refine prompt or reasoning plan}
 8:   end if
 9: end while
10: return E
```

### b7. Evaluation targets (§4)

- **Datasets.** "DeepMind Mathematics (MATH)", described as "Olympiad-level ... algebra, geometry, and calculus", with a "full test set (1053 problems)". GSM8K (8.5K problems; final-answer accuracy plus intermediate-step correctness). MathQA (37K problems; test split; operation sequences and answers). Physics Symbolic Derivations (500 derivations extracted from arXiv and turned into step-by-step tasks). "We ensure no test data contamination by strict train/test splits."
- **Baselines.** GPT-4, DeepSeek-R1-Zero and R1 ("Our implementation"), AlphaEvolve ("We use descriptions ... Direct evaluation is not available") and PaLM 2.
- **Metrics (verbatim definitions):**
  - **Accuracy**: "Percentage of problems where the final answer is exactly correct (for math/physics)."
  - **Symbolic Consistency**: "For problems with known derivations, we check if each generated step is symbolically valid (e.g., algebraically equivalent transformations). We report the fraction of valid steps over total steps."
  - **Derivation Completeness**: "The proportion of ground-truth derivation steps that the model reproduces (in any order)."
  - **Novel Reasoning**: "For a subset of open-ended problems, we count the number of novel (not in training data) valid derivations or formulas discovered by the model."
  - **Efficiency**: "average length of solution and reasoning time".

### b8. Equations and algorithms

Algorithm 1 and the `F = ma` example are the only formal content. The paper gives no loss function, reward formula, energy, objective, hyperparameter or model size beyond "on the order of 10B".

### b9. Lineage to HMTT, RLS and SLEB

| Later component | Antecedent in this paper | What changed later |
| --- | --- | --- |
| **HMTT** (`HMTT/`) | §3.4 hybrid tokenization | The paper is about numbers: digit or magnitude tokens, operator tokens, a `[MATH]` mode token. HMTT as built is about LaTeX: region partitioning, atomic LaTeX commands, whole-number pre-tokens, constrained BPE and the TFS metric. It has no digit, magnitude or mode tokens (§e). |
| **RLS** (`src/rls/`) | Symbolic Reasoner, `VerifyStep`, "recursive logic modeling" | The paper never uses the name "Recursive Logic Subsystem". Its "recursive" means re-feeding outputs at inference. In the later RLS material (the journal summary of the RLS paper, and the RLS diagram in the image folder, Appendix A), "recursive" also covers a knowledge loop: autoformalization, knowledge-base updates and fine-tuning. RLS v1 is a sound, exact checker for one narrow domain, which in effect makes it a domain-specific `VerifyStep`. |
| **SLEB** (`EBSL-Engine/` is empty; a pilot lives in `experiments/sos_pilot/`) | Phase 5 iteration and "self-learning" in the title | The paper's self-learning is curriculum, RLHF/PPO and bootstrapping on filtered outputs. Energy functions, contrastive objectives and verifier-shaped energies appear only in the later SLEB paper. SLEB could serve as the learning rule for phase 5 or for search guidance. |
| Ontologies | None | The paper never mentions an ontology. "Domain knowledge rules R" in Algorithm 1 is the only hook. |

**Open design decision.** The paper's proposer is a large pretrained LLM. The current journal (`ANANTA_RESEARCH.md`, "Scope") says "No existing LLM supplies proposals, proof traces, labels, or verdicts in this experiment", and plans a small Transformer trained from random weights. The end-to-end design has to state which proposer, or proposers, sit inside the loop.

## c. Experiments and reported numbers

| Quantity | Ananta | GPT-4 | PaLM 2 | DeepSeek-R1 | Location |
| --- | ---: | ---: | ---: | ---: | --- |
| GSM8K accuracy | 84% | 70% | 75% | — | §5 |
| "MATH" final-answer accuracy | 45% | 28% | — | — | §5 |
| Symbolic consistency (valid / total steps) | 92% | 60% | — | 65% "step validity" (RL only) | §5 |
| Physics derivations "solved completely" | 60% | 30% | — | — | §5 |
| Derivation completeness | 85% | "around 50%" | — | — | §5, citing the missing "Table ??" |
| Novelty | not reported | — | — | "high novelty (it invented some unconventional steps)" | §5 |
| Ablation: remove recursion | "reduced accuracy by 15%" | | | | §6 |
| Ablation: special number tokenization | "increased arithmetic accuracy by 20%" | | | | §6 |
| Ablation: no curriculum | qualitative only: "often skipped steps or made algebraic errors" | | | | §6 |
| MathQA, Efficiency | no numbers | | | | §4 |
| AlphaEvolve | narrative only, from Nature News [6]: "discovered new algorithms (e.g., faster matrix multiplication) but requires external evaluators" | | | | §5 |

**How the numbers were obtained.** The paper says only this:

> These gains demonstrate Ananta's stronger grasp of formal reasoning, likely due to its curriculum and recursive modules ( the data curated are based on simulations and not real data as development of Ananta towards a self-learning model requires tremendous computational power which for is current unavailable. )

It gives no prompts, decoding settings, seeds, sample counts, training steps, hardware, confidence intervals, or test sets for the ablations. It does not say whether the ±15% and ±20% figures are absolute or relative.

**Sanity checks against public figures [ext].**

- The GPT-4 Technical Report, which is the paper's own reference [7], gives **92.0%** on GSM8K (5-shot CoT), not 70%.
- DeepSeekMath 7B (arXiv:2402.03300), the family the repo fine-tunes, reports **88.2% on GSM8K and 51.7% on MATH** for its RL variant. That is above the simulated "Ananta" figures, so any real Ananta result has to beat the untouched checkpoint it starts from.
- "1053 problems" matches neither candidate dataset. The Hendrycks MATH test set has 5,000 problems (MATH-500 has 500). DeepMind Mathematics ships about 10k test examples per module per split.

## d. Claims vs evidence

| Claim (location) | Evidence in paper | Evidence in repo | Verdict |
| --- | --- | --- | --- |
| A novel architecture with Symbolic Reasoner, Algorithm Generator and differentiable Memory Bank (abstract, §3.1) | Figure 1 boxes and prose | None of the three modules exists. RLS v1 is a narrow exact checker, not invoked by any model. | Proposal only |
| "Extensive experiments ... demonstrate" higher consistency and completeness (abstract, contribution 4) | Numbers in §5 | No checkpoint, no evaluation outputs | Contradicted by the paper's own caveat (simulated) |
| GSM8K 84% vs GPT-4 70% and PaLM 2 75% | Simulated | None | Unsupported. The GPT-4 baseline contradicts [7]. |
| "MATH" 45% vs GPT-4 28% (1053 problems) | Simulated | None | Unsupported. Which dataset is meant is unclear (§f). |
| Symbolic consistency 92% vs 60%, completeness 85% vs 50%, physics 60% vs 30% | Simulated | No step checker for free-text steps. No physics benchmark. | Unsupported. The metrics cannot be computed with anything that exists. |
| Recursion ablation −15%, tokenization +20%, curriculum "crucial" | Simulated or qualitative | No ablation code | Unsupported |
| "Our implementation of DeepSeek-R1-Zero ... and DeepSeek-R1" | None | None | Unsupported, and implausible under the stated lack of compute |
| "our model discovers formulas internally", unlike AlphaEvolve's external evaluators (§5) | Algorithm 1 depends on `VerifyStep`, which is an evaluator. §6 concedes "heuristic reward models". | — | Contradicted internally |
| Training uses LoRA, RLHF and PPO (abstract, §3.5) | Prose | LoRA SFT code only, never run to a checkpoint. No reward model, PPO or RL code. | Partly scaffolded (SFT only) |
| "We ensure no test data contamination by strict train/test splits" (§4.1) | Statement | `src/data/data_processor.py` writes DeepMind's `interpolate`/`extrapolate` test splits into the training JSON, and `evaluate_model.py` samples from that same file | Contradicted by the code |
| "All code, models, and data are made available" (§7) | No links | SFT and eval scaffolding only. No models, data, results or physics benchmark. | Not met |
| "Advances the state of the art in neural symbolic reasoning" (abstract) | None | None | Unsupported |

## e. Paper vs code

| Paper element | What exists | Gap or defect (verified unless noted) |
| --- | --- | --- |
| ~10B base LM (§3.1) | `configs/train_config.json` and all scripts use `deepseek-ai/deepseek-math-7b` | **That repo ID does not resolve.** The Hugging Face API returns 401 for it and 200 for `-base`, `-instruct` and `-rl` (checked 2026-12-22). |
| LoRA "in the reasoning heads", majority frozen | `src/training/train_ananta.py`: TRL `SFTTrainer`, 8-bit base, LoRA r=8, α=32, dropout 0.1 on `q_proj`/`v_proj` in every layer. `easy_train.py` is a variant on the plain HF `Trainer`. | No "reasoning heads". `--resume_from_checkpoint` is stored in config but never passed to `trainer.train()` (lines 374, 459–461). `BitsAndBytesConfig` gets `bnb_8bit_*` and `"nf8"` kwargs that do not exist and are ignored (lines 165–170). Dependencies are unpinned (`trl>=0.7.0`, `transformers>=4.35.0`), and the script uses APIs later removed or renamed (`DataCollatorForCompletionOnlyLM`, `SFTTrainer(tokenizer=, max_seq_length=, dataset_text_field=)`, `evaluation_strategy`). Not executed here because transformers and trl are not installed in `.venv`. |
| `easy_train.py` | Single-file trainer | It tokenizes with `return_tensors="pt"` and `padding=False` inside a batched `map` (lines 112–121), which raises on any batch with unequal lengths. The 90/10 split is sequential and unshuffled. `report_to=None` does not disable integrations in transformers v4. |
| Hybrid embedding / dedicated symbolic heads | None | — |
| Symbolic Reasoner and `VerifyStep` (§3.1, §3.6) | `src/rls/` (v1, protocol `ananta.rls.v1`) checks ∀x∈ℝⁿ p(x) ≥ 0 for rational polynomials. It handles weighted SOS certificates, rational counterexamples and append-only partial branches, with PROVED / REFUTED / UNKNOWN verdicts, rule IDs and residuals. 12/12 tests pass (`python3 -B -m unittest discover -s tests -p test_rls.py`, Python 3.14.7). | This is a sound `VerifyStep` for one domain only. It does no step-to-step algebraic equivalence, side conditions, units or physics, and no model invokes it. |
| Algorithm 1 loop | `experiments/sos_pilot/` uses a deterministic enumerator, a 2,784-parameter MLP energy scorer, greedy completion and an exact check. RLS `inspect_partial` supplies branch-level feedback. | No LM in the loop. `Converged`/`AdjustPrompt` have no counterpart. No traces are logged for learning. |
| Memory Bank | None. The journal proposes a non-differentiable verified-lemma library (`src/rls/library.py`). | — |
| Algorithm Generator | None. No code-execution sandbox. | — |
| Learned termination policy | None | — |
| Hybrid tokenizer (§3.4) | `HMTT/`: LaTeX-delimiter region partitioning, atomic LaTeX commands, constrained BPE and the TFS metric | (1) Numbers are whole pre-tokens in both NL and math regions: `\d+` in `nl_tokenizer.py` line 26, `math_tokenizer.py` lines 122–128. There are no digit or magnitude tokens. (2) Special tokens are only `<pad> <s> </s> <unk> <mask>` (`vocab_trainer.py` lines 36–42), so there is no `[MATH]` token. (3) Math is detected only by LaTeX delimiters (`partitioner.py` lines 36–49). The DeepMind-style "Solve -42\*r + 27\*c = -1167 and 130\*r + 4\*c = 372 for r." comes back as a single `nl` region, so HMTT's math path never sees the project's own training data. (4) The trainer does not use HMTT (no imports in `src/`). (5) The base model's tokenizer already splits digits: `deepseek-math-7b-base` `tokenizer.json` contains the pre-tokenizer `{"type": "Digits", "individual_digits": true}`. Swapping in HMTT would undo digit splitting and require vocabulary surgery. |
| Symbolic curriculum (§3.2) | None. Records carry a `difficulty` field equal to the source directory name. | `data_processor.py` writes `train-hard` → `medium` → `easy` → `extrapolate` → `interpolate`, which is the reverse of a curriculum, and both trainers shuffle. |
| SFT corpora (§3.5.2) | `src/data/`: three converters for DeepMind Mathematics only | No loaders for GSM8K, MathQA, arXiv, MITx or physics. Targets are **answers only**, because DeepMind provides no worked steps, yet the instruction says "step-by-step". The dataset was never processed successfully: `data_processing.log` from 2025-06-03 shows repeated "Dataset validation failed". |
| Verification training, reward model, PPO, iteration (§3.5.3–5) | None for any LM. The SOS pilot's hard-negative mining is a tiny analogue that uses an exhaustive teacher. | — |
| Benchmarks and metrics (§4) | `src/evaluation/evaluate_model.py`: regex numeric final-answer match and timing | It evaluates on the training file by default. Regex extraction: "The answer is 1/2" and "The answer is 1/3" both become `1`, `-2/3` and `1/3` both become `3`, polynomials collapse to their last constant, and True/False answers become `""`, which always scores wrong (replicated with the same regexes). In the saved summary JSON, `overall_accuracy` is always 0 (line 396 reads a key that is never written). Prompt headers differ from `easy_train.py` (Input/Response vs Problem/Solution). Sampling at T=0.1 makes results nondeterministic. No step-level, completeness, novelty or baseline evaluation. |
| Orchestration | `src/run_pipeline.py` | It calls bare filenames (`data_processor.py`, `train_ananta.py`, ...) with no working directory set. These paths have been stale since the November 2025 restructure. `tests/test_ananta.py` is an interactive demo that needs a checkpoint, not a unit test. |
| SLEB | `EBSL-Engine/` and `RSL/` are empty directories | Not part of this paper (§b9). |

## f. Technical problems, gaps and undefined pieces

**Evidence**

1. The results are simulated, but the abstract, contributions, Discussion ("Our experiments confirm ...") and Conclusion present them as measured. Nothing in the paper can be reused as a target or a baseline.
2. "Figure ??" (the recursive physics example) and "Table ??" (the key metrics) are unresolved references, so the table the results text describes does not exist.

**Verifier design**

3. **Learned or symbolic?** Phase 3 *trains* the symbolic reasoner, yet `VerifyStep` uses it as the validity oracle. A learned checker cannot give the guarantee the loop relies on, and a deterministic checker needs no training. Resolve this by making the oracle deterministic and sound (RLS) and keeping learned components (SLEB) as rankers and proposers only. A low energy or a high reward must never count as acceptance.
4. **Soundness of the example.** `F = ma` ⊢ `m = F/a` holds only when `a ≠ 0`. A sound `VerifyStep` has to emit that side condition as an obligation, not accept the step unconditionally. The same applies to domains, branch cuts (`sqrt`, `log`) and division. Unit analysis is necessary but not sufficient: the example is dimensionally consistent either way. "Physics law consistency" also depends on modeling assumptions that algebra cannot decide, so the checker needs an UNKNOWN outcome. RLS v1 already has the right verdict semantics.
5. **Algorithm 1 is underspecified:**
   - `Converged`, `AdjustPrompt`, `generate(E, R)` and the "target property" are all undefined.
   - There is no iteration or compute budget, so termination is not guaranteed.
   - `E` is typed both as an expression (`E0`) and as a set (`E ∪ {d}`), but a derivation is a sequence or DAG with dependencies.
   - Rejected steps and their diagnostics are not stored, so the same bad step can be proposed again.
   - Nothing in the loop updates weights. The claim that "the LLM [learns] to produce correct reasoning steps on its own" needs logged `(state, step, verdict)` triples and an explicit training rule.
6. **Two termination mechanisms.** §3.3 says "a learned policy", §3.6 says `Converged(E)`. Neither has a training signal.

**Architecture**

7. A "differentiable Memory Bank" conflicts with "freeze the majority of core weights + LoRA". It needs new read/write layers trained from scratch, and the paper defines neither the read/write operations nor how gradients flow. §3.3 already uses the context window as memory.
8. "Dedicated heads that attend to symbolic syntax", "hybrid embedding space" and "reasoning heads" all require changing the architecture of a pretrained model, and none is defined. LoRA acts on projection matrices, not on chosen heads.
9. The Algorithm Generator as a separate "subnetwork" is unnecessary, because the LM can emit code. The missing piece is an executor plus tests acting as a verifier.

**Tokenization**

10. Changing a pretrained model's tokenizer invalidates its embedding table. New tokens need resized embeddings trained via PEFT `modules_to_save` or trainable token indices, and plain LoRA does not cover them.
11. The "'10' vs '1' '0'" ambiguity argument contradicts digit-by-digit tokenization, where `10` *is* `1 0`. It only makes sense with magnitude or boundary tokens, which are not specified.
12. A `[MATH]` prefix needs a math detector. HMTT's detector misses plain-text math (§e).
13. The base model already splits digits, so the paper's numeric-token proposal is half satisfied before any work is done. Its value has to be shown by ablation, not assumed.

**Data and curriculum**

14. Dataset identity is confused. Reference [1] is titled "Measuring mathematical problem solving with the MATH dataset" (that is Hendrycks et al., 2021) but attributed to Saxton et al., 2019 (the DeepMind Mathematics dataset). §4.1 describes "DeepMind Mathematics (MATH)" as Olympiad-level with geometry; that description fits Hendrycks MATH. DeepMind Mathematics has no geometry or differential equations (its calculus module covers differentiation only), and Hendrycks MATH has no differential equations. So "geometry and differential equations from ... MATH [1]" (§3.2) fits neither dataset.
15. DeepMind Mathematics has final answers only. It cannot teach or score step-level behavior, which leaves symbolic consistency and completeness untestable on the main training set.
16. The arXiv physics benchmark has no extraction method, step segmentation or ground truth, and arXiv text is very likely in any base model's pretraining data. MITx and textbook corpora are unspecified, including licensing.
17. The curriculum has no difficulty metric or pacing function. Fixed curricula often give small gains (see Wu et al., §h), so it needs an ablation.

**RL stage**

18. RLHF with PPO needs a policy, a reference model, a critic and a reward model at once. That is multi-GPU work at 7–10B, against a repo tuned for an RTX 3050 (an 8-bit 7B model is about 7 GB of weights alone). The reward model's training data is undefined. §6 admits it is "heuristic", which invites reward hacking. A sound checker makes the reward model unnecessary: use the verdict as the reward (RLVR, with GRPO-style critic-free updates).

**Metrics and baselines**

19. **Symbolic consistency** requires turning free-text steps into formal statements (autoformalization), which the paper does not describe. It can also be gamed with many trivial valid steps, so it must be paired with final correctness and a false-acceptance rate.
20. **Derivation completeness** penalizes valid alternative routes and needs step alignment up to equivalence.
21. **Novelty** requires deduplication against training data, which is impossible for closed models and expensive for open ones.
22. **Physics "exactly correct"** needs both symbolic and unit equivalence.
23. **Baselines.** An "implementation" of R1-Zero and R1 is infeasible at the stated compute. AlphaEvolve is compared from descriptions only. GPT-4 is called "the largest public transformer model", but its size is undisclosed.

**Internal contradictions**

24. The paper claims internal discovery while depending on an evaluator (§d). Figure 2 shows three phases where the text has five. The abstract promises "pseudocode for ... algorithm derivation modules", but only equation derivation has pseudocode. The title-page date conflicts with the citations.

## g. Implementable elements, prioritized and mapped to modules

The module paths follow the journal's layout (`ANANTA_RESEARCH.md`, "Implementation order"). That journal says "Never create two independent verifier packages", so every checker below extends `src/rls/`.

| Priority | Element (paper origin) | Concrete form | Module | Evidence to advance |
| --- | --- | --- | --- | --- |
| P0 | Honest evaluation harness (§4.3 Accuracy and Efficiency) | Official held-out splits: DeepMind `interpolate`/`extrapolate`, GSM8K test, Hendrycks MATH or MATH-500. Exact answer equivalence instead of the numeric regex: rationals and polynomials via `src/rls/polynomial.py`, other expressions via SymPy. Per-module reports, fixed decoding settings, and logged seeds, revision and data hashes. Fix the `overall_accuracy` bug and the prompt mismatch. | `src/evaluation/` (e.g. `answers.py`, `benchmarks.py`) | Reproduce published scores for untouched `deepseek-math-7b-{base,instruct,rl}` (or a smaller open math model on local hardware) within tolerance before claiming any delta |
| P0 | Data hygiene (§4.1 "strict splits") | Exclude `interpolate`/`extrapolate` from training. Fix the model ID. Write JSONL with `module` and `difficulty` fields, deduplicate, and hash frozen test sets. | `src/data/`, `configs/` | Test-set hashes are disjoint from training. The processor runs end to end on the real DeepMind layout. |
| P1 | `VerifyStep` as RLS rule families (§3.1 Symbolic Reasoner, §3.6) | Step equivalence for algebraic rewrites, checked as exact rational/polynomial identities. Side-condition obligations (e.g. `a ≠ 0` for division) and domain tags. Dimension/unit checks for physics. Same verdict schema as v1 (PROVED/REFUTED/UNKNOWN, rule IDs, residuals). | `src/rls/` (e.g. `steps.py`, `units.py`, `rules.py`) | The `F = ma` case returns a conditional acceptance with obligation `a ≠ 0`. Corrupted steps are rejected. No false acceptances on a mutation suite. |
| P1 | Algorithm 1 as an explicit controller (§3.3, §3.6) | Proposer interface, so the pilot's enumerator, a small model or an LLM can plug in. `Converged` = verifier verdict or budget exhausted. `AdjustPrompt` = append structured diagnostics (rule, residual, counterexample). A visited set and branch states. Every proposal, verdict and cost is logged. | `src/sleb/search.py`, `src/sleb/state.py` (journal step 3) | Same budgets for all proposers. Verified-solve rate and checker-call counts reported. |
| P1 | Memory Bank → verified-fact store (§3.1) | Append-only, non-differentiable store of checked intermediate results and lemmas, with hypotheses, provenance and checker version. It is retrieved into context and is not trained end to end. | `src/rls/library.py` (journal step 5) | A removal experiment shows actual reuse. Revocation and invalidation tests pass. |
| P1 | Self-learning from verified traces (§3.5 phases 3–5) | (a) Expert iteration / STaR / RFT: sample k attempts, keep RLS-verified ones, run SFT (LoRA). (b) RL with the verifier verdict as reward (GRPO-style) in place of RLHF + PPO + reward model. (c) SLEB energy ranking trained on verifier-labeled pairs with the journal's pairwise logistic loss, used to guide search. | `src/training/` (e.g. `train_expert_iteration.py`), `src/sleb/energy.py`, `src/training/train_sleb.py` | Held-out verified-solve gains over frozen weights at matched sampling budget. False-acceptance rate stays at 0. |
| P1 | Adaptive curriculum (§3.2) | Buckets come from DeepMind `train-easy`/`medium`/`hard` × module. Sampling weight follows the current verifier pass rate, preferring problems with pass rate in (0, 1). This replaces fixed, hand-ordered stages. | `src/data/curriculum.py` | Ablation against uniform sampling at matched compute |
| P2 | Tokenization as an experiment, not an assumption (§3.4) | Ablation: (a) base tokenizer, which already splits digits; (b) plus HMTT region/mode special tokens (`[MATH]`) with trainable embeddings; (c) HMTT vocabulary only for a from-scratch small model. First, extend HMTT's partitioner to detect plain-text math. | `HMTT/preprocessing/partitioner.py`, `src/evaluation/` | Arithmetic and DeepMind-module accuracy, not TFS alone |
| P2 | Algorithm Generator → code + sandboxed execution as a verifier (§3.1) | The LM emits code, a sandbox runs it against tests or reference values, and the outcome is reported through the RLS verdict schema | `src/rls/` backend + `src/evaluation/` | Reported separately from symbolic checks |
| P3 | Physics derivations benchmark (§4.1) | Start from generator-built derivations where every step can be checked (symbolic identities with units). Attempt arXiv extraction only once autoformalization is measured on its own. | `src/data/physics.py` (new) | Every gold step passes `VerifyStep` |
| Drop or defer | Differentiable memory, dedicated symbolic attention heads, "reasoning-head" LoRA, a learned stop policy, a code subnetwork | Unspecified, costly, and in conflict with a frozen pretrained core. Covered by the items above. | — | Revisit only once a measured bottleneck points to them |
| Drop | RLHF with a heuristic reward model, comparisons "from descriptions", derivation-completeness and novelty metrics as defined | These are replaced by verifier rewards, reproducible open baselines at matched compute, and step validity paired with final correctness and false-acceptance rate | — | — |

**Summary of the mapping.** Keep the paper's loop shape: propose → check → revise → learn from checked outcomes. Replace every learned or heuristic judge in it with RLS verdicts, and confine learning (LoRA SFT, RLVR, SLEB energy) to proposing and ranking.

## h. Cited works worth following up

From the paper's reference list:

| Ref | Work | Why it matters | Note |
| --- | --- | --- | --- |
| [1] | Saxton et al., "Analysing Mathematical Reasoning Abilities of Neural Models", ICLR 2019 (arXiv:1904.01557): the DeepMind Mathematics dataset | The repo's only data source. It has official `interpolate`/`extrapolate` test splits and module structure usable as curriculum buckets. | The paper's entry uses the Hendrycks MATH title and venue. Cite **both**: Hendrycks et al., "Measuring Mathematical Problem Solving With the MATH Dataset", NeurIPS 2021 (arXiv:2103.03874). |
| [2] | Cobbe et al., "Training Verifiers to Solve Math Word Problems" (GSM8K), arXiv:2110.14168 | The original paper is about *verifiers* reranking samples, which is directly relevant to RLS-in-the-loop | — |
| [3] | Amini et al., MathQA, arXiv:1905.13319 | Operation programs are executable, which makes them a natural fit for the Algorithm Generator and for execution-based checks | — |
| [4] | DeepSeek-R1, arXiv:2501.12948 | Large-scale RL with rule-based (verifiable) rewards, and the R1-Zero vs R1 contrast | Usually cited as DeepSeek-AI (Guo et al.), not "W. Liang et al." |
| [5, 6] | AlphaEvolve (DeepMind blog; Nature News, May 2025) | An evaluator-driven LLM search loop, structurally the same as Algorithm 1 | — |
| [8] | Singh & Strouse, "Tokenization counts", arXiv:2402.14903 | Direction of number tokenization (right-to-left vs left-to-right) changes arithmetic accuracy. It is the basis for the P2 tokenizer ablation. | — |
| [9] | LoRA, arXiv:2106.09685 | Already used | — |
| [10] | InstructGPT, NeurIPS 2022 | The RLHF/PPO recipe the paper copies | Superseded for this use case by verifiable rewards |
| [11, 12] | Chain-of-thought (arXiv:2201.11903); self-consistency (arXiv:2203.11171) | Self-consistency is a decoding baseline, not a training objective (§f) | — |
| [13] | Bengio et al., "Curriculum learning", ICML 2009 | Basis for §3.2 | Pair it with Wu, Dyer & Neyshabur, "When Do Curricula Work?", ICLR 2021 |

Uncited works the paper relies on implicitly (identifiers from memory **[ext]**; check before citing):

- **Self-improvement on filtered outputs (phase 5):**
  - STaR, arXiv:2203.14465
  - Rejection-sampling fine-tuning (Yuan et al.), arXiv:2308.01825
  - ReST, arXiv:2308.08998
  - ReST-EM, arXiv:2312.06585
  - Expert Iteration (Anthony et al.), arXiv:1705.08439
- **Verifiable rewards and critic-free RL (phase 4 replacement):**
  - DeepSeekMath / GRPO, arXiv:2402.03300 (also the repo's base model)
  - Tülu 3 (RLVR), arXiv:2411.15124
- **Step-level checking and rewards ("symbolic consistency"):**
  - Uesato et al., arXiv:2211.14275
  - "Let's Verify Step by Step", arXiv:2305.20050
  - Math-Shepherd, arXiv:2312.08935
- **Recursive refinement (§3.3):**
  - Self-Refine, arXiv:2303.17651
  - Reflexion, arXiv:2303.11366
  - Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet", arXiv:2310.01798. This is the key caveat: refinement without an external verifier is unreliable.
- **Tools and code as reasoner or generator:**
  - PAL, arXiv:2211.10435
  - Program of Thoughts, arXiv:2211.12588
  - ToRA, arXiv:2309.17452
  - Toolformer, arXiv:2302.04761
- **Neuro-symbolic precedent:** AlphaGeometry (Nature, 2024), which combines synthetic data with a symbolic deduction engine.
- **Number representation:**
  - xVal, arXiv:2310.02989
  - Abacus embeddings, arXiv:2405.17399
- **Memory (if the Memory Bank is ever pursued):**
  - Neural Turing Machines, arXiv:1410.5401
  - Memorizing Transformers, arXiv:2203.08913
- **Science-oriented LLMs:** Minerva, arXiv:2206.14858
- **Energy-based reasoning (bridge to SLEB):** EBT, arXiv:2507.02092, already in the journal's literature review

`ANANTA_RESEARCH.md` ("Domain choice and literature review") already covers more recent SOS, energy-based, ontology and formal-proof work. This list does not repeat it.

## Appendix A: image folder `<local papers>/`

| File | Content | Architecture-relevant? |
| --- | --- | --- |
| `Gemini_Generated_Image_xz7gx4xz7gx4xz7g.png` | **"Recursive Logic Subsystem (RLS) Architecture: Dual Feedback for Autonomous Scientific Discovery".** "Generative LLM (Proposer)" → "Formal Logic Engine (Verifier)". The top arc is labeled "Propose: Hypothesis, Reasoning Chain, Synthetic Data". The return arc from verifier to proposer passes through "Autoformalization (Knowledge Update)" and is labeled "Feedback: Validity, Error Type" and "Verify & Feedback". On the right, the verifier feeds "Formal Logic Engic Base" [sic, probably "knowledge base"] → "Verifiability, Error Type", with an incoming arrow labeled "Fine-tuning & (Knowledge Update)". The base reads "Autonomous Scientific Discovery Loop". AI-generated, with typos. | **Yes.** It is the later RLS concept. The two feedback loops are (1) per-attempt validity and error-type feedback to the proposer, i.e. Algorithm 1's `AdjustPrompt`, and (2) knowledge-base updates plus fine-tuning, i.e. phase 5 iteration with a growing verified knowledge store. This is the clearest picture of the author's current "verification refines the model" idea. |
| `Gemini_Generated_Image_o2dkb1o2dkb1o2dk.png` | AI-generated table, "Comparative Analysis of Advanced LLM Reasoning Frameworks", with columns Framework, Core Mechanism, Learning Paradigm, Reasoning Type and Verification Method. Rows: an unlabeled row, "Recursive Logic Subsystem (Hypothetical)", "Self-Evolving Curriculum (SEC)", "EvoCurr", "AgentCDM" and "Neuro-Symbolic Prover". The text is partly garbled and the rows look shifted. The unlabeled first row reads like the intended RLS entry: "Tightly coupled LLM (generator and formal logic engine in a feedback loop)", "Recursive Self-Improvement (synthetic data generation + dynamic knowledge base expansion)", "Internal, step-step formal verification via reasoner". | Partly. It shows how RLS was positioned against related work. The named frameworks (SEC, EvoCurr, AgentCDM) are worth checking in the RLS digest, but the image itself is not a reliable source. |
| `ChatGPT Image Sep 13, 2025, 05_11_21 PM.png` | "Catastrophic Error Propagation and Knowledge Corruption in a Misaligneed [sic] Recursive System": a chain of gears from "Initial Flaw" → "Misinterpreted Information" → "Distorted Data" → "Distorted Data" → "Corupted [sic] Knowledge", with feedback arrows back to the first gear | Conceptual risk diagram for the self-learning loop: an early false acceptance or bad axiom compounds through knowledge updates. This is why the oracle must be sound and why the knowledge store needs provenance and revocation (§g). |
| `Gemini_Generated_Image_2o4y1w2o4y1w2o4y.png` | A garbled variant of the gear diagram ("Craassstifice Pirowledge Corugation") | No. It is a draft. |
| `alogo.png`, `alogo (1).png`, `1748981332462.jpg` | Spiral logo (white on black, white on transparent) and a wide dark banner with the spiral | No. Branding. |
| `ChatGPT Image Aug 10, 2025, 12_53_55 AM.png` and `(1).png`, `X.png` | "Oro" wordmark (on white, and on a blue gradient) | No. Unrelated branding. |
| `Bupe.jpg`, `Visions of Grandeur.jpg` | Plain blue gradients | No |
| `_.jpeg` | Crop of the hands from Michelangelo's *Creation of Adam* | No |

The three Sep 13 2025 images match the period of the RLS paper and were probably made for it.

## Appendix B: checks run for this digest

All commands were run from the repo root unless noted. No repo files were modified apart from this digest.

- `python3 -B -m unittest discover -s tests -p test_rls.py`: 12 tests, OK (Python 3.14.7).
- HMTT partitioner, via `.venv/bin/python -B` calling `TextPartitioner().partition(...)`: the DeepMind-style problem gave one `nl` region. `"What is 10 + $\frac{1}{2}$?"` gave `nl` / `math` / `nl`.
- Hugging Face API (`/api/models/deepseek-ai/<id>`): `deepseek-math-7b` 401; `-base`, `-instruct` and `-rl` 200.
- `deepseek-math-7b-base` `tokenizer.json` was downloaded to the scratchpad and its pre-tokenizer sequence inspected: it includes `Digits(individual_digits=true)`.
- The `extract_numerical_answer` regexes from `evaluate_model.py` were copied into a standalone script and run on the sample answers quoted in §e.
- `git log`: pipeline commits 2025-06-03 to 06-04, ending with `edacfe1` "Haulting work cause not enough hardware limitation". `data_processing.log`: every run on 2025-06-03 ends in "Dataset validation failed".
