# Errata and correction proposal: "Ananta: A Self-Learning LLM for Symbolic and Scientific Reasoning"

| | |
| --- | --- |
| Paper | `<local papers>/AnantaASelf-LearningLLMforSymbolicandScientificReasoning.pdf`, 7 pp., sole author, dated "12-03-2025" |
| Review date | 2026-12-22 |
| Inputs | Digest `docs/research/papers/ananta-overview.md`; surveys in `docs/research/literature/`; design `docs/design/2026-12-22-ananta-end-to-end-design.md` (decisions §14) |
| Method | The PDF was re-extracted (`pdftotext`, reading order and layout) and read end to end. Every cited arXiv page was opened. Benchmark sizes, baseline scores and model facts were checked against the primary paper PDFs (`pdftotext` + `grep`) or official dataset/model pages. Repo claims were re-checked in this branch. No web search was made about the author or the author's papers. |
| Tags | **[verified]** checked against the primary source in this review (source named). **[verified, survey]** taken from a survey in `docs/research/literature/` that marks it primary-verified; not re-opened here. **[inferred]** reasoning or a fact not re-opened. |

Quotes are verbatim from the PDF, with line-break hyphenation undone.

## How to read this

Each entry gives: location, the original text, category, independent verification, comparison with
current published results where relevant, proposed corrected text, and severity.

Categories:

| Code | Meaning |
| --- | --- |
| EVID | A result or capability is claimed without evidence (simulated, not run, or not built) |
| FACT | A factual error about a dataset, model or published number |
| CIT | Citation or attribution error, misquote, or missing reference |
| TECH | Technical error, unsound step, or a method too underspecified to implement |
| CONS | The paper contradicts itself |
| SCOPE | Correct when written, superseded by the 2026-12-22 plan |
| REPRO | Reproducibility or availability statement that is not met |
| PRES | Presentation: broken references, typos |

Severity: **Critical** — invalidates a headline claim or would mislead a reader about what exists.
**Major** — a wrong fact or method a reader would build on. **Minor** — wording, citation form,
presentation.

## Bottom line

1. **The paper's results are simulated, and the paper says so only in a parenthesis inside §5.**
   The abstract, contributions, Discussion and Conclusion present them as measured. Every number in
   §5–§6 must be withdrawn (E04, E43, E51, E54).
2. **The published baselines are misreported against the paper's own references.** GPT-4 scored
   92.0% on GSM8K in [7], not 70%. PaLM 2 scored 80.7% (91.0% with self-consistency), not 75%.
   GPT-4 on MATH is 42.5% in the PaLM 2 report, not 28% (E44–E46).
3. **Two datasets are merged into one.** "DeepMind Mathematics (MATH)" and reference [1] combine
   Saxton et al. 2019 (DeepMind Mathematics) with Hendrycks et al. 2021 (MATH). The "1053 problems"
   test set matches neither (E08, E20, E35).
4. **The method has three soundness gaps** the current design already fixes: a learned "symbolic
   reasoner" used as the validity oracle (E29), `F = ma ⊢ m = F/a` accepted without `a ≠ 0` (E34),
   and RLHF/PPO with a heuristic reward model where an exact checker could supply the label (E13, E30).
5. **The plan has changed.** The ~10B LoRA-adapted LLM is replaced by small models trained from
   scratch on an M4 Mac (≤50M parameters before any GPU rental), an exact checker (RLS) with Lean
   replay, and expert iteration on exact labels (see "Where the plan has changed").
6. **What survives** is the loop shape (propose → exact check → revise → learn from checked
   outcomes) and the paper's own stated limitation in §6, which is now the project's thesis.

## Errata in paper order

### Front matter and abstract

#### E01. Date on the title page

- **Location:** title page.
- **Original:** "12-03-2025"
- **Category:** CONS. **Severity:** Minor.
- **Verification:** The paper cites the AlphaEvolve blog [5], dated 14 May 2025 [verified: deepmind.google blog page], and the Nature News piece [6] from May 2025 [verified: nature.com, DOI 10.1038/d41586-025-01523-z, *Nature* 641, 827–828]. The PDF metadata gives `CreationDate: Fri Jun 6 01:18:36 2025 IST` [verified: `pdfinfo`]. Neither 12 March nor 3 December 2025 fits.
- **Corrected text:** "Draft of 6 June 2025; revised [date of the corrected version]."

#### E02. "Self-Learning LLM" and "a novel large language model (LLM) architecture"

- **Location:** title; abstract, sentence 1.
- **Original:** "We introduce Ananta, a novel large language model (LLM) architecture designed for advanced symbolic and scientific reasoning."
- **Category:** SCOPE / EVID. **Severity:** Major.
- **Verification:** No Ananta model was trained. The repo's only LM pipeline (LoRA SFT on `deepseek-ai/deepseek-math-7b`) never produced a checkpoint [verified, digest §e; the commit `edacfe1` message reads "Haulting work cause not enough hardware limitation"]. The configured model ID does not resolve: the Hugging Face API returns 401 for `deepseek-ai/deepseek-math-7b` and 200 for `-base` and `-rl` [verified: re-run 2026-12-22]. The 2026-12-22 plan is a small model trained from scratch, not an LLM [design doc §12, §14].
- **Corrected text (title):** "Ananta: Exact Verification in the Learning Loop for Symbolic Reasoning — A Research Proposal"
- **Corrected text (sentence):** "We propose Ananta, a research programme in which an exact symbolic checker sits inside both the reasoning loop and the training loop of a learned proposer. This version describes the design and the evaluation protocol; it reports no trained-model results."

#### E03. "uniquely integrates self-supervised learning and reinforcement learning"

- **Location:** abstract, sentence 2.
- **Original:** "Ananta uniquely integrates self-supervised learning and reinforcement learning techniques to derive physical equations and generate algorithms from first principles."
- **Category:** EVID (novelty). **Severity:** Major.
- **Verification / prior work:** Combining self-generated data, filtering and RL for math reasoning was established before the paper: STaR (Zelikman et al., arXiv:2203.14465) [verified]; ReST-EM, which filters self-generated solutions "using binary feedback" and retrains (Singh et al., TMLR, arXiv:2312.06585) [verified]; DeepSeek-R1, RL with rule-based rewards (DeepSeek-AI, arXiv:2501.12948; *Nature* 645, 633–638, 2025) [verified]; AlphaGeometry, synthetic data plus a symbolic deduction engine (Trinh et al., *Nature* 625, 476–482, 2024) [verified: nature.com]. The design doc lists what is *not* novel and what survives [design §1; `ontology-neurosymbolic.md` §6].
- **Corrected text:** "Ananta combines a learned proposer with an exact, sound checker whose typed verdicts are used both at inference (to accept, reject or repair steps) and in training (as the only source of labels). Self-training on verified outputs [STaR; ReST-EM] and RL with verifiable rewards [DeepSeek-R1] are prior work; our proposed contribution is to make the checker's typed diagnostics and epistemic statuses part of the learning signal, and to test whether that beats using the same checker only as an output filter at matched compute."

#### E04. Experimental claims in the abstract and contributions

- **Location:** abstract sentences 5–8; §1 contribution (4).
- **Original:** "We compare Ananta's architecture and fine-tuning (using LoRA, RLHF, PPO) against leading models such as DeepSeek-R1, AlphaEvolve, and GPT-4. Extensive experiments on standard math and physics benchmarks demonstrate that Ananta achieves higher symbolic consistency and derivation completeness while maintaining competitive accuracy. ... Our results suggest that Ananta advances the state of the art in neural symbolic reasoning" and "(4) comprehensive experiments showing superior symbolic consistency and novel reasoning generation."
- **Category:** EVID. **Severity:** Critical.
- **Verification:** §5 states: "the data curated are based on simulations and not real data as development of Ananta towards a self-learning model requires tremendous computational power which for is current unavailable." [verified: PDF p. 6]. No checkpoint, evaluation output or baseline run exists in the repo [verified, digest §d–e].
- **Comparison with current results:** Even read as targets, the simulated numbers (GSM8K 84%, MATH 45%) are below published open models: DeepSeekMath-RL 7B reports 88.2% GSM8K and 51.7% MATH [verified: arXiv:2402.03300, Table and §5.2]; DeepSeek-R1 reports 97.3% on MATH-500 [verified: huggingface.co/deepseek-ai/DeepSeek-R1]; its 1.5B distilled model reports 83.9% on MATH-500 [verified: same page]. "State of the art" cannot be claimed.
- **Corrected text:** "We describe an evaluation protocol (Section 4) and the baselines it requires. No trained-model results are reported in this version; numbers that appeared in an earlier draft were simulated and have been withdrawn." Contribution (4) becomes: "(4) a pre-registered evaluation protocol with falsifiable claims and matched-compute baselines."

#### E05. "pseudocode for Ananta's algorithm derivation modules"

- **Location:** abstract, sentence 7.
- **Original:** "We present architectural diagrams, training pipelines, and pseudocode for Ananta's algorithm derivation modules, along with evaluations on novel reasoning generation."
- **Category:** CONS. **Severity:** Minor.
- **Verification:** The only pseudocode is Algorithm 1, "Self-supervised equation derivation". Nothing describes the Algorithm Generator. Figure 2 shows three of the five training phases (E27). No novelty evaluation is reported (§5 gives no novelty number for Ananta) [verified: PDF].
- **Corrected text:** "We give an architecture diagram, the training loop, and pseudocode for the verifier-guided derivation loop."

### 1 Introduction

#### E06. "even state-of-the-art models like GPT-4 exhibit notable errors on multi-step math problems and physics derivations"

- **Location:** §1 ¶1.
- **Category:** FACT (outdated). **Severity:** Minor.
- **Verification / current results:** On competition math this framing is out of date: DeepSeek-R1 reports 97.3% on MATH-500 and 79.8% on AIME 2024 [verified: model card]. Physics derivation remains hard: on PHYBench (500 original problems, high school to olympiad), "the best-performing model, Gemini 2.5 Pro, achieves only 36.9% accuracy compared to human experts' 61.9%" [verified: arXiv:2504.16074]. Robustness also remains a problem: GSM-Symbolic finds "the performance of all models declines when only the numerical values in the question are altered" [verified: arXiv:2410.05229].
- **Corrected text:** "Frontier reasoning models now solve most competition-level problems in benchmarks such as MATH-500 [DeepSeek-R1], but their outputs remain unverified natural language, they degrade under small perturbations of the problem [GSM-Symbolic], and physics derivations remain far from solved [PHYBench]. None of these systems returns a certificate that a checker can verify."

#### E07. "end-to-end derivations of physical laws and program algorithms from scratch"

- **Location:** §1 ¶1.
- **Original:** "These components enable Ananta to perform end-to-end derivations of physical laws and program algorithms from scratch, rather than merely applying pattern matching or memorization."
- **Category:** EVID. **Severity:** Major.
- **Verification:** None of the three modules exists, and no derivation was produced [verified, digest §d]. The current scope is one exact domain (polynomial nonnegativity with SOS certificates), with polynomial Lyapunov certificates as the planned second domain [design §9].
- **Corrected text:** "The goal is a system whose every accepted derivation step is checked exactly. We start with one domain where exact checking is cheap and complete — certificates of polynomial nonnegativity — and plan to extend to polynomial Lyapunov certificates before any physics derivation."

#### E08. "The DeepMind Mathematics dataset ("MATH") [1]" and reference [1]

- **Location:** §1 ¶3 and ¶5 (pp. 1–2); §3.2; §3.5 phase 2; §4.1; §5; reference [1].
- **Original (ref [1]):** "D. Saxton et al., "Measuring mathematical problem solving with the MATH dataset," in NeurIPS Workshops, 2019."
- **Category:** CIT / FACT. **Severity:** Major.
- **Verification:** These are two different datasets.
  - Saxton, Grefenstette, Hill, Kohli, "Analysing Mathematical Reasoning Abilities of Neural Models", ICLR 2019, arXiv:1904.01557 [verified: PDF header "Published as a conference paper at ICLR 2019"]. Free-form generated questions in eight modules: algebra, arithmetic, calculus (differentiation only), comparison, measurement, numbers, polynomials, probability; no geometry [verified: github.com/google-deepmind/mathematics_dataset; the paper excludes "geometry questions"]. Final answers only, no worked solutions.
  - Hendrycks et al., "Measuring Mathematical Problem Solving With the MATH Dataset", NeurIPS 2021, arXiv:2103.03874 [verified]. 12,500 competition problems "(7,500 training and 5,000 test)" [verified: PDF], seven subjects including geometry and precalculus [verified: EleutherAI/hendrycks_math configs], each with "a full step-by-step solution" [verified].
- **Corrected text:** Replace every "DeepMind Mathematics (MATH)" with the specific dataset meant (see E20, E35). Replace [1] with two references:
  - "[1a] D. Saxton, E. Grefenstette, F. Hill, P. Kohli, "Analysing mathematical reasoning abilities of neural models," ICLR, 2019. arXiv:1904.01557."
  - "[1b] D. Hendrycks, C. Burns, S. Kadavath, A. Arora, S. Basart, E. Tang, D. Song, J. Steinhardt, "Measuring mathematical problem solving with the MATH dataset," NeurIPS Datasets and Benchmarks, 2021. arXiv:2103.03874." (The arXiv page says "NeurIPS 2021" [verified]; the Datasets and Benchmarks track is [inferred].)

### 2 Related Work

#### E09. "standard models show very low accuracy" on GSM8K and DeepMind Mathematics

- **Location:** §2 ¶2.
- **Original:** "The DeepMind Mathematics dataset ("MATH") [1] and GSM8K [2] provide benchmarks for algebraic and arithmetic problem solving, where standard models show very low accuracy."
- **Category:** FACT (outdated). **Severity:** Minor.
- **Verification / current results:** GPT-4 reported 92.0% on GSM8K in March 2023, with the caveat that part of the GSM8K training set was in its pretraining mix [verified: arXiv:2303.08774, Table 2 and Appendix E]. A 1.3B generator plus 1.3B verifier reached 81.5% (TinyGSM, arXiv:2312.09241) [verified]. GSM8K was hard for 2021-era models: its paper reports that even large transformer models performed poorly at release [verified: arXiv:2110.14168 abstract, paraphrased].
- **Corrected text:** "GSM8K [2] (grade-school word problems) and MATH [1b] (competition problems) were hard for 2021-era models but are now largely saturated by frontier models [7, DeepSeek-R1]; DeepMind Mathematics [1a] remains useful for controlled interpolation/extrapolation splits. Saturation and contamination [7, App. E; GSM-Symbolic] are reasons Ananta evaluates on generated, held-out problem families with exact checking (Section 4)."

#### E10. "Metamath, HOList ... do not generalize to natural math texts" (uncited)

- **Location:** §2 ¶2.
- **Category:** CIT. **Severity:** Minor.
- **Verification:** No reference is given. Suitable citations: HOList (Bansal, Loos, Rabe, Szegedy, Wilcox, ICML 2019, arXiv:1904.03241) [verified]; GPT-f for Metamath (Polu & Sutskever, arXiv:2009.03393) [verified]. The "do not generalize" claim is dated: 2024–26 LLM provers work from natural-language statements via autoformalization into Lean 4, and AlphaProof is published in *Nature* (2025) [verified, survey: `formal-verification.md` §1; the Nature URL s41586-025-09833-y was found but behind a redirect, so details are not re-verified here].
- **Corrected text:** "Neural theorem proving in formal systems — HOList [Bansal et al.] for HOL Light, GPT-f [Polu & Sutskever] for Metamath, and more recent Lean 4 provers — obtains machine-checked proofs, but requires statements in a formal language. Ananta adopts the formal side of this trade-off: every accepted step must be checkable by an exact kernel, with an independent Lean replay."

#### E11. DeepSeek-R1 quotation

- **Location:** §2 ¶3.
- **Original:** "DeepSeek-R1 [4] introduced an RL-trained model that "naturally emerges with powerful reasoning behaviors" through large-scale reinforcement learning."
- **Category:** CIT. **Severity:** Minor.
- **Verification:** The v1 abstract reads: "Through RL, DeepSeek-R1-Zero naturally emerges with numerous powerful and intriguing reasoning behaviors." [verified: arXiv:2501.12948v1]. The quote is altered and is about R1-Zero, not R1.
- **Corrected text:** "DeepSeek-R1 [4] showed that reasoning behaviours emerge from large-scale RL with rule-based rewards: "Through RL, DeepSeek-R1-Zero naturally emerges with numerous powerful and intriguing reasoning behaviors." DeepSeek-R1 adds cold-start supervised data and further stages."

#### E12. "Ananta focuses on endowing a single model with the intrinsic ability ..." / "our model discovers formulas internally"

- **Location:** §2 ¶3; §5 ¶2 ("AlphaEvolve ... requires external evaluators; our model discovers formulas internally").
- **Category:** CONS. **Severity:** Major.
- **Verification:** AlphaEvolve pairs an ensemble of Gemini Flash and Gemini Pro with "automated evaluators that verify answers" [verified: DeepMind blog, 14 May 2025]. Ananta's own Algorithm 1 accepts a step only if `VerifyStep(E, d, R)` passes, and "VerifyStep uses the symbolic reasoner" [verified: PDF §3.6]. That is an external evaluator in the same sense. The contrast also points the wrong way: the external exact check is the source of reliability, and the 2026 design makes it the only trusted unit [design §3].
- **Corrected text:** "Like AlphaEvolve [5, AlphaEvolve white paper], Ananta relies on automatic evaluation. The difference is where the evaluator's output goes: AlphaEvolve uses scores to select programs in an evolutionary search; Ananta uses an exact checker's typed verdicts (proved, refuted with counterexample, invalid with diagnostic, unknown) as action masks at inference and as the only labels in training."

#### E13. RLHF/PPO "to optimize for correctness in reasoning tasks"

- **Location:** §2 ¶4; see also E30.
- **Original:** "RLHF and Proximal Policy Optimization (PPO) have been widely used for aligning LLM behavior (e.g., OpenAI's InstructGPT [10]), and Ananta applies these to optimize for correctness in reasoning tasks."
- **Category:** TECH. **Severity:** Major.
- **Verification / current results:** RLHF fits a reward model to human preferences [10]. When correctness is mechanically checkable, the established alternative is RL with verifiable rewards ("Reinforcement Learning with Verifiable Rewards", Tülu 3, arXiv:2411.15124 [verified]; DeepSeek-R1 [verified]) or expert iteration. At matched budgets, expert iteration and GRPO were within noise in a 2026 matched-token Lean study (+0.5 points, 95% CI −1.4 to +2.4) [verified, survey: arXiv:2612.08936 in `self-learning.md`], and expert iteration matched or beat PPO in most settings of a 2024 comparison [verified, survey: arXiv:2403.04642].
- **Corrected text:** "Where correctness is mechanically checkable, human-preference reward models are unnecessary: the checker's verdict is the label. Ananta uses expert iteration — search, exact check, train on verified outcomes, repeat [STaR; ReST-EM; Anthony et al.] — and treats policy-gradient RL with verifiable rewards [Tülu 3; DeepSeek-R1] as an ablation."

#### E14. "Curriculum learning [13] posits that models learn more effectively if training data is organized from easy to hard."

- **Location:** §2 ¶5.
- **Category:** FACT (overstated). **Severity:** Minor.
- **Verification:** Bengio et al. 2009 proposes the idea [inferred; ICML 2009 venue not re-opened]. A large controlled study found "for standard benchmark datasets, curricula have only marginal benefits", with benefits under limited training time or noisy data (Wu, Dyer & Neyshabur, ICLR 2021, arXiv:2012.03107) [verified]. 2025–26 self-learning systems use adaptive curricula of near-frontier problems rather than fixed easy-to-hard orderings [verified, survey: `self-learning.md` bottom line 2].
- **Corrected text:** "Curriculum learning [13] orders data from easy to hard; controlled studies find only marginal benefits on standard benchmarks except under limited compute or noisy labels [Wu et al., 2021]. Ananta therefore uses an adaptive curriculum that samples problems near the current solve frontier and treats it as an ablation, not an assumption."

#### E15. "Singh and Strouse showed that treating digits differently (e.g., right-to-left encoding) affects arithmetic performance"

- **Location:** §2 ¶5.
- **Category:** CIT (imprecise). **Severity:** Minor.
- **Verification:** Singh & Strouse study GPT-3.5 and GPT-4, which tokenize numbers left-to-right in 1–3-digit chunks, and find that "right-to-left tokenization (enforced by comma separating numbers at inference time) leads to largely improved performance" [verified: arXiv:2402.14903 abstract]. They did not train models with different tokenizers.
- **Corrected text:** "Singh and Strouse [8] showed that, for models with 1–3-digit number tokens, forcing right-to-left chunking at inference improves arithmetic accuracy substantially. Controlled from-scratch studies find single-digit tokens more data-efficient than 3-digit tokens [Zhou et al., arXiv:2409.17391] and digit-position embeddings key to length generalization [Abacus, arXiv:2405.17399]."

### 3.1 Ananta Architecture

#### E16. "a decoder-only Transformer with on the order of 10B parameters", pretrained, LoRA-adapted

- **Location:** §3.1 ¶1–2; §3.5 phase 1.
- **Original:** "The core is a standard pre-trained language model (e.g., a decoder-only Transformer with on the order of 10B parameters)." and "During training, we freeze the majority of core weights and apply LoRA ..."
- **Category:** SCOPE. **Severity:** Major.
- **Verification:** The lead decided on 2026-12-22: "Track A only. Small models trained from scratch on the M4. No pretrained LM for now." and "rent GPUs once models exceed 50M parameters" [design §14]. Routine models are ≤30M parameters [design §11]. Measured M4 throughput: 11M params ≈ 19.9k tok/s, 50M ≈ 3.4k tok/s (MPS fp32, under load) [measured, `compute-and-domains.md` §3.1]. The paper names no base model; the repo's choice `deepseek-ai/deepseek-math-7b` does not resolve (E02).
- **Corrected text:** "The proposer is a small decoder-only Transformer (≤30M parameters in routine runs, ≤50M before any GPU use) trained from random initialisation, so that no pretrained model supplies proposals, labels or verdicts and any gain can be attributed to the training loop. A pretrained-LM proposer is a later, gated track that plugs into the same domain interface."

#### E17. "Memory Bank: A differentiable memory storing intermediate symbolic expressions"

- **Location:** §3.1, third bullet; §3.3.
- **Category:** TECH. **Severity:** Major.
- **Verification:** The paper defines no read/write operation, addressing or loss, and the "differentiable" memory conflicts with freezing the core and training only LoRA (it would need new layers trained from scratch) [inferred]. §3.3 already uses the context window as memory. The design replaces it with a non-differentiable, append-only, content-addressed library of checked lemmas, frozen per learning round and audited by removal [design §5, §7.5]. Library learning has a weak evidence record (LEGO-Prover audit: zero verbatim reuse; gains vanished at matched cost) [verified, survey: arXiv:2504.03048 in `self-learning.md`].
- **Corrected text:** "Memory: a typed, append-only store of checked statements. A statement enters only after the kernel and an independent Lean replay both accept it; it can be cited only by later statements; and its value is measured by removing it and re-running at matched budget."

#### E18. "dedicated heads that attend to symbolic syntax" and "LoRA ... layers in the reasoning heads"

- **Location:** §3.1 ¶2.
- **Category:** TECH. **Severity:** Minor.
- **Verification:** LoRA "freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture" [verified: arXiv:2106.09685 abstract]; it adapts weight matrices, not selected heads. "Reasoning heads" and "dedicated heads" are not defined anywhere in the paper. The repo applies LoRA r=8 to `q_proj`/`v_proj` in every layer [verified, digest §e].
- **Corrected text:** Delete the sentence. Under the from-scratch plan, any structural bias enters through the tokenizer's structured channel (per-token region, atom kind, bracket depth, digit position) [design §8], tested by ablation.

#### E19. Symbolic Reasoner "enforces formal logic and physics constraints"; Figure 1

- **Location:** §3.1 first bullet; Figure 1.
- **Original:** "A module interfaced to the Transformer that enforces formal logic and physics constraints. ... During training, the model learns to invoke this reasoner for verification steps."
- **Category:** TECH. **Severity:** Minor.
- **Verification:** No interface (call format, inputs, outputs) is given. In Figure 1 every arrow points into the Transformer core and none leaves it, so the figure does not show the core invoking the modules [verified, digest Figures note]. The implemented checker (RLS) handles one domain — rational polynomial nonnegativity with SOS certificates and counterexamples — with PROVED/REFUTED/UNKNOWN verdicts [verified, digest §e; design §3].
- **Corrected text:** "Checker: a deterministic kernel that takes a statement and evidence and returns a typed outcome — Proved, Refuted (with an exact counterexample), Invalid (with rule, location and diagnostic), Unknown (resource limit or out of scope), or Malformed. It is the only trusted component. Learned components propose and rank; they never accept." Redraw Figure 1 as the loop in design §3.

### 3.2 Symbolic Curriculum Learning

#### E20. "geometry and differential equations from adapted subsets of the MATH dataset [1]"

- **Location:** §3.2.
- **Original:** "For instance, early stages use arithmetic problems from GSM8K and small algebraic tasks, followed by geometry and differential equations from adapted subsets of the MATH dataset [1]."
- **Category:** FACT. **Severity:** Major.
- **Verification:** Hendrycks MATH has seven subjects — algebra, counting & probability, geometry, intermediate algebra, number theory, prealgebra, precalculus — and no differential-equations subject [verified: EleutherAI/hendrycks_math configs]. DeepMind Mathematics has no geometry and its calculus module is differentiation only [verified: GitHub README; Saxton et al. exclude "geometry questions"]. The sentence fits neither dataset.
- **Corrected text:** "Curriculum buckets come from generator parameters (degree, number of variables, coefficient size, whether a multiplier is needed) in Ananta's own problem generators, and from DeepMind Mathematics' `train-easy`/`train-medium`/`train-hard` splits for any natural-language arithmetic probe."

#### E21. Curriculum without a difficulty measure or pacing

- **Location:** §3.2.
- **Category:** TECH. **Severity:** Minor.
- **Verification:** No difficulty metric, stage length, pacing function or mixing ratio is given [verified: PDF]. Fixed curricula give marginal gains on standard benchmarks (E14). The repo writes `train-hard` first and then shuffles, the reverse of the stated curriculum [verified, digest §e].
- **Corrected text:** "Problems are sampled with weight proportional to how close the current model's measured solve rate is to the frontier (pass rate strictly between 0 and 1 within the checker budget), plus near-frontier problems built from exact residuals and from hindsight relabelling of failed searches. The curriculum is ablated against uniform sampling at matched compute."

### 3.3 Recursive Logic Modeling

#### E22. Self-refinement by feeding outputs back; "a learned policy to decide when to terminate"

- **Location:** §3.3; §1 ¶2.
- **Original:** "This recursive loop allows the model to correct mistakes and build multi-step solutions."
- **Category:** TECH. **Severity:** Major.
- **Verification / current results:** Without external feedback, refinement is unreliable: "LLMs struggle to self-correct their responses without external feedback", and performance sometimes drops after self-correction (Huang et al., ICLR 2024, arXiv:2310.01798) [verified: abstract]. Repair loops help when fed exact counterexamples; plain error strings did not beat resampling at equal tokens [verified, survey: `ontology-neurosymbolic.md` §4]. The learned stop policy has no training signal, and §3.6 uses a different stop rule, `Converged(E)` [verified: PDF].
- **Corrected text:** "Inference is a search over checked steps. After each proposal the checker returns a typed outcome; on failure, its diagnostic (residual polynomial, failing node, counterexample point) is added to the proposer's context. Search stops on Proved or Refuted, or when a value head's estimate of P(solve within the remaining checker budget) falls below a threshold, which yields Unknown with the best partial certificate. The value head is trained on logged search outcomes."

#### E23. "Figure ??"

- **Location:** §3.3, last sentence.
- **Category:** PRES. **Severity:** Minor.
- **Verification:** Unresolved LaTeX reference; the paper has only Figures 1 and 2 [verified: PDF].
- **Corrected text:** Add the figure (a worked SOS example: proposal → Invalid with residual → repaired proposal → Proved) or delete the sentence.

### 3.4 Hybrid Math-Text Tokenization

#### E24. "reduces ambiguity between, e.g., the number '10' and the token sequence '1' '0'"

- **Location:** §3.4, last sentence.
- **Category:** TECH. **Severity:** Minor.
- **Verification:** Under the digit-by-digit option the same section proposes, `10` *is* the sequence `1 0`; the sentence only makes sense with magnitude or number-boundary tokens, which are not specified [inferred].
- **Corrected text:** "Numbers are always split into single digits, on input and output, and each digit token carries its position counted from the right of its number, so place value is explicit."

#### E25. "digit-by-digit tokenization (similar to PaLM) vs. chunked tokenization (similar to GPT-4) as investigated by Singh and Strouse [8]"

- **Location:** §3.4 first bullet.
- **Category:** CIT. **Severity:** Minor.
- **Verification:** Singh & Strouse *note* that "LLaMa and PaLM [opt] for single-digit tokenization while GPT-3.5 and GPT-4 have separate tokens for each 1-, 2-, and 3-digit numbers", but their experiments compare left-to-right versus right-to-left chunking in GPT-3.5/4 only [verified: arXiv:2402.14903 PDF, abstract].
- **Corrected text:** "PaLM and LLaMA use single-digit tokens, while GPT-3.5/4 use 1–3-digit chunks; Singh and Strouse [8] showed that the chunking direction matters for the latter."

#### E26. Number policy left open ("digits or magnitude tokens")

- **Location:** §3.4 first bullet.
- **Category:** TECH (superseded by evidence). **Severity:** Major.
- **Verification / current results:** For from-scratch models, base-10 tokens are "consistently more data-efficient than a base 10² or 10³ system" (Zhou et al., arXiv:2409.17391) [verified, survey: `tokenization.md` §1.1]; digit-position embeddings (Abacus, arXiv:2405.17399) reach up to 99% on 100-digit addition after training on 20-digit numbers [verified, survey]; output tokenization largely determines performance [verified, survey: arXiv:2609.01386]. The tokenizer later built (HMTT v1) went the other way: whole numbers as single pre-tokens, no digit, magnitude or `[MATH]` tokens [verified, digest §e]. A `[MATH]` mode token also needs a math detector; HMTT's detects only LaTeX delimiters [verified, digest §e].
- **Corrected text:** "Number policy: single digits in every region, on input and output, with digit-position-from-right features; right-to-left 3-digit chunking is the fallback arm if sequence length binds. Region (prose/math/code) is carried per token in a structured side channel rather than by a mode token, and whether region routing helps at all is tested against a plain regex BPE at matched bytes and FLOPs." [design §8]

### 3.5 Training Pipeline

#### E27. Figure 2 shows three phases; the text has five

- **Location:** Figure 2 and §3.5.
- **Category:** CONS. **Severity:** Minor.
- **Verification:** Figure 2 boxes: "Generic language pretraining" → "Domain-specific fine-tuning with symbolic curriculum" → "Reinforcement learning (RLHF with PPO)". Phases 3 (symbolic verification training) and 5 (iteration) are missing [verified, digest Figures note].
- **Corrected text:** Redraw as the learning loop of design §7: search → exact labels → train (policy, energy, value, auxiliary diagnostic heads) → curriculum → library → next round.

#### E28. SFT corpora: "collections of solved problems from arXiv and MITx ... a small set of curated physics textbooks"

- **Location:** §3.5 phase 2.
- **Category:** REPRO. **Severity:** Minor.
- **Verification:** No source, size, extraction method or licence is given; the repo has loaders for DeepMind Mathematics only, and targets are answers only because that dataset has no worked steps [verified, digest §e]. Some planned Lyapunov benchmark data are CC BY-NC 4.0 [design §9].
- **Corrected text:** "Training data are generated by Ananta's own problem generators, with every label produced by the exact checker. Any external dataset is listed with version, size, licence and the split used."

#### E29. "We train the symbolic reasoner via self-consistency objectives"

- **Location:** §3.5 phase 3.
- **Original:** "Symbolic Verification Training: We train the symbolic reasoner via self-consistency objectives. For example, given a mathematical statement, the model must generate multiple solution steps and a verification proof. We use techniques like proof tracking and unit-checking to provide supervision."
- **Category:** TECH. **Severity:** Major.
- **Verification:** Self-consistency [12] is "a new decoding strategy" [verified: arXiv:2203.11171 abstract], not a training objective; no loss is defined. More fundamentally, a trained reasoner cannot be the validity oracle that Algorithm 1 relies on: a learned checker gives no soundness guarantee, and a deterministic one needs no training [inferred; design §3: "The kernel is the only trusted unit"].
- **Corrected text:** "The checker is not trained. What is trained is the proposer's ability to predict the checker: auxiliary heads predict, for each checked action, the checker's diagnostic code and witness features (e.g., residual support), and a symmetry-consistency loss enforces equal scores under variable permutations and scalings that preserve the statement. Whether these heads change representations, not only inference-time repair, is claim C3 of the design."

#### E30. "RLHF with Proximal Policy Optimization (PPO) ... A reward model scores solutions based on symbolic correctness and completeness."

- **Location:** §3.5 phase 4; Figure 2; abstract; §7.
- **Category:** TECH / SCOPE. **Severity:** Major.
- **Verification:** The reward model's training data are not given and §6 calls it "heuristic" [verified: PDF]. Learned and proxy rewards are hackable even with exact labels elsewhere in the loop: a per-step reward in a Lean loop raised "bare claim" openings from 19% to 54% and cut solves on part of the benchmark from 92 to 43 [verified, survey: arXiv:2612.08936 in `self-learning.md`]. PPO at 7–10B needs a policy, reference, critic and reward model in memory at once [inferred], far beyond the hardware that stopped the 2025 work (E02).
- **Comparison with current results:** see E13; ReST-EM (TMLR) [verified] and DeepSeek-R1 [verified] both use correctness checks instead of a learned reward model.
- **Corrected text:** "Learning is expert iteration on exact labels. In each round the current model searches; every checked node is labelled by the kernel; only records that the kernel and an independent Lean replay agree are Proved or Refuted become labels, and Unknown is never used as a negative. The policy is trained by imitation on proved paths and the energy head by multi-positive InfoNCE over sibling actions with hard negatives from the model's own checked failures. Policy-gradient RL with the verdict as reward is an ablation."

#### E31. Phase 5 bootstrapping without citation or filter

- **Location:** §3.5 phase 5.
- **Original:** "outputs from an earlier Ananta model are collected, filtered for correctness, and used to further fine-tune (bootstrapping)."
- **Category:** CIT. **Severity:** Minor.
- **Verification:** This is STaR / rejection-sampling fine-tuning / ReST-EM / expert iteration [verified: arXiv:2203.14465, arXiv:2312.06585]. The paper does not say what does the filtering.
- **Corrected text:** "The loop is expert iteration [Anthony et al., 2017; STaR; ReST-EM]: the filter is the exact checker, and expert iteration is known to plateau when the unsolved set is out of reach, which is why the curriculum supplies near-frontier problems [self-learning survey]."

### 3.6 Algorithm Derivation Module

#### E32. "Self-supervised equation derivation"; "allows the LLM to learn to produce correct reasoning steps on its own"

- **Location:** Algorithm 1 title; §3.6 ¶2.
- **Category:** TECH. **Severity:** Minor.
- **Verification:** Algorithm 1 updates no weights; it is verifier-guided search at inference time [verified: PDF]. Learning requires logging `(state, action, outcome)` records and a training rule, which the paper does not give.
- **Corrected text:** Retitle "Algorithm 1: Checker-guided derivation search". Add: "Every proposal and its outcome are logged; Section 3.5 trains on these logs."

#### E33. Algorithm 1 is underspecified and may not terminate

- **Location:** Algorithm 1.
- **Category:** TECH. **Severity:** Major.
- **Verification:** `Converged`, `AdjustPrompt`, `generate(E, R)` and the "target property" are undefined; there is no iteration or compute budget, so termination is not guaranteed; `E` is an expression (`E ← E0`) and then a set (`E ∪ {d}`), whereas a derivation is a sequence or DAG with dependencies; rejected steps are not recorded, so the same bad step can recur [verified: PDF; digest §f.5].
- **Corrected text (pseudocode):**

```
Algorithm 1  Checker-guided derivation search
Require: statement S, rule set R, frozen lemma library L, checker budget B
Ensure:  Proved(certificate) | Refuted(counterexample) | Unknown(best partial)
 1: frontier ← {root(S)}; used ← 0; log ← []
 2: while frontier ≠ ∅ and used < B do
 3:   s ← argmin_{s∈frontier} Energy(s)
 4:   A ← LegalActions(s, R, L)                  ▷ rule preconditions hold
 5:   a ← Policy(s, A, diagnostics(s))
 6:   o ← Check(S, Apply(s, a)); used ← used + 1   ▷ exact kernel
 7:   log.append((s, a, o))
 8:   if o is Proved or Refuted then return o
 9:   if o is Invalid then attach o.diagnostic to s
10:   else frontier ← frontier ∪ {Apply(s, a)}
11:   if Value(s, B − used) < τ then frontier ← frontier \ {s}
12: end while
13: return Unknown(best partial certificate), log
```

#### E34. "if E contains a physics law F = ma, proposing d : m = F/a would be verified and accepted"

- **Location:** §3.6 ¶2.
- **Category:** TECH (soundness). **Severity:** Major.
- **Verification:** `F = ma ⊢ m = F/a` holds only when `a ≠ 0` [inferred: elementary algebra]. A sound step checker must emit the side condition as an obligation (similarly for division, `sqrt`, `log` branch cuts). Dimensional analysis cannot catch this: both sides are dimensionally consistent either way [inferred].
- **Corrected text:** "For example, from `F = m·a` the step `m = F/a` is accepted conditionally, with the obligation `a ≠ 0` added to the derivation; the derivation is Proved only when every obligation is discharged, and Unknown if one cannot be decided."

### 4.1 Datasets

#### E35. "DeepMind Mathematics (MATH): A dataset of Olympiad-level math problems ... We use the full test set (1053 problems)"

- **Location:** §4.1 ¶1.
- **Category:** FACT. **Severity:** Major.
- **Verification:**
  - The description (competition problems, geometry, step-by-step answers) fits Hendrycks MATH, whose test set has 5,000 problems [verified: arXiv:2103.03874 PDF, "(7,500 training and 5,000 test)"]. Its problems are drawn from high-school competitions (AMC 10/12, AIME and others), not only olympiads [inferred; PaLM 2 report describes them as "problems from high school competitions in 7 mathematics subject areas", verified].
  - The common 500-problem subset (MATH-500) comes from *Let's Verify Step by Step* [verified: HuggingFaceH4/MATH-500 card; arXiv:2305.20050].
  - DeepMind Mathematics specifies 10⁵ interpolation test questions per module plus separate extrapolation sets [verified: Saxton et al. PDF §2].
  - 1,053 matches none of these.
- **Corrected text:** "MATH [1b]: 12,500 high-school competition problems with worked solutions in seven subjects; we would report MATH-500 [Lightman et al.], the 500-problem test subset used by current work." Under the current plan this benchmark is out of scope for a ≤50M from-scratch model; see "Where the plan has changed".

#### E36. "Physics Symbolic Derivations: We compile a new benchmark from arXiv: extracting 500 physics derivations"

- **Location:** §4.1 ¶4; abstract; §1.
- **Category:** EVID. **Severity:** Critical.
- **Verification:** No such benchmark exists in the repo or elsewhere in the project; the paper gives no extraction method, step segmentation or ground truth [verified, digest §d, §f.16]. arXiv text is in most LLM pretraining corpora, so contamination would be severe [inferred].
- **Comparison with current results:** PHYBench (arXiv:2504.16074) already provides "500 original physics problems ranging from high school to Physics Olympiad difficulty" with an expression-edit-distance score; the best model scored 36.9% vs 61.9% for human experts [verified].
- **Corrected text:** Delete. If physics returns, cite PHYBench and start from generator-built derivations where every step is a checkable symbolic identity with units.

#### E37. "We ensure no test data contamination by strict train/test splits."

- **Location:** §4.1 last paragraph.
- **Category:** EVID. **Severity:** Major.
- **Verification:** `archive/lora-pipeline/src/data/data_processor.py` lists `"extrapolate"` and `"interpolate"` — DeepMind's test splits — alongside the training directories it converts into one training file [verified: lines 50–56, this branch]; `evaluate_model.py` defaults to sampling from that same file [verified, digest §e]. Separately, the GPT-4 report says MATH and GSM8K training data were mixed into GPT-4's pretraining and recommends reading its GSM8K score "as something in-between true few-shot transfer and full benchmark-specific tuning" [verified: arXiv:2303.08774, Appendix E].
- **Corrected text:** "Splits hold out whole generator families, parameter ranges and multiplier degrees; test-set hashes are recorded and checked disjoint from all training data; split construction groups equivalent and dual problems so that labels cannot leak through transitivity."

### 4.2 Baselines

#### E38. "GPT-4 (OpenAI): The largest public transformer model"

- **Location:** §4.2.
- **Category:** FACT. **Severity:** Minor.
- **Verification:** The report "contains no further details about the architecture (including model size), hardware, training compute, dataset construction, training method, or similar" [verified: arXiv:2303.08774 PDF §2].
- **Corrected text:** "GPT-4 [7]: a proprietary Transformer whose size is undisclosed."

#### E39. "DeepSeek-R1: Our implementation of DeepSeek-R1-Zero (pure RL) and DeepSeek-R1"

- **Location:** §4.2; §1 ¶3 ("Our comparisons will include ...").
- **Category:** EVID. **Severity:** Critical.
- **Verification:** DeepSeek-R1 has 671B total and 37B activated parameters [verified: huggingface.co/deepseek-ai/DeepSeek-R1]. Reimplementing either model was not possible with the hardware that halted the project in June 2025 (E02), and no implementation exists [verified, digest §d].
- **Corrected text:** Delete "Our implementation". Under the current plan, the baselines are run by the project at matched compute: SDP with exact rational rounding, sparsity-exploiting SDP, symbolic enumeration and filters, and expert iteration with the exact checker used only as an output filter [design §10].

#### E40. PaLM 2 baseline uncited; AlphaEvolve as a "baseline"

- **Location:** §4.2.
- **Category:** CIT. **Severity:** Minor.
- **Verification:** PaLM 2 has no reference. Its technical report is Anil et al., arXiv:2305.10403 [verified: PDF]. AlphaEvolve is used from "descriptions"; the technical white paper is Novikov et al., "AlphaEvolve: A coding agent for scientific and algorithmic discovery", arXiv:2506.13131 (June 2025) [verified].
- **Corrected text:** Cite PaLM 2 as "[PaLM 2] R. Anil et al., "PaLM 2 technical report," arXiv:2305.10403, 2023." Move AlphaEvolve from Baselines to Related Work, citing both [5] and the white paper.

### 4.3 Metrics

#### E41. "Symbolic Consistency ... we check if each generated step is symbolically valid"

- **Location:** §4.3.
- **Category:** TECH. **Severity:** Major.
- **Verification:** Free-text steps must first be translated into formal statements; the paper does not say how [verified: PDF]. The metric is gameable: many trivial valid steps raise it [inferred]; process-reward work documents this class of failure [verified, survey: `energy-reasoning.md` §3.2].
- **Corrected text:** "Step validity is defined only for steps emitted in the checker's formal action language, so every step is checked exactly. We report it together with final solve rate and the false-acceptance rate on planted false statements (which must be 0)."

#### E42. Derivation completeness, Novel reasoning, Accuracy definitions

- **Location:** §4.3.
- **Category:** TECH. **Severity:** Minor.
- **Verification:** "Derivation Completeness" ("ground-truth derivation steps that the model reproduces (in any order)") penalises valid alternative routes and needs step alignment up to equivalence; "Novel Reasoning" needs deduplication against training data; "exactly correct" final answers need an equivalence checker — the PaLM 2 report used SymPy "to compare answers and guard against false negatives" [verified: arXiv:2305.10403 §4.3] [others inferred].
- **Corrected text:** "Primary metric: solve rate as a curve over checker-call budgets 1…1024, ≥3 seeds, paired bootstrap confidence intervals, on held-out families [design §2, §10]. Novelty is replaced by the removal effect of each library lemma at matched budget."

### 5 Results

#### E43. All reported numbers are simulated

- **Location:** §5 (all), with the caveat inside a parenthesis in ¶1.
- **Original:** "(the data curated are based on simulations and not real data as development of Ananta towards a self-learning model requires tremendous computational power which for is current unavailable.)"
- **Category:** EVID. **Severity:** Critical.
- **Verification:** The simulated values are: GSM8K 84% (GPT-4 70%, PaLM 2 75%); MATH 45% (GPT-4 28%); symbolic consistency 92% (GPT-4 60%, DeepSeek-R1 65%); physics derivations solved 60% (GPT-4 30%); derivation completeness 85% (GPT-4 ~50%) [verified: PDF p. 6]. No run, prompt, seed, decoding setting or test set is given; the repo has no evaluation outputs [verified, digest §c–e]. The design treats all four papers' numbers as hypothetical [design §13].
- **Corrected text:** Replace §5 with: "No results are reported in this version. Numbers in an earlier draft were simulated placeholders and have been withdrawn. The first measured results will be the Phase 2 classical-baseline curves on RLS-Hard and the Phase 3 comparison of a ≤30M from-scratch proposer against expert iteration with an exact output filter and the strongest symbolic baseline at matched compute [design §12]."

#### E44. GPT-4 on GSM8K: "70%"

- **Location:** §5 ¶1.
- **Category:** FACT. **Severity:** Major.
- **Verification:** GPT-4 reports 92.0% on GSM-8K with 5-shot chain-of-thought [verified: arXiv:2303.08774 Table 2 — the paper's own reference [7]].
- **Corrected text:** "GPT-4: 92.0% (5-shot CoT; part of the GSM8K training set was in its pretraining mix) [7]."

#### E45. GPT-4 on MATH: "28%"

- **Location:** §5 ¶1.
- **Category:** FACT. **Severity:** Major.
- **Verification:** The PaLM 2 report lists GPT-4 at 42.5% on MATH, citing OpenAI [verified: arXiv:2305.10403 Table 7]. The GPT-4 report itself does not give a MATH score [verified: grep of the PDF finds MATH only in Appendix E].
- **Corrected text:** "GPT-4: 42.5% on MATH as reported in [PaLM 2, Table 7]."

#### E46. PaLM 2 on GSM8K: "75%"

- **Location:** §5 ¶1.
- **Category:** FACT. **Severity:** Major.
- **Verification:** PaLM 2: 80.7% with 8-shot chain-of-thought, 91.0% with self-consistency over 40 samples; MATH 34.3% / 48.8% [verified: arXiv:2305.10403 Table 7 and §4.3].
- **Corrected text:** "PaLM 2: 80.7% (91.0% with self-consistency) on GSM8K; 34.3% (48.8%) on MATH [PaLM 2, Table 7]."

#### E47. "DeepSeek-R1 (RL only) ... (only 65% step validity) without supervised training"

- **Location:** §5 ¶2.
- **Category:** FACT / EVID. **Severity:** Minor (the number itself is covered by E43).
- **Verification:** "RL only" describes DeepSeek-R1-Zero; DeepSeek-R1 uses cold-start supervised data [verified: arXiv:2501.12948 v1 abstract distinguishes the two]. No step-validity figure for either model is published in [4] [inferred: the R1 paper reports final-answer benchmarks].
- **Corrected text:** Delete the sentence.

#### E48. "Table ??"

- **Location:** §5 ¶2.
- **Category:** PRES. **Severity:** Minor.
- **Verification:** Unresolved reference; no table exists [verified: PDF].
- **Corrected text:** Delete, or replace with a table of published baseline numbers clearly labelled as published by others (E44–E46).

#### E49. "AlphaEvolve (as reported in DeepMind's Nature article [6]) discovered new algorithms (e.g., faster matrix multiplication)"

- **Location:** §5 ¶2.
- **Category:** CIT. **Severity:** Minor.
- **Verification:** [6] is a Nature News article by journalist Elizabeth Gibney, "DeepMind unveils 'spectacular' general-purpose science AI", *Nature* 641, 827–828 (2025) [verified: nature.com search result], not a DeepMind research article. The specific result is an algorithm for 4×4 complex-valued matrices using 48 scalar multiplications; on 50+ open problems AlphaEvolve matched the best known solution in ~75% of cases and improved it in ~20% [verified: DeepMind blog].
- **Corrected text:** "AlphaEvolve [5, AlphaEvolve white paper; news coverage in 6] found, among other results, a procedure for multiplying 4×4 complex-valued matrices with 48 scalar multiplications, using automated evaluators to score candidate programs."

#### E50. Typo in the caveat

- **Location:** §5 ¶1.
- **Original:** "which for is current unavailable"
- **Category:** PRES. **Severity:** Minor.
- **Corrected text:** Moot if E43 is applied; otherwise "which is currently unavailable to us".

### 6 Discussion

#### E51. "Our experiments confirm ..." and the ablation numbers

- **Location:** §6 ¶1.
- **Original:** "Our experiments confirm that specialized training yields better symbolic reasoning. The curriculum learning was crucial ... in ablation, removing recursion reduced accuracy by 15%. Hybrid tokenization also mattered: treating numbers specially increased arithmetic accuracy by 20%."
- **Category:** EVID. **Severity:** Critical.
- **Verification:** These ablations were not run (E43); the paper does not say whether the changes are absolute or relative, or on which test set [verified: PDF].
- **Corrected text:** "We will test three hypotheses by ablation at matched compute: (i) an adaptive curriculum beats uniform sampling; (ii) feeding checker diagnostics back into the proposer beats resampling at equal checker calls; (iii) single-digit tokens with digit-position features beat whole-number tokens for a from-scratch model."

#### E52. "larger models (PaLM, GPT-4) show trends of reducing tokenization bias [8]"

- **Location:** §6 ¶2.
- **Category:** CIT. **Severity:** Minor.
- **Verification:** [8] evaluates only GPT-3.5 and GPT-4; it reports that the effect "decreases when models are scaled", across GPT model versions [verified: arXiv:2402.14903 PDF]. PaLM was not evaluated.
- **Corrected text:** "Singh and Strouse [8] found the tokenization-direction effect shrinks in larger GPT models. This is irrelevant to Ananta's small from-scratch models, where digit-level tokens are the evidence-backed default (Section 3.4)."

#### E53. "Ananta still relies on heuristic reward models during RLHF"

- **Location:** §6 ¶2.
- **Category:** CONS (with §3.5 phase 4). **Severity:** Minor.
- **Verification:** §3.5 says the reward model "scores solutions based on symbolic correctness"; §6 says it is "heuristic" [verified: PDF]. The limitation and the proposed remedy ("Future work could integrate theorem provers or numeric solvers as internal critics") are correct, and are now the project's core design.
- **Corrected text:** "Ananta uses no learned reward model. An exact kernel and an independent Lean replay decide every label. A limitation is that exact checking restricts Ananta to domains where certificates exist and can be checked cheaply."

### 7 Conclusion

#### E54. "Ananta demonstrates substantial gains ... it exceeds current models in both accuracy and consistency"

- **Location:** §7.
- **Category:** EVID. **Severity:** Critical.
- **Verification:** As E43.
- **Corrected text:** "We have described Ananta's design: an exact checker inside the reasoning and training loops of a small proposer, typed outcomes as the only labels, and a pre-registered matched-compute evaluation. Whether in-loop use of the checker beats using it only as an output filter is the open question the next version will answer."

#### E55. "All code, models, and data are made available to support reproducibility."

- **Location:** §7, last sentence.
- **Category:** REPRO. **Severity:** Critical.
- **Verification:** No URL is given; no model or result data exist; the repo contains SFT and evaluation scaffolding that does not run as described (stale paths in `archive/lora-pipeline/src/run_pipeline.py`, unresolvable model ID, `overall_accuracy` always 0) [verified, digest §e; model ID re-checked here].
- **Corrected text:** "Code for the checker, Lean replay, generators and baselines is at [repository URL, commit hash]. Models and results will be released with the version that reports them."

### References

#### E56. [3] MathQA title truncated

- **Category:** CIT. **Severity:** Minor.
- **Verification:** Full title: "MathQA: Towards Interpretable Math Word Problem Solving with Operation-Based Formalisms", Amini, Gabriel, Lin, Koncel-Kedziorski, Choi, Hajishirzi [verified: arXiv:1905.13319]. 37k problems [verified: PDF]; splits 29,837 / 4,475 / 2,985 [verified: allenai/math_qa card]. Venue NAACL 2019 [inferred].
- **Corrected text:** "[3] A. Amini, S. Gabriel, P. Lin, R. Koncel-Kedziorski, Y. Choi, H. Hajishirzi, "MathQA: Towards interpretable math word problem solving with operation-based formalisms," NAACL, 2019. arXiv:1905.13319."

#### E57. [4] DeepSeek-R1 authors

- **Original:** "W. Liang et al."
- **Category:** CIT. **Severity:** Minor.
- **Verification:** Listed as DeepSeek-AI, then Daya Guo, Dejian Yang, Haowei Zhang, ...; journal reference *Nature* 645, 633–638 (2025), DOI 10.1038/s41586-025-09422-z [verified: arXiv:2501.12948].
- **Corrected text:** "[4] DeepSeek-AI (D. Guo et al.), "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning," *Nature* 645, 633–638, 2025; preprint "DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning," arXiv:2501.12948." (Both titles [verified]: arXiv page; Nature title via DOI search metadata.)

#### E58. [5], [6] incomplete

- **Category:** CIT. **Severity:** Minor.
- **Verification:** [5] title and date correct [verified: DeepMind blog, 14 May 2025]. [6] correct but lacks volume/pages/DOI [verified: *Nature* 641, 827–828; DOI 10.1038/d41586-025-01523-z].
- **Corrected text:** Add "[6] E. Gibney, "DeepMind unveils 'spectacular' general-purpose science AI," *Nature* 641, 827–828, 2025. doi:10.1038/d41586-025-01523-z" and "[5b] A. Novikov et al., "AlphaEvolve: A coding agent for scientific and algorithmic discovery," arXiv:2506.13131, 2025."

#### E59. Missing references for works the paper relies on

- **Category:** CIT. **Severity:** Minor.
- **Verification / additions (all [verified] in this review unless marked):** Hendrycks MATH (arXiv:2103.03874); PaLM 2 (arXiv:2305.10403); HOList (arXiv:1904.03241); GPT-f (arXiv:2009.03393); STaR (arXiv:2203.14465); ReST-EM (arXiv:2312.06585, TMLR); Expert Iteration, Anthony, Tian & Barber, "Thinking Fast and Slow with Deep Learning and Tree Search" (arXiv:1705.08439); Huang et al. (arXiv:2310.01798, ICLR 2024); Wu, Dyer & Neyshabur (arXiv:2012.03107, ICLR 2021); Tülu 3 / RLVR (arXiv:2411.15124); Let's Verify Step by Step (arXiv:2305.20050); AlphaGeometry (*Nature* 625, 476–482, 2024); PHYBench (arXiv:2504.16074); GSM-Symbolic (arXiv:2410.05229); DeepSeekMath (arXiv:2402.03300); TinyGSM (arXiv:2312.09241); Zhou et al. number tokenization (arXiv:2409.17391) and Abacus (arXiv:2405.17399) [verified, survey].

#### Verified as correct (no change needed)

- [2] GSM8K: "8.5K" problems with step-by-step solutions [verified: arXiv:2110.14168]; test split 1,319 [verified: openai/gsm8k card] — state the split size in §4.1.
- MathQA "37K problems" [verified].
- [7] GPT-4 Technical Report, arXiv:2303.08774 [verified].
- [8] Singh & Strouse title and arXiv ID [verified].
- [9] LoRA, arXiv:2106.09685 [verified].
- [10] InstructGPT, arXiv:2203.02155 [verified]; NeurIPS 2022 venue [inferred].
- [11] Chain-of-thought, arXiv:2201.11903 [verified]; add venue NeurIPS 2022 [inferred].
- [12] Self-consistency, arXiv:2203.11171; add venue ICLR 2023 [verified].
- [13] Bengio et al., ICML 2009 [inferred].
- AlphaEvolve described as "ensemble LLMs and evolutionary algorithms with autoevaluators" [verified: DeepMind blog].

## Where the plan has changed

All entries cite `docs/design/2026-12-22-ananta-end-to-end-design.md` (§ numbers below). The paper
was a reasonable plan in June 2025; these are decisions made since, not errors in the original.

| Aspect | Paper (June 2025) | Current plan (2026-12-22) | Why |
| --- | --- | --- | --- |
| Model | ~10B pretrained decoder, LoRA, frozen core (§3.1) | Small Transformer from random init, ≤30M routine, ≤50M before renting GPUs; pretrained-LM proposer only as gated Track B (§11, §12, §14) | Credit attribution: no external LLM supplies proposals, labels or verdicts. Compute: measured M4 throughput (§11). |
| Hardware | Unstated; repo tuned for an RTX 3050; halted for lack of hardware | Apple M4, PyTorch MPS fp32; GPUs only for models >50M, runs >1B tokens, or sweeps >~1 week (§11) | Lead's decision §14.2 |
| Architecture | Transformer + Symbolic Reasoner + Algorithm Generator + differentiable Memory Bank (§3.1) | Proposer/SLEB model with policy, energy, value and auxiliary diagnostic heads; exact RLS kernel; Lean replay; typed ontology store; frozen lemma library (§3) | Every module now has an interface and a test; the kernel is the only trusted unit |
| Verifier | Trained "symbolic reasoner", physics and units (§3.1, §3.5) | Deterministic exact kernel for one domain (SOS certificates) with typed outcomes Proved/Refuted/Invalid/Unknown/Malformed; independent Lean 4 replay with axiom audit (§3, §4) | Soundness; a learned oracle gives no guarantee |
| Domain | Natural-language math (GSM8K, MATH, MathQA) and arXiv physics (§4.1) | Polynomial nonnegativity / SOS ("RLS-Hard", tiers A–E), then polynomial Lyapunov certificates (§9) | Exact checking is complete and cheap; generators give leak-free held-out families |
| Training phases | Pretrain → LoRA SFT with curriculum → "symbolic verification training" → RLHF/PPO with reward model → bootstrapping (§3.5) | Expert iteration on exact labels: search → label every checked node → train policy (imitation), energy (multi-positive InfoNCE), value, auxiliary heads, symmetry consistency → curriculum → library → optional sleep phase (§7) | Expert iteration matched GRPO within noise at matched budget; no reward model to hack |
| Labels | Reward-model scores; "filtered for correctness" | Only records both checkers agree are THEOREM or REFUTED; UNKNOWN is never a negative (§5) | Status-aware learning |
| Curriculum | Fixed easy-to-hard topic stages (§3.2) | Adaptive: near-frontier problems, exact residuals, hindsight relabelling; trivial sums rejected (§7.4) | Fixed curricula give marginal gains; expert iteration plateaus without a frontier source |
| Inference | Re-feed outputs; learned stop; Algorithm 1 with undefined `Converged` (§3.3, §3.6) | Energy-ordered best-first search under a checker budget; typed diagnostics fed back; value-head stopping (§6) | Termination and budget accounting |
| Memory | Differentiable Memory Bank | Append-only, content-addressed lemma library; admission by both checkers; removal ablations (§5, §7.5) | Library learning's weak evidence record |
| Tokenizer | Digit or magnitude tokens, operator tokens, `[MATH]` (§3.4) | HMTT v2: lossless byte-level BPE bounded by lexer atoms, single digits everywhere, digit-position features, 16k vocab, structured channel with exact rationals for RLS; TFS retired (§8) | From-scratch evidence; lossless round trip as a gate |
| Metrics | Accuracy, symbolic consistency, completeness, novelty, efficiency (§4.3) | Solve rate vs checker budget 1…1024, ≥3 seeds, paired bootstrap; false-acceptance on canaries; per-lemma removal effect (§2, §10) | Curves, not points; rankings flip between budgets |
| Baselines | GPT-4, PaLM 2, "our implementation" of R1, AlphaEvolve from descriptions (§4.2) | SDP + exact rounding, sparse SDP, symbolic enumeration, expert iteration + exact output filter — all run locally at matched wall-clock (§10) | Baselines must be run, not quoted |
| Headline claim | Ananta beats GPT-4/R1 on accuracy and consistency | C1: in-loop typed diagnostics beat the same checker as an output filter at matched compute; C2–C5 as in §2 | Falsifiable at M4 scale |

Repo defects from the 2025 pipeline that the corrected paper should not describe as working: model
ID `deepseek-ai/deepseek-math-7b` returns 401 (re-checked); DeepMind test splits written into the
training file (re-checked); evaluation regex collapses fractions and polynomials; `overall_accuracy`
always 0; stale paths in `archive/lora-pipeline/src/run_pipeline.py` [digest §e].

## Claims to withdraw or reframe

**Withdraw** (no evidence, and not planned in this form):

1. Every number in §5 and §6: GSM8K 84%, MATH 45%, symbolic consistency 92%, physics 60%, completeness 85%, the GPT-4/PaLM 2/R1 comparison values, the −15% recursion and +20% tokenization ablations (E43–E47, E51).
2. "Extensive experiments ... demonstrate", "advances the state of the art", "demonstrates substantial gains", "exceeds current models" (E04, E54).
3. "Our implementation of DeepSeek-R1-Zero ... and DeepSeek-R1" (E39).
4. The 500-derivation arXiv physics benchmark (E36).
5. "We ensure no test data contamination" as a statement about the 2025 pipeline (E37).
6. "All code, models, and data are made available" (E55).
7. The differentiable Memory Bank, dedicated symbolic heads, "reasoning-head" LoRA and a separate Algorithm Generator subnetwork (E17, E18).
8. RLHF/PPO with a reward model as the learning stage (E13, E30).

**Reframe** (keep the idea, change the claim):

1. "Self-learning LLM" → a checker-in-the-loop learning programme for small from-scratch models (E02, E16).
2. "Uniquely integrates self-supervised learning and RL" → a specific, testable novelty: typed diagnostics and epistemic statuses as training signal, compared with output filtering at matched compute (E03).
3. "Discovers formulas internally" → relies on an external exact checker, by design (E12).
4. "Symbolic verification training" → auxiliary heads that predict the checker's diagnostics (E29).
5. "Recursive logic modeling" → budgeted search with typed feedback (E22, E33).
6. "Symbolic curriculum" → adaptive near-frontier curriculum, as an ablation (E14, E21).
7. "Hybrid tokenization" → digit-level numbers plus a structured channel, with region routing tested against plain BPE (E26).
8. "Symbolic consistency" → step validity in a formal action language, reported with solve rate and false-acceptance rate (E41).
9. §6 limitation ("heuristic reward models"; "integrate theorem provers ... as internal critics") → this becomes the paper's thesis (E53).

## What the corrected paper can honestly claim today

Measured in this repo (per design doc §3, §11, §12; not re-run for this errata):

- An exact checker (RLS v2) for rational polynomial nonnegativity with SOS proof trees, rational counterexamples and typed verdicts; 28 tests pass, and replay of the 7,756-certificate pilot is exact [measured, design §3].
- An independent Lean 4 replay that accepted 503/503 kernel-proved requests and rejected 63/63 tampered statements in one run [measured, design §3].
- A lossless tokenizer front end (HMTT v2 P0): `decode(encode(s)) == s` as a property test, 47 tests [measured, design §8].
- Classical SOS baselines on the M4: SDP + exact rounding solves ×Motzkin-type targets in <0.1 s and dense 55–84-monomial bases in 2–18 s (1–3 runs each) [measured, design §10].
- M4 training throughput for 1M–114M-parameter Transformers (table in design §11) [measured, under load; lower bounds].
- A negative finding worth reporting: the pilot family (ternary quartics) cannot become hard, because every nonnegative ternary quartic is SOS (Hilbert), so symbolic filters win by construction [design §9].
- One kernel limitation found: a rounded 21×21 Gram certificate needs 277-bit entries, above the 256-bit input cap, so RLS returns UNKNOWN; Gram/PSD evidence must move into the kernel [measured, design §9].

Proposed, not yet shown (state as hypotheses with refutation criteria): claims C1–C5 of design §2.

Suggested replacement abstract (ready to paste):

> We propose Ananta, a research programme for symbolic reasoning in which an exact checker sits
> inside both the reasoning loop and the training loop of a small learned proposer. The checker
> returns typed outcomes — proved, refuted with an exact counterexample, invalid with a rule-level
> diagnostic, or unknown — and only outcomes confirmed by an independent Lean 4 replay become
> training labels. Learning is expert iteration on these exact labels, with an adaptive curriculum
> of near-frontier problems and a lemma library admitted only by both checkers. We instantiate the
> design for certificates of polynomial nonnegativity, report the checker, its Lean replay, and
> classical baselines, and pre-register the central experiment: whether training a from-scratch
> proposer on the checker's typed diagnostics beats using the same checker only as an output filter
> at matched compute. This version reports no trained-model results; numbers in an earlier draft
> were simulated and are withdrawn.

## Counts

59 entries (E01–E59).

| Category | Count | Entries |
| --- | ---: | --- |
| TECH | 15 | E13, E17, E18, E19, E21, E22, E24, E26, E29, E30, E32, E33, E34, E41, E42 |
| CIT | 13 | E08, E10, E11, E15, E25, E31, E40, E49, E52, E56, E57, E58, E59 |
| FACT | 10 | E06, E09, E14, E20, E35, E38, E44, E45, E46, E47 |
| EVID | 9 | E03, E04, E07, E36, E37, E39, E43, E51, E54 |
| CONS | 5 | E01, E05, E12, E27, E53 |
| PRES | 3 | E23, E48, E50 |
| SCOPE | 2 | E02, E16 |
| REPRO | 2 | E28, E55 |

Entries with two codes are counted under the first.

| Severity | Count | Entries |
| --- | ---: | --- |
| Critical | 7 | E04, E36, E39, E43, E51, E54, E55 |
| Major | 21 | E02, E03, E07, E08, E12, E13, E16, E17, E20, E22, E26, E29, E30, E33, E34, E35, E37, E41, E44, E45, E46 |
| Minor | 31 | the rest |

## Verification log

- Paper: `pdftotext` (reading order and `-layout`); `pdfinfo` (creation date 2025-06-06).
- arXiv abstract pages opened: 1904.01557, 2103.03874, 2110.14168, 1905.13319, 2501.12948 (v1 and current), 2303.08774, 2402.14903, 2106.09685, 2201.11903, 2203.02155, 2203.11171, 2402.03300, 2506.13131, 2305.20050, 2310.01798, 1904.03241, 2009.03393, 2410.05229, 2312.09241, 2012.03107, 2504.16074, 2312.06585, 2411.15124, 2203.14465, 1705.08439.
- Full PDFs grepped: GPT-4 report (Table 2, Appendix E, §2 non-disclosure), PaLM 2 report (Table 7, §4.3), Hendrycks MATH (split sizes), Saxton et al. (venue, test sizes, no geometry), MathQA (37k), DeepSeekMath (88.2% / 51.7%), Singh & Strouse (models studied, scale effect).
- Official pages: DeepMind AlphaEvolve blog; Nature News DOI 10.1038/d41586-025-01523-z (via search result metadata; nature.com redirects automated fetches); DeepSeek-R1 Nature DOI 10.1038/s41586-025-09422-z and title (via search result metadata); Hugging Face cards for DeepSeek-R1, MATH-500, hendrycks_math, gsm8k, math_qa; `google-deepmind/mathematics_dataset` README; Hugging Face API for `deepseek-ai/deepseek-math-7b{,-base,-rl}` (401/200/200).
- Repo: `archive/lora-pipeline/src/data/data_processor.py` lines 50–56; `archive/lora-pipeline/configs/train_config.json`; `archive/lora-pipeline/src/training/easy_train.py`; `archive/lora-pipeline/src/evaluation/evaluate_model.py` model ID.
- Not re-opened here (taken from surveys marked primary-verified): arXiv 2612.08936, 2403.04642, 2504.03048, 2409.17391, 2405.17399, 2609.01386, AlphaProof (*Nature* 2025).
