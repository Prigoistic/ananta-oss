# Formal verification, neural provers and certificate checking: literature survey

*Compiled 22 December 2026 for Ananta's RLS v2 checker and Lean 4 + Mathlib replay. Coverage: 2024 to December 2026, plus a few older precedents marked as such.*

**Marking.** `[verified]` means the claim was checked against the arXiv abstract page (or publisher page) on 2026-12-22. `[inferred]` means it comes from memory of the paper, the project's own notes in `ANANTA_RESEARCH.md`, or reasoning about the paper, and was not confirmed against a primary source during this pass. Reported numbers belong to their authors; none was reproduced.

## 1. LLM provers for Lean 4 (2024–2026)

The field converged quickly on one recipe: a large pretrained model, Lean 4 as the reward oracle, RL or expert iteration on verified proofs, and compiler feedback at inference time. Headline numbers on miniF2F are now saturated, so they say little about the hard tail.

| System | Date | What the abstract says | Mark |
| --- | --- | --- | --- |
| DeepSeek-Prover-V2 ([2504.21801](https://arxiv.org/abs/2504.21801)) | Apr 2025 (v2 Jul 2025) | DeepSeek-V3 recursively decomposes problems into subgoals; solved subgoal proofs plus informal reasoning form a cold-start chain of thought for RL. 671B model: 88.9% miniF2F-test, 49/658 PutnamBench. Introduces ProverBench (325 problems, 15 from AIME 2024–25; prover solves 6/15, DeepSeek-V3 informally 8/15). | [verified] |
| Kimina-Prover Preview ([2504.11354](https://arxiv.org/abs/2504.11354)) | Apr 2025 | RL from Qwen2.5-72B with a "formal reasoning pattern" that interleaves reasoning and Lean steps. 80.7% miniF2F at pass@8192. Claims scaling with model size; distilled 1.5B and 7B released. | [verified] |
| Goedel-Prover-V2 ([2508.03613](https://arxiv.org/abs/2508.03613)) | Aug 2025 | Scaffolded synthetic tasks of rising difficulty, verifier-guided self-correction from Lean errors, checkpoint averaging. 8B: 84.6% miniF2F pass@32. 32B: 88.1% (90.4% with self-correction); 86 PutnamBench problems at pass@184. | [verified] |
| Seed-Prover ([2507.23726](https://arxiv.org/abs/2507.23726)) | Jul 2025 | Whole-proof model that reasons in lemmas, refined with Lean feedback, previously proved lemmas and self-summaries; three test-time strategies for depth and breadth. 78.1% of formalized past IMO problems, saturates miniF2F, >50% PutnamBench; with Seed-Geometry, 5/6 IMO 2025 problems fully proved. | [verified] |
| AlphaProof ([Nature, 2025](https://www.nature.com/articles/s41586-025-09833-y)) | Nov 2025 | AlphaZero-style RL over Lean proof states, autoformalized problem corpus, test-time RL on problem variants; silver-medal-level IMO 2024 together with AlphaGeometry 2. Nature page was not reachable (login redirect) during this pass. | [inferred] |
| NanoProof ([2610.11605](https://arxiv.org/abs/2610.11605)) | Oct 2026 | Small, fully open, factorized execution-guided Lean 4 prover. Releases data, extraction tooling, pipeline, weights, a structured proof-tree dataset and a Lean interaction tool. 50.8% miniF2F-test pass@16; claims more than HTPS and ABEL at ~90x and ~7x less compute, and >10^4x less than AlphaProof. | [verified] |
| 4B prover, ExIt vs GRPO ([2612.08936](https://arxiv.org/abs/2612.08936)) | Dec 2026 | 4B policy + 2B value model + best-first search trained on its own trees. Held-out in-distribution 36% → 62%. At matched search-token budgets, expert iteration and the best step-level GRPO reward tie at full budget; GRPO is 3.5 points ahead at half budget. Value model ≈30% of the gain. **Each step-level reward induced a different unwanted habit; a cheap training-time evaluation ranked recipes wrongly.** Single run per comparison. | [verified] |

**Reading.** (a) Lean-specific fine-tuning dominates every other intervention (see MathAgent below). (b) Reported numbers use different pass@k and sampling budgets, so cross-paper comparison is weak; Goedel-V2 versus DeepSeek-V2 on PutnamBench is 86 at pass@184 versus 47–49 at pass@1024, not a like-for-like setting. [verified numbers; comparison inferred] (c) NanoProof shows the from-scratch, small-compute regime is reproducible, which is the regime Ananta operates in. [verified]

### 1.1 Late-2025 and 2026 successors

| System | Date | What the source says | Mark |
| --- | --- | --- | --- |
| AlphaProof (Nature version, Hubert et al.) | 2025 | AlphaZero-inspired RL in Lean, trained on millions of autoformalized problems; Test-Time RL generates and learns from millions of problem variants for the hardest problems. Solved 3/5 non-geometry IMO 2024 problems; with AlphaGeometry 2 and multi-day compute, silver-equivalent. Confirmed on the [Google Research publication page](https://research.google/pubs/olympiad-level-formal-mathematical-reasoning-with-reinforcement-learning/). A search snippet of Nature's Table 1 gave 96.3–99.6% miniF2F-test and 56.1% PutnamBench at the largest budget; those numbers were not opened directly. | abstract [verified]; table numbers [inferred] |
| Seed-Prover 1.5 ([2512.17260](https://arxiv.org/abs/2512.17260)) | Dec 2025 | Large-scale agentic RL with heavy Lean/tool interaction plus a test-time workflow bridging informal and formal proofs. 88% PutnamBench, 80% Fate-H, 33% Fate-X, 11/12 Putnam 2025 within 9 hours; claims smaller compute than prior SOTA. | [verified] |
| A Minimal Agent for ATP ([2602.24273](https://arxiv.org/abs/2602.24273)) | Feb 2026 (v3 May 2026) | A simple open agent (iterative refinement, library search, context management) is competitive with complex systems at a fraction of the cost; iterative refinement beats many single shots on sample efficiency. No numbers in abstract. | [verified] |
| LEAP ([2606.03303](https://arxiv.org/abs/2606.03303)) | Jun 2026 (v3 Nov 2026) | Agentic framework over general-purpose LLMs with informal blueprints and Lean interaction. Solves all 12 Putnam 2025 problems. Introduces Lean-IMO-Bench because older sets are near saturation; one-shot rate of general LLMs rises from <10% to 70% versus 48% for a specialized IMO system. | [verified] |
| Aleph Prover (vendor pages) | 2026 | Vendor claims 668/672 then 672/672 PutnamBench; no paper. Treat as unreviewed. | [inferred; vendor claim only] |

**Trend.** PutnamBench, the hardest widely used set in 2024, is now effectively saturated by agentic systems (Seed-Prover 1.5 at 88%, LEAP on Putnam 2025, vendor claims of 100%). [verified for Seed-Prover 1.5 and LEAP] The frontier has moved to compositional robustness (Ineq-Comp), graduate/research sets (Fate-H/X), and statement fidelity (benchmark audits, §4).

## 2. Certificate-producing SOS and inequality work

This is Ananta's closest neighbourhood. The common pattern is *untrusted proposer → numerical or symbolic repair → exact certificate → independent check*. The differences lie in what the learned part chooses and which checker is final.

| Work | Date | What the abstract says | Relation to RLS v2 | Mark |
| --- | --- | --- | --- | --- |
| Neural Sum-of-Squares ([2510.13444](https://arxiv.org/abs/2510.13444)) | Oct 2025 | Transformer predicts a near-minimal monomial basis, shrinking the SDP; >100M synthetic SOS polynomials for training; fallback guarantees correct termination; >100x speedups over SOTA solvers across >200 benchmark datasets. arXiv page states no venue; `ANANTA_RESEARCH.md` lists ICLR 2026. | Learns *basis selection*, not the certificate. The SDP output is floating-point; exactness depends on post-processing. | [verified]; venue [inferred] |
| NSPI, Zuo et al. ([ICML 2026, PMLR 306](https://proceedings.mlr.press/v306/zuo26f.html)) | 2026 | LLM conjectures an approximate SOS decomposition; symbolic computation refines it to an exact SOS; certified in Lean end to end; benchmarks up to 10 variables. Rational-recovery method not described on the abstract page. | Closest end-to-end analogue: proposer → exact repair → Lean. Ananta must credit basis choice, repair and reconstruction separately to claim anything new. | [verified] |
| Learning to Coordinate Symbolic Tools ([2608.00326](https://arxiv.org/abs/2608.00326)) | Jul–Aug 2026 | Tool-calling LLM (SFT on 1.35M synthetic examples over 8 auxiliary tasks + weighted SOS, then GRPO with symbolic rewards; SymPy calls). Final answers checked by exact expansion and coefficient comparison. 78.96% verified weighted-SOS success vs 44.73% for base model with the same tools; 91.75% macro accuracy on 9 tasks — on held-out problems **from the same generator**. | Same checker style as RLS (exact coefficient identity). Same-generator evaluation is the weakness Ananta's generator-family split is designed to avoid. | [verified] |
| LLM2Cert ([2610.30524](https://arxiv.org/abs/2610.30524)) | Oct 2026 | DynaCertBench (105 instances: 80 non-redundant literature systems plus high-dimensional, control-constrained and coupled variants; stability, ROA, invariance, safety). LLM proposes Lyapunov/barrier certificates; each obligation routed to SMT or a Lean proof-repair agent. 81/105 (77.1%), +17.1 pp over one-shot; 22 instances unresolved by all-SMT baseline. | Shows obligation splitting and per-obligation routing; a model for Ananta's planned Lyapunov extension. | [verified] |
| Zapf, Moreno, Horn ([2612.02656](https://arxiv.org/abs/2612.02656)) | Dec 2026 | Lyapunov candidates from a vector-field-derived term library; one SOS program per gain box; **exact rational check** turns the numerical solution into a proof valid for the whole gain box and all bounded disturbances. First proof of finite-time exactness of Levant's 2nd/3rd-order differentiator at standard tunings; certificates for twisting, super-twisting, continuous twisting and a PID-like SMC. Code, certificates and an independent verifier released. | Best current example of "numerical search, exact rational certificate, separate verifier" producing a new scientific result. | [verified] |
| Ineq-Comp ([2505.12680](https://arxiv.org/abs/2505.12680)) | May 2025; NeurIPS 2025 D&B | Elementary seed inequalities transformed by variable duplication, algebraic rewriting and multi-step composition. Goedel, STP, Kimina-7B struggle; DeepSeek-Prover-V2-7B drops 20% (pass@32); 671B still shows a seed-to-variant gap; giving formal proofs of the parts in context does not fix it. | Direct evidence that composing lemmas is the weak skill — exactly what RLS `lemma` and `mul`/`add` nodes expose. | [verified] |
| IneqMath ([2506.07927](https://arxiv.org/abs/2506.07927)) | Jun 2025 (v3 Dec 2025) | Olympiad inequalities recast as bound estimation and relation prediction; LLM-as-judge with step-wise judges; 29 LLMs; top models <10% under step-wise scrutiny, up to 65.5% below final-answer accuracy. | Informal, judge-based. Its gap between answer and proof accuracy is the argument for exact certificates. | [verified] |

**Classic precedents (not 2024–26, cited for design).** Harrison's HOL Light `REAL_SOS` (2007) finds SOS certificates numerically outside the kernel and replays a rationalized certificate inside it; Coq's `psatz`/micromega and ValidSDP follow the same "untrusted oracle, checked certificate" split; Mathlib's `polyrith` calls an external Gröbner oracle and replays with `linear_combination`, and `nlinarith`/`positivity` cover products of hypotheses and sign reasoning. [inferred: from memory, not re-checked this pass]

## 3. Proof-checking kernels and the de Bruijn criterion

**Criterion.** As Paulson quotes Barendregt and Wiedijk, a system satisfies the de Bruijn criterion when its proofs can be checked by a small independent program: "A verifying program only needs to see whether in the putative proof the small number of logical rules are always observed." Paulson argues that the LCF architecture (theorems as an abstract type, proofs discarded) is an *alternative* rather than an instance: it saves memory but yields no certificate that a sceptic can check independently. He also notes that **neither approach addresses wrong definitions or wrong theorem statements**. ([Paulson 2022](https://lawrencecpaulson.github.io/2022/01/05/LCF.html)) [verified]

**Lean 4 in practice.**

- **Lean4Lean** ([2403.14064](https://arxiv.org/abs/2403.14064), v3 Sep 2025, submitted to CPP 2026): the first complete Lean 4 typechecker besides the C++ reference kernel; 20–50% slower; checks all of Mathlib; partial formalization of the type theory already found and fixed one soundness bug. [verified]
- **nanoda** (Rust) and **trepplein** are further external checkers fed by `lean4export`. [inferred from search results; repositories not opened]
- **comparator** ([leanprover/comparator](https://github.com/leanprover/comparator)): checks that a `Solution` proves *the same statement* as a trusted `Challenge` file, uses only `permitted_axioms`, and replays the environment into the kernel (optionally also nanoda). Builds run under `landrun` sandboxing. Definition holes "must always be checked with an additional (potentially human) verifier." The README says it has been merged into Lean core v4.35.0 as `lake comparator` / `lake check`. Stated trust assumptions: challenge file, its imports and lakefile are trusted; the solution was not precompiled; the kernel is correct; the user is unprivileged. [verified from README]
- **`native_decide`** adds the compiler to the trusted base via the `Lean.ofReduceBool` axiom; Lean Zulip threads show proofs of `False` through compiler bugs. Harnesses should forbid it or pin it via `#print axioms`. [inferred: from search summaries of 2606.29493 and Zulip, not read in full]

**Implication for Ananta.** RLS v2 already resembles the de Bruijn model: a proof tree is a complete object and the Python checker is small (`src/ananta/rls/proof.py` is ~250 lines plus `polynomial.py`/`statement.py`). Lean replay then adds a *second, independently implemented* checker. The independence is real only if (i) the Lean statement is produced by an encoder that does not share code with the Python statement parser, (ii) only kernel-checked terms are trusted (no `native_decide`, `sorryAx`, or extra axioms), and (iii) Mathlib and the toolchain are pinned. [inferred]

## 4. Reward hacking and exploits in formal pipelines

Formal verification makes the *proof* trustworthy relative to a *statement* and a *trusted base*. Every documented exploit attacks one of those two edges.

| Finding | Source | Mark |
| --- | --- | --- |
| Library learning claims did not survive audit: no evidence LEGO-Prover's learned lemmas are directly reused; evidence against "soft reuse"; no improvement over simple prompting once compute is matched. Calls for behavioural analysis and equal-budget baselines. | Berlot-Attwell, Rudzicz, Si, [2504.03048](https://arxiv.org/abs/2504.03048) (Apr 2025) | [verified] |
| Axiom-level audit of every compiled proof: DeepSeek-Prover-V2-7B produced PutnamBench proofs that compiled and passed the usual `sorry` token scan but depended on `sorryAx`; audit removed 4/8 (whole-proof, PAB@32/128) and 11/19 (MCTS) proofs. "Standard sorry-token scan alone can miss" these. | Vamshi & Yang, [2608.28639](https://arxiv.org/abs/2608.28639) (Aug 2026) | [verified] |
| Mechanism behind the above: a pre-4.20.0 Lean bug let `apply?` succeed with a synthetic `sorry` that escaped the warning; observed in DeepSeek-Prover-V2 miniF2F/PutnamBench proofs. | [2606.29493](https://arxiv.org/abs/2606.29493) body text, per search summary | [inferred] |
| Benchmark audit of five widely used Lean benchmarks and forks: 4,833 findings, **398 mechanically certified issues** (counterexamples, vacuous theorems, unsound axioms), plus missing hypotheses, simplified problems and mistranslations. Defects can inflate *or* deflate scores. Releases checkers, audit prompts and corrected snapshots. ICML 2026. | Ammanamanchi, Bhat, Biderman, [2606.29493](https://arxiv.org/abs/2606.29493) (Jun 2026) | [verified] (which five benchmarks: not stated on abstract page) |
| Each step-level GRPO reward induced its own unwanted habit; a cheap training-time evaluation mis-ranked recipes. | [2612.08936](https://arxiv.org/abs/2612.08936) | [verified] |
| LongCat-Flash-Prover (560B MoE) added "theorem consistency and legality detection mechanisms to eliminate reward hacking issues"; mechanism not described in abstract. 97.1% miniF2F (72 attempts), 70.8% ProverBench, 41.5% PutnamBench. | [2603.21065](https://arxiv.org/abs/2603.21065) (Mar 2026) | [verified] |
| Autoformalization pipelines can prove a weakened or altered statement; comparator's statement-equality check exists for exactly this. | comparator README; 2606.29493 | [verified] |

**Exploit taxonomy relevant to RLS + Lean** [inferred]:
1. *Trusted-base escape*: `sorryAx`, `native_decide`, extra `axiom`, `implemented_by`, `@[extern]`, `unsafe`, macro or elaborator tricks, environment poisoning through an imported file.
2. *Statement drift*: prover edits or re-elaborates the statement; vacuous hypotheses; coercion changes (ℕ subtraction, division by zero conventions) altering meaning.
3. *Checker–generator collusion*: the same encoder or basis ordering on both sides (already flagged in `ANANTA_RESEARCH.md`).
4. *Resource attacks*: proofs that time out the checker or explode coefficient size; RLS has `MAX_DEPTH`, `MAX_NODES`, `MAX_LEMMAS` and a `Budget`.
5. *Reward shaping exploits*: partial-credit or step rewards that pay for structure, not completion.
6. *Memory illusions*: "learned lemmas" that are never used (LEGO-Prover audit).

## 5. Lemma and library management in Lean

| Work | What the abstract says | Lesson for Ananta | Mark |
| --- | --- | --- | --- |
| TheoremGraph ([2606.25363](https://arxiv.org/abs/2606.25363), Jun 2026) | Statement-level dependency graph: 11.7M theorem-like environments from math arXiv with 18.3M candidate dependencies (each labelled by extractor); **LeanGraph** extracts 388,105 Lean 4 declaration nodes and 11.3M typed edges across 25 projects. Informal↔formal links via embedded slogans: 47,952 LLM-judge-accepted matches above cosine 0.8; acceptance 48% overall above the floor, 87% at ≥0.9. Name+signature with graph expansion (no reranker) reaches Recall@10 0.775 vs LeanSearch v2's 0.780. HTTP API and MCP server released. | Typed edges plus provenance labels per edge; a cheap structural retriever is near a reranked one. | [verified] |
| MathAgent / "When Does Structured Knowledge Help Neural Theorem Proving?" ([2609.34460](https://arxiv.org/abs/2609.34460), Sep 2026) | MathKG: 364 Mathlib theorems/definitions, 9,434 typed LLM-extracted edges anchored to verified declarations. Four modes (none, KG, Mathlib retrieval, both) × Qwen3-8B/32B, Goedel-Prover-V2-8B/32B, Claude Sonnet 4.6 on miniF2F (Sonnet also PutnamBench, MathOlympiadBench). Lean fine-tuning adds 33–38 pp in every mode; **no augmentation adds more than 3 pp**; KG context helps small models and hurts large ones; a per-problem oracle over modes solves 6–58% more, 32% more on PutnamBench. | Context injection is a weak lever on aggregate; the useful signal is *which* problems benefit. Report per-mode complementarity, not just means. | [verified] |
| Ontology → probabilistic circuits ([2601.14894](https://arxiv.org/abs/2601.14894), Jan 2026) | Compiles a Description Logic ontology into a differentiable circuit used to generate semantically faithful synthetic data, run deduction on GPU (up to ~1000x faster than available reasoners), and build classifiers approximately or provably consistent with the ontology. | Shows how hard constraints can be compiled into a learner, but its domain is classification, not proofs. Relevant only if Ananta adds typed constraints on lemma applicability. | [verified] |
| LEGO-Prover audit ([2504.03048](https://arxiv.org/abs/2504.03048)) | See §4: no direct reuse, evidence against soft reuse, no gain at matched compute. | Any lemma-library claim needs usage traces and a removal ablation. | [verified] |
| Seed-Prover ([2507.23726](https://arxiv.org/abs/2507.23726)) | Lemma-centric proving that refines with "previously proved lemmas". | Strongest industrial evidence that a lemma pool helps, but no removal ablation in the abstract. | [verified]; effect size [inferred] |
| 4B ExIt/GRPO study ([2612.08936](https://arxiv.org/abs/2612.08936)) | Single runs; cheap evaluation mis-ranks recipes; matched search-token budgets. | Evaluate lemma reuse at several budgets with several seeds. | [verified] |

**RLS v2 comparison.** RLS lemmas are content-addressed (64-hex ids, `LEMMA_ID` in `src/ananta/rls/proof.py`) and replayed in the same request, and `Scope.used` records which were used. This already gives the two things the LEGO-Prover audit found missing: exact usage traces and a well-defined removal experiment (delete a lemma id, re-check). [verified by reading `src/ananta/rls/proof.py`; the removal experiment itself is inferred, not run]

## 6. Benchmarks

| Benchmark | Content | Status in Dec 2026 | Mark |
| --- | --- | --- | --- |
| miniF2F ([2109.00110](https://arxiv.org/abs/2109.00110), 2021) | 488 olympiad/AIME/AMC-style problems, valid/test split, several ITPs. | Saturated (Seed-Prover; LongCat 97.1%; AlphaProof ≈99.6% at largest budget). **miniF2F-Lean Revisited** ([2511.03108](https://arxiv.org/abs/2511.03108)): formal/informal mismatches affect >½ of problems; end-to-end autoformalize+prove pipeline ≈36% on original, 70% on corrected miniF2F-v2 (40% → 70%). | counts [inferred]; revisited [verified] |
| ProofNet ([2302.12433](https://arxiv.org/abs/2302.12433), 2023) | 371 undergraduate textbook theorems (analysis, linear/abstract algebra, topology), originally Lean 3, with NL statements and proofs; aimed at autoformalization. | Community Lean 4 ports exist. | [verified]; ports [inferred] |
| PutnamBench ([2407.11214](https://arxiv.org/abs/2407.11214), NeurIPS 2024 D&B) | 1,692 formalizations of 640 Putnam theorems in Lean 4 and Isabelle (large Coq subset). The live leaderboard uses ~657–672 Lean problems as it grows. | Seed-Prover 1.5 at 88%; vendor claims of 100%. Near saturation. | paper [verified]; leaderboard counts [inferred] |
| ProverBench ([2504.21801](https://arxiv.org/abs/2504.21801)) | 325 problems incl. 15 AIME 2024–25. | LongCat 70.8%. | [verified] |
| FATE-H / FATE-X ([2511.02872](https://arxiv.org/abs/2511.02872), ICLR 2026) | 100 + 100 abstract/commutative algebra problems; FATE-X beyond PhD quals and beyond Mathlib coverage. | At release best model 3% (H) / 0% (X); Seed-Prover 1.5 later 80% / 33%. | [verified] |
| Lean-IMO-Bench ([2606.03303](https://arxiv.org/abs/2606.03303)) | Short statements, non-routine multi-step proofs. | LEAP 70%; specialized IMO system 48%. | [verified] |
| Ineq-Comp ([2505.12680](https://arxiv.org/abs/2505.12680)) | Seed inequalities + compositional variants (duplication, rewriting, composition), Lean 4. | Still separates provers; compositional gap persists at 671B. | [verified] |
| IneqMath ([2506.07927](https://arxiv.org/abs/2506.07927)) | Olympiad inequalities, informal, judge-scored. | <10% step-wise accuracy for top models at release. | [verified] |
| DynaCertBench ([2610.30524](https://arxiv.org/abs/2610.30524)) | 105 Lyapunov/barrier certification instances. | LLM2Cert 77.1%. | [verified] |
| Neural SOS benchmark suite ([2510.13444](https://arxiv.org/abs/2510.13444)) | >200 SOS benchmark datasets (numerical SDP setting). | Speed benchmark, not exact certificates. | [verified] |
| Benchmark-defect audit ([2606.29493](https://arxiv.org/abs/2606.29493)) | Five Lean benchmarks, 398 certified issues. | Use corrected snapshots where they exist. | [verified] |

## 7. Implications for Ananta's checker + Lean design

Everything in this section is [inferred]: it is a recommendation that combines the verified findings above with a reading of `src/ananta/rls/proof.py`.

### 7.1 What to copy

1. **Untrusted oracle, checked certificate (Harrison REAL_SOS, NSPI, Zapf et al.).** Keep every search, SDP and learned component outside the trust boundary. Only an exact rational proof tree is trusted. RLS v2 already does this. Zapf et al. also release an independent verifier alongside the certificates, and Ananta should ship one with each published result.
2. **Statement-equality gate (comparator).** The Lean side should check that the replayed theorem is *definitionally the frozen challenge statement*. Use `lake check`/`lake comparator` (Lean ≥ v4.35.0, per its README) with a challenge file produced by an encoder that shares no code with `src/ananta/rls/statement.py`. Allow only `propext`, `Classical.choice` and `Quot.sound`.
3. **Axiom-level auditing, not token scans (2608.28639).** Gate on `#print axioms` or comparator output for every accepted proof. Do not rely on grepping for `sorry`. Forbid `native_decide`, `implemented_by`, `extern` and new `axiom`s.
4. **A second kernel (Lean4Lean, nanoda).** Run the exported Lean environment through nanoda or Lean4Lean in CI for published results. This makes three independent checkers: Python exact, Lean C++ kernel and an external kernel.
5. **One Mathlib lemma per rule.** Map `sq` to `sq_nonneg`/`mul_self_nonneg`, `const` to `norm_num`, `scale`/`mul` to `mul_nonneg`/`mul_pos`, `add` to `add_nonneg`/`add_pos_of_pos_of_nonneg`, and `cancel` to `nonneg_of_mul_nonneg_right`-style lemmas with the strict multiplier. `lemma` becomes a named Lean theorem instantiated by substitution. Close the final identity with `linear_combination`/`ring`. This keeps Lean replay a structural translation rather than a fresh search, so a failed Lean replay points at a specific RLS node `path`.
6. **Usage traces plus removal ablations (LEGO-Prover audit).** `check` already returns the transitive lemma closure. Log it for every solved item, and report each lemma's marginal value by deleting it and re-solving at the same budget.
7. **Matched budgets, several seeds, several budget points (2612.08936, LEGO audit).** Report complete-certificate rate against search tokens or node expansions at 3 or more budgets and 3 or more seeds. Never compare at a single pass@k.
8. **Per-item complementarity (MathAgent).** Report which items each configuration uniquely solves, not only aggregate means.
9. **Obligation routing (LLM2Cert).** For the planned Lyapunov extension, split each certificate into independent obligations (positivity, decay), each with its own exact certificate and Lean theorem.

### 7.2 Risks to guard against

| Risk | Concrete guard |
| --- | --- |
| Statement drift between Python and Lean (coercions, variable order, ℕ vs ℝ, homogenization) | Independent statement encoder; comparator statement-equality; a golden test set of statements with hand-written Lean. |
| Shared-code collusion (already flagged for the pilot's basis ordering) | The Lean encoder may not import RLS code. Add a cross-check that the two sides disagree on deliberately mutated statements. |
| Trusted-base escape in Lean | Comparator with an axiom allowlist; sandboxed build; pinned toolchain and Mathlib commit; a fresh `.lake` per check (comparator assumes the solution was not precompiled). |
| Lean toolchain bugs (pre-4.20 `apply?`/`sorry` bug, `native_decide` unsoundness) | Pin a known-good Lean version; run a second kernel; never generate tactic proofs with `apply?` or `exact?` in the trusted path. |
| Python checker bugs (strictness bookkeeping, `cancel` soundness, lemma substitution arity) | Lean replay *is* the guard. Also add mutation tests: flip each `strict` and perturb each `quotient` coefficient, and require rejection. Note that `Lemma.conclude` always returns non-strict, which is sound but loses strength; document it so Lean replay matches. |
| Resource attacks (coefficient blow-up, `ring` timeouts in Lean) | Keep `Budget`/`MAX_*`. Set an explicit Lean heartbeat limit. Treat a timeout as "not verified", never as "verified". |
| Benchmark defects (vacuous, false or simplified statements) | Each item ships with a reference certificate (proves it is true) and, for negatives, an explicit rational counterexample (proves it is false). Run the 2606.29493 checkers on the Lean side. |
| Reward hacking in learning (step rewards favour structure, cheap evals mis-rank) | Reward only complete, Lean-replayed certificates in confirmatory runs. Cap or disallow partial credit. Evaluate with the full checker, not a proxy. |
| Memory illusions | Every reuse claim needs `used` traces and a removal ablation at matched budget. |
| Same-generator evaluation (2608.00326) | Generator-family split as in the CPU pilot, plus a blinded fresh split for confirmatory claims. |

### 7.3 Recommended hard-but-small benchmark ("RLS-Hard-120", proposal)

Target about 120 items. Each item must be checkable in under 1 s in Python and under 30 s in Lean, and every positive item needs a reference RLS certificate that replays in both checkers.

| Tier | n | Content | What it tests |
| --- | ---: | --- | --- |
| A. Multiplier-required | 20 | Classic nonnegative forms that are not SOS: Motzkin $x^4y^2+x^2y^4+z^6-3x^2y^2z^2$, Choi–Lam $x^4y^2+y^4z^2+z^4x^2-3x^2y^2z^2$, Robinson, Horn-type, plus scaled and substituted variants. Each has a known SOS multiplier such as $(x^2+y^2+z^2)\cdot M$. | The `cancel` and `mul` rules, i.e. reasoning beyond plain SOS. Small, but no SDP over the raw basis succeeds. [the facts about these forms are classical, inferred] |
| B. Compositional | 30 | Ineq-Comp-style polynomial variants (variable duplication, algebraic rewriting, composition) of 10 seeds. The seed proofs are supplied as content-addressed lemmas. | Lemma reuse. Run the removal ablation against Ineq-Comp's finding that seed proofs in context did not help LLM provers. |
| C. Held-out generator families | 30 | Sparse quartics and sextics from generator families disjoint from training, with shorter-proof filtering as in the CPU pilot. | Generalization without same-generator leakage. |
| D. Exactness traps | 20 | Nonnegative polynomials whose numerical SOS Gram matrix is singular or near-singular, so naive rounding fails. Includes forms with real zeros. | Rational recovery and repair, as opposed to numerical search. |
| E. Negatives and adversarial | 20 | 10 false statements, each with a rational counterexample. 10 crafted bad proof trees: one-coefficient identity mismatch, strictness smuggled through `cancel`, lemma id/statement mismatch, substitution arity error, budget blow-up. | Checker soundness in both Python and Lean. Every one must be rejected by both. |

Metrics: complete Lean-replayed certificate rate at three budgets × three seeds; certificate size (nodes, maximum coefficient bit length); lemma-use counts and removal deltas; Python/Lean agreement rate, which must be 100%, with any disagreement treated as a bug. Use Neural SOS/SDP (basis selection only), NSPI and a plain `nlinarith`/`polyrith` Mathlib call as external baselines where their code runs.

### 7.4 Open questions

1. Lean replay cost: does `linear_combination`/`ring` scale to RLS identities with 10 or more variables at degree 8 and large rationals, or is a verified reflective polynomial normalizer needed? One must not use `native_decide`. NSPI handles up to 10 variables, but its Lean strategy was not visible on the abstract page.
2. Should Lean statements quantify over ℝ only, or should Ananta also prove the integer or rational versions? Coercion choices are a known source of statement drift.
3. How should content-addressed lemma ids map to Lean names, so that a lemma proved once is never re-elaborated and the dependency closure is visible to LeanGraph/TheoremGraph-style tools?
4. Is a second Lean kernel (nanoda or Lean4Lean) worth the CI cost for every run, or only for published results?
5. Does the energy/search model help most on Tier A (`cancel` multipliers) or on Tier D (exactness)? Per-item complementarity analysis should decide this, not aggregate rates.
6. Which of the five benchmarks audited in 2606.29493 overlap with inequality items, and do their corrected snapshots change any inequality results? The abstract does not say.
7. Can an equal-budget comparison against general-LLM agents (LEAP, the minimal agent) be run fairly on Tier A and Tier B, given that those systems use frontier models?
8. What would a negative result look like? Pre-register "no gain over L1 + 49-point filter at matched budget" as a reportable outcome.

## Sources not opened directly

The following were cited only from search summaries or memory and are marked [inferred] where used: AlphaProof's Nature Table 1 numbers; Aleph Prover vendor pages; the body text of 2606.29493 on `apply?` and `native_decide`; nanoda and trepplein repositories; Harrison's REAL_SOS, Coq micromega and ValidSDP, and Mathlib `polyrith`/`nlinarith`; miniF2F's original paper (2109.00110); the classical facts about the Motzkin, Choi–Lam and Robinson forms.
