# Self-learning with exact verifiers: literature review and a loop design for Ananta

| | |
| --- | --- |
| Scope | Expert iteration and verifier-filtered self-training. RLVR dynamics. Self-play and self-generated curricula. Library learning and lemma reuse. Equational theories and strong symbolic search. Continual learning and consolidation. Evidence standards. |
| Window | Mostly 2025 to 22 December 2026. Older foundations are included where they still set the bar. |
| Method | Every arXiv ID cited here was checked against arXiv metadata (export API or the abstract page): title, authors and dates. Decision-relevant papers were read in full text (`pdftotext`). AlphaProof was read from the Europe PMC full text, with Crossref metadata. Standard and extended web search found the 2026 work. Fetched content was treated as data, not instructions. Two parallel readers handled §4–5 (library learning and equational papers) and §6 (continual learning). Their notes were taken from the paper texts and are folded in here. |
| Tags | **[primary-verified]** means the claim was read in the primary source during this review: full text, abstract, or arXiv/Crossref/Europe PMC metadata. **[secondary]** means it comes from a search summary or another paper's description. **[unverified]** means memory only. Numbers are the authors' reported results unless marked otherwise. Nothing here was replicated, except the RLS throughput measurement in §9.11. |
| Repo state | Branch `codex/rls-exact-checker`. The working tree has RLS v1 (`check_candidate`, `check_counterexample`, `inspect_partial`). It also has an uncommitted proof-tree interface still in progress: `src/ananta/rls/proof.py`, with rules `sq`, `const`, `scale`, `add`, `mul`, `lemma` (content-addressed ID plus substitution `map`) and `cancel`. Checking returns dependency IDs. `lemma_id()` is in `checker.py`. The loop in §9 is written against that interface. Pin the RLS version in every artifact, because the module is changing. |
| Date | 2026-12-22 |

## Bottom line for the design lead

1. **Expert iteration is the core. At matched budgets, more elaborate RL has bought little.** Expert iteration means: search, check exactly, train on your own verified outcomes, repeat.
   - In a matched-token Lean study, expert iteration solved 1,049 of 2,000 problems and the best GRPO design solved 1,059. The difference was +0.5 points with 95% interval −1.4 to +2.4, and each arm was a single run. GRPO led by 3.5 points at half the budget. [2612.08936, primary-verified]
   - Expert iteration matched or beat PPO in most settings of a 2024 comparison. [2403.04642, primary-verified]
   - At the same compute, expert iteration "dramatically outperforms proof search only". [2202.01344, primary-verified]
   - For Ananta's from-scratch energy scorer, expert iteration means one thing: train E_θ on checked outcomes of its own search. No policy gradient is needed.
2. **Expert iteration plateaus when the unsolved set is out of reach. Every successful 2025–26 system adds a source of near-frontier problems.**
   - In STP, 131 of 2.5M proofs for 79K unproved statements were correct, so plain expert iteration stalled. STP's fix trains a conjecturer on variants that are barely provable (pass rate in (0, 1/4]).
   - Other systems use a guide that scores relevance to unsolved targets (SGS), test-time variants (AlphaProof, LADDER), or hindsight relabelling of failed searches (Minimo).
   - In Minimo, without hindsight relabelling the conjecturer collapsed to easy conjectures in all three domains (3 seeds).
   - In sums of squares (SOS), the frontier source is exact and comes free. There are residual subproblems, p = (certified part) + r, and the sums a search actually built are themselves certified targets (§9.5).
3. **Exact labels remove label noise. They do not remove degenerate curricula or proxy-reward hacking.**
   - Without SGS's guide, the conjecturer drifted toward nearly 100% disjunctive conclusions, about 10× the dataset's conclusion length. [2604.20209]
   - R-Zero's majority-vote labels fell from 79% to 63% correct, and performance collapsed after a peak. [2508.05004]
   - Self-rewarded RL collapses suddenly and completely. [2505.21444]
   - A per-step reward in a Lean loop raised "bare claim" openings from 19% to 54% within nine phases. Solves on part of the benchmark fell from 92 to 43. [2612.08936]
   - The SOS analogue of a degenerate conjecture is a sum of already-solved targets. It is valid, larger, and teaches nothing.
4. **The pass@k debate becomes a simple rule for Ananta: report solve rate against checker-call budget, out to very large budgets.**
   - "Sharpening" means more problems solved at small budgets. "Boundary expansion" means more problems solved at any budget.
   - Recent evidence:
     - Crossovers are often not statistically certified: only 1 of 9 public checkpoints narrowly passed a paired test. [2609.22547]
     - Collapse comes largely from overtraining problems that are already solved. [2606.15455]
     - Negative interference and winner-take-all effects push RL toward problems that are already likely. [2510.02230]
   - Each of these papers improves high-k results by concentrating updates on zero- or low-success problems.
5. **Library learning has a weak evidence record. Ananta must hold its library to a stricter standard.**
   - In the LEGO-Prover audit, verbatim reuse was 0 and soft reuse was indistinguishable from controls. LEGO-Prover's per-attempt cost was 5.84–14.23× that of the baseline, and its gains vanished at matched cost. [2504.03048]
   - TroVE reused functions 3 times in 3,201 questions. [2410.20274]
   - Positive 2026 evidence:
     - In DreamProver, 58% of library lemmas were reused on test sets, and the no-library ablation scored 55 vs 104 on three inequality benchmarks. An oversized library scored 53, below no library. [2604.26311]
     - A theorem-discovery system that starts from axioms grew a 38-theorem library and covers 30% of 30 Kleene problems. [2606.28747]
   - Neither has per-lemma removal at matched budget across seeds.
   - Ananta should count reuse from proof-dependency IDs and remove lemmas one at a time. It should also run a planted-library synthetic task and charge mining cost to the budget.
6. **In equational logic, strong symbolic search sets the bar.**
   - Enumerating every magma of size ≤4 refutes 96.3% of the false implications in the Equational Theories Project (ETP). Vampire proves all the true ones. [2512.07087]
   - A hand-ordered search with no learning (Rózsa) solved 199/200 competition problems. It managed only 147/821 on implications that only an infinite countermodel can refute. [2610.26467]
   - Learned abstractions (Twitch) help on the hard tail but were compared only with plain Twee. [2603.06849]
   - The ETP's 22M labels need splits that group equivalence classes, duals and implication chains. A random split of implication pairs leaks labels through transitivity.
7. **Forgetting: on-policy data is the best-supported remedy. Retrain-from-init and weight averaging are the cheapest ways to consolidate.**
   - Evidence for on-policy data: RL's Razor [2509.04259], and Retaining by Doing [2510.18874] with its "Iterative-SFT".
   - Explicit anchors such as EWC or KL penalties are weak. Sparse slot updates are strong but rest on one study (11% vs 71–89% forgetting). [2510.15103]
   - "Sleep" comes from one group, with no seeds and no compute matching. [2606.03979]
     - Its largest ablation effect is "dreaming": self-generated data selected by measured improvement.
     - Upward distillation adds about one point.
   - ReST-EM and STP retrain from the base model on the cumulative verified data. Goedel-Prover-V2 averages weights with the base model to restore pass@N.
8. **Evidence standards.**
   - Match the binding resource. One study matched tokens and then found machine time was what bound it.
   - Use many seeds: Pass@1 varies by 5–15 points across seeds on small sets. [2504.07086]
   - Measure evaluation noise: re-evaluating the same checkpoint disagreed on 303 of 2,000 problems. [2612.08936]
   - Never select on a cheap proxy, which misranked arms in [2612.08936].
   - Report curves, not points: arm rankings flipped between half and full budget.
   - Fit asymptotes with stability checks. [2604.20209]
9. **Recommendation (§9).**
   - Build an exact-label, on-policy expert-iteration loop for the SLEB energy scorer. Add:
     - a curriculum from residuals and hindsight;
     - a capped library of substitution-closed SOS identities, frozen per round and audited by removal;
     - a separately ablated "sleep" phase: library consolidation, retrain-from-init or averaging, and dreaming selected by measured improvement.
   - At M4 scale the checker is not the bottleneck. RLS v1 checked about 7.4k full certificates per second single-threaded on pilot-size quartics (measured here).
   - Gate every component on a matched-compute, multi-seed win over held-out families. The strongest symbolic baseline is the bar.

---

## 1. Citation verification log

### 1.1 The citations flagged for verification

| arXiv ID | Verified metadata | Verified claims | Compared with ANANTA_RESEARCH.md |
| --- | --- | --- | --- |
| [2512.07087](https://arxiv.org/abs/2512.07087) | *The Equational Theories Project: Advancing Collaborative Mathematical Research at Scale*. Matthew Bolan, Joachim Breitner, Jose Brox, Nicholas Carlini, Mario Carneiro, Floris van Doorn and 28 more (34 authors). v1 8 Dec 2025, v2 16 Dec 2025. math.RA, 74 pp. [primary-verified] | Determined all 22,028,942 implications among 4,694 magma laws, using human and automated proofs validated in Lean. | "Checked more than 22 million implications in Lean" overstates what Lean checked. Lean checks a generating set of 10,657 true and 586,925 false implications. Closure under transitivity and duality is computed by programs outside Lean. Two finite-magma implications (E677 ⊨fin E255 and its dual) remain open. [primary-verified] |
| [2610.26467](https://arxiv.org/abs/2610.26467) | *Rózsa: Certified Equational Reasoning*. Georgios Kissas, sole author. 19 Oct 2026, cs.LO. [primary-verified] | A solver for Stage 2 of the SAIR Mathematics Distillation Challenge. It searches for proofs and countermodels and emits Lean certificates. Solved 199/200 in the official main evaluation, 6th overall. | Accurate. Worth adding: it has no learning, it is a hand-ordered 14-stage bounded search, and it has no ablations. |
| [2603.06849](https://arxiv.org/abs/2603.06849) | *Twitch: Learning Abstractions for Equational Theorem Proving*. Guy Axelrod, Moa Johansson, Nicholas Smallbone. 6 Mar 2026, cs.LO, submitted to IJCAR 2026. [primary-verified] | Uses Stitch to mine term abstractions, either from failed partial proofs or from solved proofs in the same domain. The abstractions are given to the Twee prover. Proves 12 TPTP UEQ problems rated 1.00. | "Learns term patterns" holds only if "learns" means compression plus a speed-up filter. There is no trained model. The patterns change search weights, not the search space, so they cannot affect soundness. The only baseline is plain Twee, and hard-problem results are the best over parameter sweeps. |
| [2504.03048](https://arxiv.org/abs/2504.03048) | *LLM Library Learning Fails: A LEGO-Prover Case Study*. Ian Berlot-Attwell, Frank Rudzicz, Xujie Si. 3 Apr 2025, cs.LG. [primary-verified] | No evidence of direct reuse of learned lemmas, and evidence against soft reuse. Gains over prompting vanish once compute is accounted for. | The journal says only "no direct reuse". It should add the evidence against soft reuse and the matched-compute result, which is the central finding. It should also record that the audit reports the released LEGO-Prover code initialised its evolver with all test queries (App. B). |
| [2606.03979](https://arxiv.org/abs/2606.03979) | *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories*. Ali Behrouz, Farnoosh Hashemi, Adel Javanmard, Vahab Mirrokni. v1 2 Jun 2026, v2 10 Jul 2026. The arXiv comment says a version has been on OpenReview since Sep 2025. [primary-verified] | Sleep has two parts. Consolidation uses "Knowledge Seeding": upward distillation into newly added capacity, combining on-policy distillation with RL-based imitation. "Dreaming" is RL that generates a synthetic curriculum. | Not cited in the journal. The local PDF (`2606.03979v2.pdf`) is v2. The results are unreplicated, with no seeds or error bars and no compute matching (§6.1). |

Also verified: the journal's "matched-budget study" [2612.08936](https://arxiv.org/abs/2612.08936). It is *Training a 4B Lean Prover with Search and Reinforcement Learning: A Matched-Budget Comparison of Expert Iteration and GRPO*, by Bertil Braun, 5 Dec 2026 [primary-verified]. The journal's description is accurate: arm rankings differ at intermediate and full budgets, and each arm was a single run.

### 1.2 Everything else

Every other arXiv ID below resolved to the title and authors given. No mismatch was found [primary-verified, metadata].

- **Nature papers:**
  - AlphaProof: Crossref gives *Olympiad-level formal mathematical reasoning with reinforcement learning*, Thomas Hubert … David Silver, 39 authors. Nature 651(8106):607–613, published online 12 Nov 2025, CC BY 4.0. The full text was read via Europe PMC (PMC12999475) [primary-verified].
  - DeepSeek-R1: its arXiv journal reference is *Nature* 645:633–638 (2025) [primary-verified].
- **Read on the arXiv abstract page because the API was rate-limited:**
  - DeepSeekMath-V2, [2511.22570](https://arxiv.org/abs/2511.22570), 27 Nov 2025.
  - *The Reasoning Boundary Paradox*, [2510.02230](https://arxiv.org/abs/2510.02230), 2 Oct 2025, also listed as a NeurIPS 2026 poster.
- **Not verified:**
  - Some venue labels from memory, which are marked where used.
  - The search-summary claim that NSPI uses "progressive GRPO" [secondary].

---

## 2. Expert iteration, verifier-filtered self-training, and RLVR

Each entry gives: citation · URL · tag · mechanism · reported results · compute · evidence standard · lesson for Ananta.

### 2.1 Foundations

**Thinking Fast and Slow with Deep Learning and Tree Search (ExIt).** Anthony, Tian, Barber. May 2017. [1705.08439](https://arxiv.org/abs/1705.08439) [primary-verified]
- **Mechanism:** a tree-search expert produces improved targets, and a network generalises them. The network then guides the next search.
- **Lesson:** this is the template Ananta's loop instantiates. The search is the expert. E_θ is the apprentice. RLS supplies exact terminal outcomes instead of game results.

**STaR: Bootstrapping Reasoning With Reasoning.** Zelikman, Wu, Mu, Goodman. Mar 2022. [2203.14465](https://arxiv.org/abs/2203.14465) [primary-verified]
- **Mechanism:**
  - Generate rationales and keep those whose answers are correct.
  - For failures, "rationalise": regenerate given the correct answer.
  - Fine-tune on all rationales that led to correct answers, then repeat.
- **Results:** comparable to fine-tuning a 30× larger model on CommonsenseQA.
- **Lesson:** filtering on outcome alone admits right answers reached for wrong reasons. Ananta avoids this because its whole certificate is checked. Rationalisation, which conditions on the answer, corresponds to hindsight relabelling. Planted witnesses must stay out of model inputs (journal rule), so rationalisation may only appear as a separately credited teacher signal.

**Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models (ReST-EM).** Singh, Co-Reyes, Agarwal et al. (41 authors). Dec 2023, TMLR. [2312.06585](https://arxiv.org/abs/2312.06585) [primary-verified]
- **Mechanism:** an EM view of self-training. Generate, filter with a binary reward, fine-tune, repeat. Each Improve step fine-tunes the base pretrained model, not the previous iterate, "to mitigate task-specific over-fitting".
- **Results (PaLM-2, MATH and APPS):**
  - Beats fine-tuning on human data.
  - "Exceeding a couple of iterations … leads to diminishing improvement, indicating potential overfitting".
  - Restarting from the base gives comparable in-task performance and "much better transfer".
- **Lesson:** retrain-from-init on cumulative verified data is a cheap safeguard against drift and overfitting. It is trivial at Ananta's scale (§9.7).

**Formal Mathematics Statement Curriculum Learning.** Polu, Han, Zheng, Baksys, Babuschkin, Sutskever. Feb 2022. [2202.01344](https://arxiv.org/abs/2202.01344) [primary-verified]
- **Results:** "at same compute budget, expert iteration … dramatically outperforms proof search only". Given statements of varied difficulty, expert iteration "is capable of finding and solving a curriculum of increasingly difficult problems" without ground-truth proofs.
- **Lesson:** Ananta needs the search-only arm at equal compute.

**Teaching Large Language Models to Reason with Reinforcement Learning.** Havrilla, Du, Raparthy et al. Mar 2024. [2403.04642](https://arxiv.org/abs/2403.04642) [primary-verified]
- **Results:**
  - Expert iteration, PPO and return-conditioned RL "perform comparably, with Expert Iteration performing best in most cases".
  - The sample complexity of expert iteration is similar to PPO, at most about 10^6 samples from a pretrained checkpoint.
  - Models "fail to explore significantly beyond solutions already produced by SFT models".
- **Lesson:** exploration, not the optimiser, is the bottleneck.

**V-STaR.** Hosseini et al. Feb 2024. [2402.06457](https://arxiv.org/abs/2402.06457) [primary-verified]
- **Mechanism:** uses correct and incorrect self-generated solutions to train a DPO verifier that selects among candidates.
- **Results:** a 4–17% gain over prior self-improvement and verification approaches with LLaMA2.
- **Lesson:** failures carry signal. In Ananta only *checked* failures count (§9.2).

**ReST-MCTS\*.** Zhang et al. Jun 2024, NeurIPS 2024. [2406.03816](https://arxiv.org/abs/2406.03816) [primary-verified]
- **Mechanism:** self-training with tree search guided by process rewards to collect better traces.

**rStar-Math.** Guan et al. Jan 2025. [2501.04519](https://arxiv.org/abs/2501.04519) [primary-verified]
- **Mechanism:** small policy and process-preference models trained "from scratch" in their roles, then evolved over 4 rounds of MCTS self-evolution. Code-augmented chain of thought gives step-verified trajectories over 747k problems.
- **Results:** Qwen2.5-Math-7B rose on MATH from 58.8% to 90.0%. AIME was 53.3% (8/15).
- **Lesson:** several rounds of search, value-model and policy co-evolution can carry small models a long way. The value or preference model is a key component, as in 2612.08936 (see below).

### 2.2 Formal provers built on expert iteration and RL

**DeepSeek-Prover.** Xin et al. May 2024. [2405.14333](https://arxiv.org/abs/2405.14333) [primary-verified]
- **Mechanism:** autoformalise competition problems, filter, generate proofs, and train on 8M synthetic formal statements with proofs.
- **Results:** miniF2F-test 46.3% at 64 samples, 52% cumulative.

**DeepSeek-Prover-V1.5.** Xin et al. Aug 2024. [2408.08152](https://arxiv.org/abs/2408.08152) [primary-verified]
- **Mechanism:** RL from proof-assistant feedback, plus RMaxTS, an intrinsic-reward MCTS variant for diverse proof paths.
- **Results:** miniF2F-test 63.5%, ProofNet 25.3%.

**DeepSeek-Prover-V2.** Ren et al. Apr 2025. [2504.21801](https://arxiv.org/abs/2504.21801) [primary-verified]
- **Mechanism:** cold start from recursive subgoal decomposition. DeepSeek-V3 decomposes, and proofs of the solved subgoals are synthesised into chain-of-thought data. RL follows.
- **Results:** 671B model, 88.9% on miniF2F-test, 47/658 PutnamBench.
- **Lesson:** decomposition into subgoals is the curriculum engine. Ananta's residual subproblems are the exact analogue.

**Goedel-Prover.** Lin et al. Feb 2025. [2502.07640](https://arxiv.org/abs/2502.07640) [primary-verified]
- **Mechanism:** autoformalised Numina statements, then expert iteration.
- **Results:** SFT reaches 57.6% at pass@32 on miniF2F, and RL takes it above 60%. Open-sourced formal proofs for 29.7K Lean Workbook problems.

**Goedel-Prover-V2.** Lin et al. (20 authors). Aug 2025. [2508.03613](https://arxiv.org/abs/2508.03613) [primary-verified]
- **Mechanism:**
  - Expert iteration plus RL, with "scaffolded data synthesis", meaning tasks of increasing difficulty.
  - Self-correction guided by the verifier.
  - Model averaging (1−α)θ₀ + αθ with the base model after SFT and after RL, "to mitigate the decrease in model output diversity".
  - During RL, dynamic sampling keeps only problems with pass rate in (0, 0.75].
- **Results:**
  - 8B model: 84.6% pass@32 on miniF2F.
  - 32B model: 88.1%, or 90.4% with self-correction. 86 PutnamBench problems at pass@184.
  - With averaging, pass@1 falls as the base share grows. Pass@N first rises then falls, so there is an interior optimum.
  - The paper uses α inconsistently: its formula weights the fine-tuned model, but §3.6 calls it the base weight.
- **Lesson:** weight averaging is a cheap guard against diversity collapse. Select α on dev families using a large-budget metric (§9.7).

**Kimina-Prover Preview.** Wang et al. (40 authors). Apr 2025. [2504.11354](https://arxiv.org/abs/2504.11354) [primary-verified]
- **Mechanism:** large-scale RL from Qwen2.5-72B with a "formal reasoning pattern".
- **Results:** 80.7% on miniF2F at pass@8192. Reports scaling with model size.

**DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning.** Shao et al. Nov 2025. [2511.22570](https://arxiv.org/abs/2511.22570) [primary-verified]
- **Mechanism:** trains an LLM proof verifier, then uses it as the reward for a generator. Verification compute is scaled to label new hard-to-verify proofs, which keeps the "generation-verification gap" open.
- **Results:** gold-level on IMO 2025 and CMO 2024, 118/120 on Putnam 2024, with scaled test-time compute.
- **Lesson:** when the verifier is learned, it must keep improving. Ananta's verifier is exact and fixed, which is a structural advantage for self-training.

**Seed-Prover.** Chen et al. (36 authors). Jul 2025. [2507.23726](https://arxiv.org/abs/2507.23726) [primary-verified]
- **Mechanism:** lemma-style whole-proof reasoning, refined with Lean feedback, proved lemmas and self-summaries.
- **Results:** 78.1% of formalised past IMO problems. Fully proved 5/6 problems at IMO 2025.
- A later paper describes it as keeping a lemma pool [secondary, via 2604.26311].

**Aristotle.** Achim et al. Oct 2025. [2510.01346](https://arxiv.org/abs/2510.01346) [primary-verified]
- **Mechanism:** Lean proof search, plus an informal system that generates and formalises lemmas, plus a geometry solver.
- **Results:** gold-medal-equivalent on IMO 2025.

**Training a 4B Lean Prover with Search and Reinforcement Learning: A Matched-Budget Comparison of Expert Iteration and GRPO.** Bertil Braun. 5 Dec 2026. [2612.08936](https://arxiv.org/abs/2612.08936) [primary-verified, full text]
- **Mechanism:**
  - A Qwen3.5-4B LoRA policy and a 2B value model ("steps left") drive best-first search over Lean tactic blocks.
  - The loop is closed: it searches, labels the search trees against the proof graph, trains, then serves the new version.
  - A curriculum is drawn from a pool of 68.6k verified problems.
- **Results:**
  - The first run raised held-out solve rate from 36% to 62%.
  - In the follow-up, arms were matched on generated search tokens: 16 phases × 12M tokens = 192M.
    - Expert iteration solved 1,049/2,000 and the best GRPO design 1,059: +0.5 points, CI −1.4 to +2.4.
    - Combining them solved 1,036.
    - GRPO led by 3.5 points (+1.7 to +5.3) at half budget.
  - Swapping in the trained value model added 7.6–8.0 points, about 30% of the first run's gain.
  - Every per-step reward tested fostered an unwanted habit. Unproved "bare claims" rose from 19% to 54%, and solves on a third of the pilot benchmark fell from 92 to 43. Recovery took a KL anchor, a lower learning rate and easier problems.
  - A cheap evaluation used during training misranked the arms.
  - Gains were 16–17 points in-distribution but only about 6 on miniF2F-valid.
  - Two evaluations of the same checkpoint disagreed on 303/2,000 problems (713 vs 716 solved).
- **Compute:** 4×RTX 3090. About $75 for the first run and about $200 for the follow-up.
- **Evidence standard:** paired intervals and matched tokens. The author notes machine time was the real binding budget. Single training runs, with limitations stated openly.
- **Lesson:** this is the closest published analogue to Ananta's loop at hobby scale.
  - Train the value/energy model. It is where much of the gain is.
  - Use terminal checked outcomes, not shaped per-step rewards.
  - Select arms only on the full task.
  - Measure evaluation noise.

### 2.3 What RLVR does and does not add (the pass@k debate)

**DeepSeekMath (GRPO).** Shao et al. Feb 2024. [2402.03300](https://arxiv.org/abs/2402.03300) [primary-verified]
- Introduced GRPO.

**DeepSeek-R1.** DeepSeek-AI. Jan 2025, *Nature* 645 (2025). [2501.12948](https://arxiv.org/abs/2501.12948) [primary-verified]
- RL at scale with verifiable rewards.

**Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?** Yue et al. Apr 2025, NeurIPS 2025 oral. [2504.13837](https://arxiv.org/abs/2504.13837) [primary-verified]
- **Results:**
  - RLVR models win at small k, but "base models achieve higher pass@k score when k is large".
  - The boundary "often narrows as RLVR training progresses".
  - RLVR reasoning paths already lie in the base model's distribution.
  - Six RLVR algorithms perform similarly.
  - Distillation can add new patterns.

**ProRL.** Liu et al. May 2025. [2505.24864](https://arxiv.org/abs/2505.24864) [primary-verified]
- **Mechanism:** prolonged RL with KL control, reference-policy resets and diverse tasks.
- **Results:** reports pass@k gains even where the base model fails at every k. Gains correlate with base competence and training duration.

**RLVR Implicitly Incentivizes Correct Reasoning in Base LLMs.** Wen et al. Jun 2025. [2506.14245](https://arxiv.org/abs/2506.14245) [primary-verified]
- **Results:** with CoT-Pass@K, which requires both the reasoning and the answer to be correct, RLVR "can extend the reasoning boundary".

**The Reasoning Boundary Paradox.** Nguyen et al. Oct 2025, NeurIPS 2026 poster. [2510.02230](https://arxiv.org/abs/2510.02230) [primary-verified]
- **Results:**
  - "Negative interference": solving some training problems lowers success on others.
  - "Winner-take-all": RLVR reinforces problems already likely under the base model and suppresses others.
  - Curating data toward low-likelihood problems improves pass@k.

**Understanding Diversity Collapse in RLVR via the Lens of Overtraining.** Yuan et al. Jun 2026. [2606.15455](https://arxiv.org/abs/2606.15455) [primary-verified, full text]
- **Results:**
  - With 8 rollouts, one observed success already gives Pass@256 ≈ 1 − (7/8)^256 ≈ 1. Most updates are therefore "overtraining" from the boundary's point of view.
  - Sankey tracking shows many initially unsolvable problems become solvable while others are lost.
  - Restricting updates to the zero-success bucket raises Pass@256 above the base model on hard benchmarks.
- **Setup:** Qwen2.5-Math-7B on MATH.

**When Pass@k Crossovers Are Real — and Why.** Chen Yang. Sep 2026, v3 Nov 2026. [2609.22547](https://arxiv.org/abs/2609.22547) [primary-verified]
- **Method:** paired inference with a prompt-level bootstrap.
- **Results:**
  - Among nine public RLVR checkpoints at 3k–16k token limits, only one narrowly meets the crossover criterion.
  - Asymmetric truncation can create, mask or reverse crossovers.
  - At 32k tokens, two 1.5B models show certified crossovers at k ≈ 10–60. Two 7B models show none.

**Entropy collapse.**
- Cui et al. [2505.22617](https://arxiv.org/abs/2505.22617) [primary-verified]: entropy collapse goes with performance saturation, R = −a·e^H + b. Proposes Clip-Cov and KL-Cov.
- DAPO [2503.14476](https://arxiv.org/abs/2503.14476) [primary-verified]: decoupled clipping and dynamic sampling.
- Dr. GRPO [2503.20783](https://arxiv.org/abs/2503.20783) [primary-verified]: identifies a GRPO optimisation bias that inflates response length.
- Beyond Pass@1 (SvS) [2508.14029](https://arxiv.org/abs/2508.14029) [primary-verified]: synthesises variant problems from the policy's correct solutions. This keeps entropy up, and Pass@32 improves by +18.3 on AIME24 and +22.8 on AIME25.

**Confounds.**
- Spurious Rewards [2506.10947](https://arxiv.org/abs/2506.10947) [primary-verified]: random rewards gave Qwen2.5-Math-7B +21.4 points on MATH-500, against +29.1 for true rewards.
- One-example RLVR [2504.20571](https://arxiv.org/abs/2504.20571) [primary-verified]: one example raised MATH500 from 36.0% to 73.6% for Qwen2.5-Math-1.5B.
- *Reasoning or Memorization?* [2507.10532](https://arxiv.org/abs/2507.10532) [primary-verified]: Qwen2.5 is contaminated on common benchmarks. On a leak-free generated arithmetic set (RandomCalculation), only accurate rewards help.

**Translation for Ananta**
- Ananta trains from scratch, so there is no "base model support" in the LLM sense. The analogue is the set of certificates the initial scorer's search reaches within budget.
- Report solve rate against checker-call budget, from tiny budgets to the largest affordable B_max:
  - initial scorer vs trained scorer vs symbolic baselines;
  - paired by problem;
  - several seeds.
- A trained scorer that only lowers the budget needed is **sharpening**. One that solves more problems at B_max is **boundary expansion**. Claim each separately.
- Concentrate updates on frontier problems (§9.5). Do not keep updating on problems that are already saturated.
- Generators make leak-free data easy. That is a real advantage over LLM benchmarks, provided splits group families (§9.9).

### 2.4 Collapse in self-training loops

**Model collapse and verification theory.**
- *The Curse of Recursion* [2305.17493](https://arxiv.org/abs/2305.17493) [primary-verified]: training on generated content makes "tails of the original content distribution disappear".
- *Self-Consuming Generative Models Go MAD* [2307.01850](https://arxiv.org/abs/2307.01850) [primary-verified]: "without enough fresh real data in each generation … quality (precision) or diversity (recall) progressively decrease".
- *Is Model Collapse Inevitable?* [2404.01413](https://arxiv.org/abs/2404.01413) [primary-verified]: replacing data collapses, while *accumulating* real and synthetic data avoids collapse.
- *Escaping Model Collapse via Synthetic Data Verification* [2510.16657](https://arxiv.org/abs/2510.16657) [primary-verified]: retraining guided by a verifier gives near-term gains but converges to the verifier's "knowledge center". Gains plateau unless the verifier is perfectly reliable.
- *When Sample Selection Bias Precipitates Model Collapse* [2606.13732](https://arxiv.org/abs/2606.13732) (ICML 2026) [primary-verified]: when the verifier sees only a biased slice, selection "turn[s] from a safeguard against collapse into a mechanism that precipitates it". It reports power-law diversity decay.
- [2610.40254](https://arxiv.org/abs/2610.40254) [primary-verified]: in a linear-regression analysis, tighter verification does not always lower risk.
- **Lesson:** RLS is exact, so the label-noise route is closed. The *selection* route is open: Ananta learns only from what its own search reaches. Guards are to accumulate generator data (never replace it), keep an exploration budget, and evaluate on independently sourced problems (§9.8).

**Self-Improving Transformers Overcome Easy-to-Hard and Length Generalization Challenges.** Lee, Cai, Schwarzschild, Lee, Papailiopoulos. Feb 2025. [2502.01612](https://arxiv.org/abs/2502.01612) [primary-verified, full text]
- **Setup:** a 14M-parameter LLaMA-style model (6 layers, 6 heads, d=384, no positional embeddings) trained **from scratch**. Each round it learns from its own slightly-harder outputs.
- **Results:**
  - Generalises from 10-digit to 100-digit addition.
  - Filtering by length and majority vote is "crucial". Without filtering, an "error avalanche" compounds across rounds into collapse.
  - Pretrained models speed up self-improvement.
- **Lesson:** small from-scratch models can self-improve on easy-to-hard curricula, which suits M4 scale. Exact checking replaces the weak filters.

**Self-feedback without ground truth.**
- *Can Large Reasoning Models Self-Train?* [2505.21444](https://arxiv.org/abs/2505.21444) [primary-verified]: majority-vote self-reward helps at first, then "reward hacking … resulting in sudden and complete performance collapse".
- TTRL [2504.16084](https://arxiv.org/abs/2504.16084) [primary-verified]: majority-vote rewards at test time, about +211% pass@1 on AIME 2024 for Qwen-2.5-Math-7B.
- INTUITOR [2505.19590](https://arxiv.org/abs/2505.19590) (ICLR 2026) [primary-verified]: self-certainty as an intrinsic reward.
- **Lesson:** Ananta must never substitute self-consistency or confidence for an RLS verdict.

---

## 3. Self-play and self-generated curricula

**STP: Self-play LLM Theorem Provers with Iterative Conjecturing and Proving.** Kefan Dong, Tengyu Ma. Jan 2025, v4 Mar 2025. [2502.00212](https://arxiv.org/abs/2502.00212) [primary-verified, full text]
- **Mechanism.** One LLM plays both conjecturer and prover.
  - **Conjecturer inputs:** a seed theorem, its proof and a lemma used in that proof.
  - **Conjecturer training set:** conjectures whose empirical pass rate is in **(0, 1/4]** and whose proofs use the seed lemma.
  - **Elegance filter:** drop the lowest 20% by (minimum proof length ÷ conjecture length).
  - **Diversity re-weighting:** a Wasserstein projection toward the distribution of *unproved* dataset statements, using embedding cosine cost. It stops the conjecturer collapsing onto one mode.
  - **Prover training set:** correct proofs of items with pass rate < 1/2, from a replay buffer of the last 3 iterations.
  - **Loss:** weighted cross-entropy, inversely proportional to the number of verified proofs per statement, with length and verification-time discounts.
  - **Final step:** re-train from the base model on all proofs with pass rate ≤ 1/4.
- **Results:**
  - Lean, 48 iterations: 3.6M conjectures, 241M proofs, 51.3B tokens.
  - Proves 28.5% of LeanWorkbook, against 13.2% for prior expert iteration.
  - At pass@3200: miniF2F-test 65.0%, ProofNet-test 23.9%, PutnamBench 8/644.
  - Ablation: only 131 of 2.5M proofs for 79K unproved statements were correct, so plain expert iteration plateaus.
  - A manual audit of 20 unproved LeanWorkbook statements found 13 unprovable.
- **Compute:** base model DeepSeek-Prover-V1.5-SFT (7B). K=32 proofs per item. The conjecturer gets the same per-iteration sample budget as the baselines.
- **Evidence standard:** cumulative pass-rate curves against tokens, compared with expert iteration and parallel sampling. One run per arm.
- **Lesson:**
  - The (0, 1/4] band, replay of the last few rounds, reciprocal weighting and final retrain-from-base carry over directly.
  - "Unproved" often means false. This confirms the journal's rule never to use unresolved problems as negatives.

**Scaling Self-Play with Self-Guidance (SGS).** Bailey, Wen, Dong, Hashimoto, Ma. Apr 2026, v2 Aug 2026. [2604.20209](https://arxiv.org/abs/2604.20209) [primary-verified, full text]
- **Mechanism:**
  - Three roles: Solver, Conjecturer and Guide. The Conjecturer writes a simpler related problem for each *unsolved* target.
  - Conjecturer reward is R_solve · R_guide:
    - R_solve = 0 if the solve rate is 0 or in the batch's top 30%, else 1 − s.
    - R_guide is an LLM score for relevance to the target and for cleanness.
- **Results:**
  - DeepSeek-Prover-V2-7B on D3k (3,323 Lean problems): a 7% higher asymptotic cumulative solve rate than the best RL baseline (REINFORCE½, with expert iteration close behind).
  - After 200 rounds it beats DeepSeek-Prover-V2-671B at pass@4.
  - Without the Guide, at about 4M generations, disjunctive conclusions rise toward 100% (base rate under 10%) and conclusion length to about 10× the dataset's. Fitted asymptote 65.5% vs 67.1% with the Guide.
  - Without conditioning on the target, generated problems are hard but "completely useless".
  - A frozen conjecturer (as in AlphaProof's test-time RL) helps at first, but the solver soon exhausts its distribution and training starves.
  - Entropy collapse under CISPO pushes solve rates to 0 or 1, which also starves the conjecturer.
- **Evidence standard:** scaling-law fits to cumulative solve rate. Fits are stable when 10–30% of the final data is removed or 50% of points are dropped. The authors warn against reading asymptote differences within 1.1%.
- **Lesson:** anchor curriculum generation to unsolved targets, and score it for relevance and non-degeneracy. Monitor complexity statistics. Keep the solver stochastic.

**A Theoretical Framework for Self-Play Theorem Proving Algorithms.** Thomas Chen, Zhiyuan Li. Jun 2026. [2606.01861](https://arxiv.org/abs/2606.01861) [primary-verified, abstract]
- **Results:** on a well-connected theorem graph, a reversible-random-walk conjecturer grows the proved set exponentially. Proposes a diversity measure motivated by "artificially complex and non-fundamental" conjectures.

**Learning Formal Mathematics From Intrinsic Motivation (Minimo).** Poesia, Broman, Haber, Goodman. Jun 2024, NeurIPS 2024 oral. [2407.00695](https://arxiv.org/abs/2407.00695) [primary-verified, full text]
- **Mechanism:**
  - Starts from axioms only, with a randomly initialised Transformer.
  - Constrained decoding produces well-formed conjectures conditioned on a target difficulty.
  - MCTS proof search uses the same model as policy and value.
  - **Hindsight relabelling:** a failed search still proves intermediate facts. Their proofs train the policy and also serve as *true conjectures* for the conjecturer, with difficulty measured as proof log-likelihood under the policy.
  - Difficulty is discretised by percentiles: the 10% least likely are "hard" and the 50% most likely "trivial".
- **Results:**
  - Domains: propositional logic, arithmetic and groups.
  - Proof lengths grow over iterations (groups: mean 2.67 → 5 steps).
  - Without hindsight, "training tends to collapse to … proposing only easy conjectures" in all three domains.
  - It improves on human-written problems (Kleene, Natural Number Game).
  - Stated limitation: the library stays fixed, so harder conjectures just get longer.
- **Compute:** 8.45M parameters (8 layers, d=512). Each run took 8–16 h on one A40. 5 iterations × 200 conjectures, with 1,000 MCTS expansions. 3 seeds with standard-error bands.
- **Lesson:** this is the closest **from-scratch, small-scale** precedent for Ananta. Its stated limitation, a fixed library, is exactly what Ananta's library should address.

**Self-Supervised Theorem Discovery in a Formal Axiomatic System.** Ota, Osa, Harada. Jun 2026, AI for Math Workshop @ ICML 2026. [2606.28747](https://arxiv.org/abs/2606.28747) [primary-verified, full text]
- **Mechanism:**
  - Works in a Hilbert-style propositional system.
  - Alternates proof search, which fills a goal buffer, with extraction of useful theorems.
  - **Generality filter:** keep only theorems that are not substitution instances of other candidates.
  - **Reprovability ranking:** prefer discovered theorems the current policy *cannot reliably re-prove*.
  - Extracted theorems become new actions. A new policy is trained each generation because the action space changes.
- **Results:**
  - Over 6 generations, extracted theorems numbered 20, 10, 5, 2, 1 and 0, a library of 38.
  - Covers 30% of 30 Kleene problems.
  - Supplying the extracted theorems as prompt lemmas improves GPT-4o and GPT-5 proof success.
- **Lesson:**
  - Generality under substitution plus hard-to-rederive is a principled admission rule, and it maps onto SOS identities (§9.6).
  - Ananta's energy scores states, not actions, so new library actions do **not** require a new network.

**Absolute Zero: Reinforced Self-play Reasoning with Zero Data.** Zhao et al. May 2025. [2505.03335](https://arxiv.org/abs/2505.03335) [primary-verified]
- **Mechanism:**
  - One model proposes code-reasoning tasks (deduction, abduction, induction) that a Python executor validates, then solves them.
  - The proposer's learnability reward is 0 if the mean solve rate r̄ = 0, else 1 − r̄.
- **Results:** the authors flag an "uh-oh moment" in a concerning reasoning chain and call for safety-aware training.
- **Lesson:** the learnability-shaped proposer reward is simple. It is only as good as the executor, so here it must be RLS.

**R-Zero: Self-Evolving Reasoning LLM from Zero Data.** Huang et al. Aug 2025. [2508.05004](https://arxiv.org/abs/2508.05004) [primary-verified, full text]
- **Mechanism:** a Challenger and a Solver co-evolve, with pseudo-labels from majority vote.
- **Results:**
  - Pseudo-label accuracy falls from 79.0% to 63.0% by iteration 3, while question difficulty rises.
  - Performance peaks then collapses. The 0.6B model peaks at step 15. The 4B model peaks later and drops sharply at step 60.
- **Lesson:** when the curriculum outruns the labeller, collapse follows. Exact RLS labels prevent this, but only for problems RLS can decide.

**Other zero-data self-play.**
- SPIRAL [2506.24119](https://arxiv.org/abs/2506.24119) (ICLR 2026): zero-sum games.
- *Self-Questioning Language Models* [2508.03682](https://arxiv.org/abs/2508.03682): a proposer and solver given only a topic prompt.
- *Language Self-Play* [2509.07414](https://arxiv.org/abs/2509.07414).
- All [primary-verified, abstract].
- None has an exact verifier for proofs.

**AlphaProof: Olympiad-level formal mathematical reasoning with reinforcement learning.** Hubert … Silver (39 authors). *Nature* 651:607–613, 12 Nov 2025. [doi:10.1038/s41586-025-09833-y](https://doi.org/10.1038/s41586-025-09833-y) [primary-verified, full text via Europe PMC]
- **Mechanism:**
  - AlphaZero-style RL in Lean on about 80M autoformalised problems, from about 1M natural-language problems.
  - Actors are asked to **prove or disprove** each statement. Disproof goes through a negation transformation.
  - A matchmaker assigns problems and adaptive compute and tracks per-problem statistics. "Statements that are successfully disproved are not retried."
  - **Test-time RL (TTRL):** Gemini, prompted with 791 curated (problem, variant) pairs, generates variants of the target: simplifications, generalisations, lemma proposals and analogies. A focused AlphaZero RL then trains on that curriculum. Attempts stop once the target is proved.
- **Results:**
  - Scaling tree search from 2 TPU-minutes to 12 TPU-hours adds more than 10 points on formal-imo and PutnamBench-test.
  - TTRL adds about 15 more points over a 12-TPU-hour search.
  - At IMO 2024, P1, P2 and P6 each needed 2–3 days of TTRL.
  - A low-compute refutation mode disproved 99%, 98% and 7% of incorrect candidate answers for P1, P2 and P6.
- **Compute:**
  - Main RL about 80,000 TPU-days.
  - Autoformalisation about 100,000 TPU-days.
  - TTRL roughly 50 TPU-days per problem at first, then "hundreds of TPU days".
- **Lesson:**
  - Train proving and refuting together, as RLS's PROVED and REFUTED already allow.
  - Keep per-problem statistics with adaptive budgets.
  - Treat test-time variant curricula as a **separately budgeted** evaluation mode.

**HyperTree Proof Search for Neural Theorem Proving.** Lample et al. May 2022. [2205.11491](https://arxiv.org/abs/2205.11491) [primary-verified]
- **Mechanism:** AlphaZero-inspired search with online training.
- **Results:**
  - Metamath held-out set: 65.4% with HTPS alone, 82.6% with online training on unproved theorems.
  - miniF2F-curriculum: from 31% to 42% "with a similar computational budget".

**Mastering Chess and Shogi by Self-Play (AlphaZero).** Silver et al. Dec 2017. [1712.01815](https://arxiv.org/abs/1712.01815) [primary-verified]
- The search-plus-learning template.

**LADDER.** Simonds, Yoshiyama. Mar 2025. [2503.00735](https://arxiv.org/abs/2503.00735) [primary-verified]
- **Mechanism:** recursive generation of simpler variants for integration problems, checked numerically.
- **Results:**
  - Llama 3.2 3B goes from 1% to 82% on undergraduate problems.
  - A distilled Qwen2.5 7B reaches 73% on the MIT Integration Bee qualifier, and 90% with test-time RL on variants.
- **Lesson:** variants that recursively simplify a hard target are a cheap curriculum. Their correctness must come from the checker, not the generator.

**Discovering New Theorems via LLMs with In-Context Proof Learning in Lean (CPL).** Kasaura et al. Sep 2025, v4 Jun 2026. [2509.14274](https://arxiv.org/abs/2509.14274) [primary-verified]
- **Mechanism:** a conjecturing-and-proving loop conditioned in context on the model's own verified theorems and proofs.
- **Results:** improves the rate of discovering hard-to-prove theorems.

**Further curriculum work.**
- MASS [2603.03524](https://arxiv.org/abs/2603.03524) [primary-verified]: per-instance synthetic curricula meta-learned by bilevel optimisation, at an ICLR 2026 RSI workshop.
- VERIFY-RL [2602.07559](https://arxiv.org/abs/2602.07559) [primary-verified]: decompositions that are verifiable by construction, with symbolic-differentiation rules. Reports hardest-tier accuracy rising from 32% to 68%.
- FERMAT [2511.14778](https://arxiv.org/abs/2511.14778) (NeurIPS 2025 spotlight) [primary-verified]: an RL environment for theory formation with evolved "interestingness" measures.
- AlphaGeometry2 [2502.03544](https://arxiv.org/abs/2502.03544) [primary-verified].
- **Survey:** *Recursive Self-Improvement in AI* [2607.07663](https://arxiv.org/abs/2607.07663) [primary-verified, abstract] reviews 1,250 papers. It orders improvement signals in a "verification hierarchy" from formal verifiers (strongest) to intrinsic self-assessment (weakest).

**Polynomial-inequality and SOS learning (domain context).**
- NSPI, *From LLM-Generated Conjectures to Lean Formalizations* [2605.15445](https://arxiv.org/abs/2605.15445) (ICML 2026) [primary-verified]: an LLM proposes approximate SOS, symbolic refinement makes it exact, then Lean certifies.
- APPIRL [2503.06592](https://arxiv.org/abs/2503.06592) [primary-verified]: RL selects a Krivine basis for an LP formulation.
- [2608.00326](https://arxiv.org/abs/2608.00326) is cited in the journal and was seen only in search results [secondary].
- My searches found **no** SOS or inequality work with an iterated, verifier-filtered self-improvement loop of the kind proposed here [secondary: absence of evidence from search].

---

## 4. Library learning and lemma reuse

**DreamCoder.** Ellis et al. Jun 2020. [2006.08381](https://arxiv.org/abs/2006.08381) [primary-verified]
- **Mechanism:** wake-sleep learning that "alternately extends the language with new symbolic abstractions and trains the neural network on imagined and replayed problems".
- **Lesson:** this is the origin of the "sleep = abstraction + dreaming" structure in §9.7.

**Top-Down Synthesis for Library Learning (Stitch).** Bowers et al. Nov 2022, POPL 2023. [2211.16605](https://arxiv.org/abs/2211.16605) [primary-verified]
- **Results:** corpus-guided top-down abstraction synthesis is "3-4 orders of magnitude faster" than DreamCoder's compressor, uses about 2 orders of magnitude less memory, and compresses comparably.
- **Lesson:** a practical compressor for mining SOS-certificate abstractions. Twitch already applies it to prover terms.

**LLM library builders.**
- LILO [2310.19791](https://arxiv.org/abs/2310.19791) (ICLR 2024).
- ReGAL [2401.16467](https://arxiv.org/abs/2401.16467) (ICML 2024).
- TroVE [2401.12869](https://arxiv.org/abs/2401.12869).
- Voyager [2305.16291](https://arxiv.org/abs/2305.16291), a skill library.
- All [primary-verified, metadata or abstract].

**LEMMA: Bootstrapping High-Level Mathematical Reasoning with Learned Symbolic Abstractions.** Li, Poesia, Costilla-Reyes, Goodman, Solar-Lezama. Nov 2022, NeurIPS'22 MATH-AI workshop. [2211.08671](https://arxiv.org/abs/2211.08671) [primary-verified, full text]
- **Mechanism:**
  - Expert iteration plus an abstraction step.
  - Solutions are rewritten with new higher-level actions chosen by greedy compression.
  - Two projections are used: SeqAbs (axiom sequences) and RelAbs (positions relative to the arguments).
- **Results:**
  - Abstractions help in every tested domain (equations and fractions).
  - Trained on equations and evaluated on equations-hard, vanilla ConPoLe drops from 92% to 45.5%, and ConPoLe + RelAbs from 99.5% to 60%.
- **Lesson:** compression over verified solution traces produces macro-actions that help both search and generalisation. This works with a small, non-LLM agent.

**Peano.** Poesia, Goodman. Nov 2022. [2211.15864](https://arxiv.org/abs/2211.15864) [primary-verified, abstract]
- Learns procedural abstractions in a small formal environment.

**LEGO-Prover: Neural Theorem Proving with Growing Libraries.** Wang et al. Oct 2023. [2310.00656](https://arxiv.org/abs/2310.00656) [primary-verified, abstract]
- **Results as reported by the authors:**
  - miniF2F-valid 48.0 → 57.0, test 45.5 → 50.0.
  - "Over 20,000 skills".
  - The skills ablation went from 47.1 to 50.4.

**Library Learning Doesn't: The Curious Case of the Single-Use "Library".** Berlot-Attwell, Rudzicz, Si. Oct 2024, NeurIPS'24 MATH-AI workshop. [2410.20274](https://arxiv.org/abs/2410.20274) [primary-verified, full text]
- **Results on LEGO-Prover's released logs:**
  - More than 20,000 lemmas, of which 1,233 (about 6%) were ever given to the prover.
  - Exactly one verbatim reuse.
  - A no-sharing ablation solved only 1 fewer problem: 12 validation problems, 50 attempts, GPT-4o-mini, 2 trials.
- **Results on TroVE (MATH):**
  - A 15-function library with 3 successful reuses in 3,201 questions.
  - Gains are explained by self-consistency and ensembling. An ablation without reuse matched or beat the baseline (Welch tests, Bonferroni-corrected).

**LLM Library Learning Fails: A LEGO-Prover Case Study.** Same authors. Apr 2025. [2504.03048](https://arxiv.org/abs/2504.03048) [primary-verified, full text]
- **How reuse was measured:**
  - Direct reuse means verbatim text or the lemma's name appears.
  - Soft reuse uses a normalised Levenshtein distance with free insertions. Survival curves are compared against two controls: lemmas never retrieved, and unrelated 2019 AFP lemmas.
- **Reuse results:**
  - Verbatim reuse was 0 in every setting.
  - One name reuse appeared across 189 successes, from 57,419 attempts with 583 lemmas in prompts. That proof was not verified.
  - Soft-reuse curves could not be told apart from the controls.
- **Cost:**
  - Measured in token dollars, with embedding cost excluded, which favours LEGO-Prover.
  - LEGO-Prover cost 5.84× the Draft-Sketch-Prove baseline (DSP) per attempt with 4o-mini, 5.94× with gpt-4o and 14.23× with o3-mini.
- **Accuracy at matched compute:**

  | Model and miniF2F subset | DSP | LEGO-Prover |
  | --- | ---: | ---: |
  | 4o-mini, full test set | 35.9±0.9 | 17.5±0.9 |
  | gpt-4o, 20% subset | 23.1±1.2 | 23.8±1.2 |
  | o3-mini, 5% subset | 19.4±4.8 | 19.4±9.6 |

  These are 3 trials. DSP with more attempts stays within one standard deviation or ahead.
- **Recommendations:**
  - Report equal-compute accuracy together with direct and soft reuse.
  - Build synthetic tests with a known correct library.
  - Prefer symbolic refactoring, or training rewarded for compression, over library learning done purely in prompts.

**DreamProver: Evolving Transferable Lemma Libraries via a Wake-Sleep Theorem-Proving Agent.** Zhang, Sun, Bi, Geng, Ma, Li, Si (Toronto and Berkeley; the audit's last author is a co-author). Apr 2026. [2604.26311](https://arxiv.org/abs/2604.26311) [primary-verified, full text]
- **Mechanism:**
  - **Wake:** prove training theorems with the current library under a fixed attempt and correction budget. Decompose recursively into intermediate theorems when direct proof fails.
  - **Sleep:** cluster, abstract and refine candidate lemmas. Lemmas are verified formally.
  - **Forgetting:** when the library reaches capacity, the least-used lemmas are evicted, which keeps it under 100 lemmas.
- **Results:**
  - Libraries were built from 100 training problems per domain.
  - On the test sets, 58% of training-set lemmas are reused, contributing to 71% of proved theorems.
  - Ablation on three inequality benchmarks (567NEQ, ChenNEQ, MO-INT):

    | Variant | Problems solved |
    | --- | ---: |
    | Full DreamProver | 104 |
    | Without iterative refinement | 76 |
    | Without clustering (oversized library) | 53 |
    | No library | 55 |
    | LEGO-style retrieval | 61 |

  - Reports 50% shorter proofs and 48% fewer tokens. Library-learning tokens are at most about equal to inference tokens.
- **Evidence gaps:** the ablation table does not state matched budgets. There is no per-lemma removal and no seeds.
- **Lesson:**
  - Compact, abstract, capacity-capped libraries are what helped. Oversized libraries hurt.
  - Usage counts come from final proofs, which is stronger than retrieval counts.
  - Per-lemma removal is still missing. Ananta should add it.

**VeriBase.** Zhang et al. Nov 2026. [2611.01743](https://arxiv.org/abs/2611.01743) [primary-verified, abstract]
- **Results:** a verification library built from 4,191 programs raises task success by up to 17.0% and cuts proof time by up to 21.4%. Families of declarations are generalised together and checked in Lean.

**LeanAgent.** Kumarappan et al., ICLR 2025. [2410.06209](https://arxiv.org/abs/2410.06209) [primary-verified]
- Lifelong premise retrieval; see §6.

**Synthesis for Ananta**
- Two library designs have evidence: symbolic abstraction mined by compression and verified (DreamCoder, Stitch, LEMMA, Twitch, 2606.28747), and compact, curated, capacity-capped libraries (DreamProver).
- Large, retrieval-heavy, prompt-only libraries have counter-evidence.
- **No work reviewed** shows per-lemma removal at matched budget across seeds on held-out families. That experiment would be Ananta's distinguishing evidence.

---

## 5. Equational theories and strong symbolic search

**The Equational Theories Project.** Bolan et al. (34 authors). Dec 2025. [2512.07087](https://arxiv.org/abs/2512.07087) [primary-verified, full text]
- **Scope:**
  - 4,694 laws, giving 22,028,942 implications.
  - Launched September 2024. The main goal was reached on 14 April 2025.
  - Counting each law with itself there are 22,033,636 ordered pairs: 8,178,279 true (37.12%) and 13,855,357 false. The laws fall into 1,415 equivalence classes.
- **What settled what:**
  - Only 10,657 true implications (0.13%) needed a direct proof. The rest follow by transitivity and duality.
  - Trying every magma of size ≤4 refutes 13,632,566 implications using 524 magmas. That is 61.9% of all implications and 96.3% of the false ones.
  - Prover9 proves all true implications (max_weight 55). Citing Janota, Vampire 5.0 proves all true ones, 99.97% in under 500 instructions.
  - About two dozen refutations needed one-off constructions. E1729 ⊭ E817 took months and more than 4,000 lines of Lean.
- **Tools:** Vampire, Prover9/Mace4, Duper, Z3, MagmaEgg (built on egg), the Lean `egg` tactic and Kissat.
- **Trust:**
  - Prover outputs were rebuilt as Lean proofs and checked with lean4checker and lean4lean. `native_decide` was banned.
  - Lean checks the generating set. Closure is computed by external programs.
  - A quantifier-scope error in Prover9 input produced "false proofs of E677 ⊨fin E255".
- **AI/ML:**
  - LLMs were of "fairly limited" use. Automated provers were "significantly more effective".
  - A CNN reached 99.7% on a random 60/20/20 split of implication pairs (random-label control 49.99%), and 92.2% on a 0.1/0.1/99.8 split.
  - A shuffled-graph control "has not been performed yet". [inference: random splits of pairs from a relation closed under transitivity leak labels.]

**Rózsa: Certified Equational Reasoning.** Kissas. Oct 2026. [2610.26467](https://arxiv.org/abs/2610.26467) [primary-verified, full text]
- **Mechanism:**
  - 14 bounded stages in a hand-chosen order:
    - exhaustive tables of size 2–3;
    - structured models of size 2–5;
    - breadth-first derivation search to depth 4 (3,500 states);
    - random tables of size 4–5;
    - structured and affine models of size 6–17;
    - a recording-completion portfolio;
    - table repair;
    - a six-element constraint search;
    - one fixed infinite "ray" model.
  - Proofs are stored as derivation graphs, checked in Python, and emitted as shared Lean `have` lemmas. Countermodels are checked with `decideFin!`.
  - The Python search is untrusted.
- **Results:**
  - Official run: 199/200.
  - Local reruns, with 0 certificates rejected:
    - main set 199/200;
    - long-chain true pairs (15–19 graph edges apart) 197/200;
    - "boundary" set needing infinite countermodels 147/821 (17.9%), all from the one ray model and 6 of 110 hypotheses.
  - Main-set times: median 2.835 s, maximum 186.5 s. Certificates: median 255 B, maximum 40,292 B.
  - The one miss ended with 3,415.84 s of budget unused, because of the stage caps.
- **Compute:** 3,600 s per problem. Certificates capped at 50,000 B, or 20,000 B for countermodels.
- **Evidence gaps:** no learning. An optional LLM fallback was off in the local runs; whether it was used officially is unknown. No ablations. One rerun per set. Development sets were reused.

**Twitch: Learning Abstractions for Equational Theorem Proving.** Axelrod, Johansson, Smallbone. Mar 2026. [2603.06849](https://arxiv.org/abs/2603.06849) [primary-verified, full text]
- **Mechanism:**
  - Twee proof terms are converted to λ-terms. Stitch mines the top-10 abstractions, with arity ≤5 and no higher-order abstractions.
  - **From failed attempts:** lemmas derived before the timeout are ranked by |proof| / |statement|², and the proofs of the top-k are mined.
  - **From solved problems in a domain:** keep abstractions with speedup t(P)/t(P⊕A) ≥ τ, then re-compress.
  - Abstractions **re-weight** term selection in Twee and do not change the search space.
  - Added as axioms they sometimes help more (LAT075-1: 250 s → 10 s), but with 10 axioms timeouts rise sharply.
- **Results:**
  - 1,041 TPTP UEQ problems. "Hard" means rating ≥0.9 and Twee fails within 1,000 s, which leaves 70.
  - Abstractions from failed attempts solved 11/70. Domain abstractions solved 18/70, including those 11.
  - 12 of the problems solved are rated 1.00.
  - About 25 more problems are solved within 300 s, and runtime roughly halves on problems already solved.
- **Compute:** one AMD EPYC 9354 core.
- **Evidence gaps:** the only baseline is plain Twee. Results are the best over 8–12 configurations, with no variance reported. Learning time is excluded from the reported times.

**What this means for Ananta**
1. **Separate lemmas from hints.**
   - A verified lemma extends the action space and must be replayed (RLS `lemma` rule).
   - An advisory hint only reorders search, so it cannot affect soundness. Admit it by measured speedup on training problems.
   - Twitch shows both effects. As axioms, hints can help or badly hurt.
2. **Build the baseline portfolio first.** Rózsa and the ETP show that a staged portfolio of bounded searches with exact certificates is very strong. For SOS, the journal's step 2B plays that role: enumeration, meet-in-the-middle, beam, backtracking, and SDP with rational rounding.
3. **Magma implications are a strong second domain.**
   - The ETP's 22M labels come with Lean-checkable evidence.
   - Strong learning-free baselines exist.
   - The remaining headroom is mostly in infinite countermodels and long derivations.
   - Splits must group equivalence classes, duals and implication chains.
   - The Prover9 quantifier error supports the journal's independent statement encoder.

---

## 6. Continual learning and consolidation

**Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories.** Behrouz, Hashemi, Javanmard, Mirrokni (Google; Cornell). Jun 2026, v2 Jul 2026. [2606.03979](https://arxiv.org/abs/2606.03979) [primary-verified, full text of the local v2 PDF]
- **Mechanism:**
  - "Self-modify" is architectural. The model builds on Nested Learning / Hope's Continuum Memory System: MLP blocks updated at different frequencies.
  - **Consolidation (NREM):** when a fast block is due an update, the update is computed but not applied.
    - The student is the updated model plus a new masked low-rank MoE expert in the next slower block.
    - Only that expert is trained, by "Knowledge Seeding": GKD-style on-policy distillation plus "Learning to Imitate". That RL reward mixes a 0/1 semantic match from a frozen reward model with Levenshtein similarity to the teacher's samples.
    - Then the update is applied and the fast block's old experts are reset.
  - **Dreaming (REM):**
    - The model samples dreams while routers pick random experts.
    - It keeps the top-k by gradient-based importance, plus b random ones.
    - Each dream trains a LoRA copy, rewarded 1 if a downstream metric improves (ReST-EM).
- **Results (avg@16, AIME-24/AIME-25/HMMT-25):**

  | Model | Base | GRPO | OPSD | Sleep |
  | --- | --- | --- | --- | --- |
  | Qwen3-8B | 73.8/68.1/42.4 | 76.4/68.1/44.9 | 76.6/67.4/45.1 | 79.2/69.0/46.1 |
  | Qwen3-1.7B | 49.8/34.5/25.7 | 51.0/38.6/26.1 | 51.6/40.0/28.1 | 53.2/40.2/29.3 |

  - The training data for this experiment is not stated.
  - Ablation on Qwen3-8B: removing expansion gives 78.2/67.9/44.9, worth about one point.
  - No-context SQuAD, n=1/200: Sleep 48.1/44.3, four-level Sleep 48.9/46.2, SEAL 46.7/43.2. Without Dreaming: 35.7/36.2, the largest ablation effect.
  - ARC (Llama-3.2-1B): Sleep 80, SEAL 72.5, test-time training 10.
  - Continual-learning and long-context results are figures only.
- **Compute and evidence:**
  - Adds "5 MLP blocks with dimension 64" and leaves the active parameter count unchanged.
  - At equal steps SFT is about 4× cheaper. To match Sleep's scores, SFT needs 4.3/3.6/4.8× the wall-clock time (App. B.5).
  - No seeds, error bars, hardware details or limitations section. Not compute-matched.
  - The SEAL numbers in its Table 3 match SEAL's v1 table. SEAL v2 reports 58.2 at n=200 with full fine-tuning. Settings may differ, and the Sleep paper does not discuss this.
- **Lesson:** treat it as an unreplicated design idea. Two parts transfer cheaply:
  1. Dreaming: self-generated data kept only if it measurably improves validation.
  2. Expansion plus self-distillation into fresh capacity.
  - Test both against plain retraining with equal gradient steps (§9.7).

**Self-Adapting Language Models (SEAL).** Zweiger, Pari, Guo, Akyürek, Kim, Agrawal (MIT). Jun 2025, v2 Sep 2025. [2506.10943](https://arxiv.org/abs/2506.10943) [primary-verified, full text]
- **Mechanism:**
  - The model writes "self-edits": synthetic data and/or training configurations.
  - An inner loop runs SFT on the self-edit. The reward is downstream improvement.
  - The outer loop is ReST-EM, because GRPO and PPO were "unstable".
- **Results:**
  - ARC with Llama-3.2-1B: SEAL 72.5, test-time training without prior RL 20, ICL 0.
  - SQuAD single passage: 47.0, against 46.3 for GPT-4.1 synthetic data.
  - Continued pretraining at n=200 (full fine-tuning): 58.2 vs 59.4.
  - Two ReST-EM iterations suffice.
  - Sequential self-edits forget gradually: SEAL is "susceptible to catastrophic forgetting", though it runs "without complete collapse".
- **Compute:** each self-edit evaluation takes 30–45 s. 750 inner loops take about 6 h on 2×H100.
- **Lesson:** "keep self-generated data only if training on it measurably improves a held-in metric" is a usable reward. At Ananta's size each inner loop takes seconds. A retention term is required.

**Test-time training.**
- Akyürek et al. [2411.07279](https://arxiv.org/abs/2411.07279) [primary-verified, metadata].
- Hardt & Sun [2305.18466](https://arxiv.org/abs/2305.18466) [primary-verified, metadata].
- AlphaProof's TTRL (§3) is the verified-domain version.

**RL's Razor: Why Online Reinforcement Learning Forgets Less.** Shenfeld, Pari, Agrawal. Sep 2025. [2509.04259](https://arxiv.org/abs/2509.04259) [primary-verified, full text]
- **Results:**
  - At matched new-task performance, forgetting is predicted by the forward KL E_{x∼new}[KL(π₀‖π)]. R² is 0.96 on ParityMNIST with a 3-layer MLP and 0.71 for LLMs. Weight-change measures do much worse (R² 0.34–0.58).
  - On-policy sampling is the cause. "1–0 Reinforce", which is SFT on the model's own correct samples, behaves like GRPO. Offline SimPO with negatives behaves like SFT.
- **Lesson:** on-policy expert iteration with exact labels is the low-forgetting regime. Forward KL between successive scorers' Boltzmann distributions makes a cheap drift monitor.

**Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting.** Chen, Razin, Narasimhan, Chen (Princeton). Oct 2025, ICML 2026. [2510.18874](https://arxiv.org/abs/2510.18874) [primary-verified, full text]
- **Results:**
  - GRPO forgets far less than SFT across Llama and Qwen at 1–8B. For example, Llama-3.1-8B SFT loses 27.8/38.5/36.4 points on IFEval/MMLU/Countdown, against GRPO's 3.4/−0.2/−0.5.
  - KL regularisation is not the cause.
  - "Self-SFT" on data sampled *once* from the initial policy forgets severely. "Iterative-SFT", which regenerates data each epoch, gives "mild to no forgetting".
- **Lesson:** regenerate training states every round from the current scorer's search. Never train repeatedly on a one-time dump.

**Continual Learning via Sparse Memory Finetuning.** Lin et al. (FAIR). Oct 2025. [2510.15103](https://arxiv.org/abs/2510.15103) [primary-verified, full text]
- **Mechanism:** a 1.3B model with a 1M-slot memory layer. Only the top-t slots, ranked by TF-IDF of access counts against background data, are updated.
- **Results:** NaturalQuestions F1 drops 89% under full fine-tuning, 71% under LoRA and 11% under sparse memory, at matched learning.
- **Lesson:** per-lemma or per-family slots updated sparsely are a cheap option. This is one study only.

**LoRA Learns Less and Forgets Less.** Biderman et al. May 2024, TMLR. [2405.09673](https://arxiv.org/abs/2405.09673) [primary-verified, abstract]

**Overcoming catastrophic forgetting (EWC).** Kirkpatrick et al. Dec 2016. [1612.00796](https://arxiv.org/abs/1612.00796) [primary-verified, metadata]
- In LeanAgent, EWC caused "excessive plasticity" (below).

**LeanAgent: Lifelong Learning for Formal Theorem Proving.** Kumarappan et al. Oct 2024, ICLR 2025. [2410.06209](https://arxiv.org/abs/2410.06209) [primary-verified, full text]
- **Mechanism:**
  - The curriculum orders theorems by e^(proof steps).
  - The retriever is trained progressively, one epoch per repository.
  - Search is best-first.
- **Results:**
  - Proved 155 previously unproved ("sorry") theorems across 23 repositories.
  - Mathematics in Lean (MIL): 72.4, against 48.3 for ReProver and 55.2 for ReProver+.
  - Reports stability and plasticity metrics: WF5, FM, BWT and others.
  - Proofs exploited unintended constructs, for example `0 = 1` placeholder statements.
- **Compute:** single runs. 4×A100, 4–9 days.
- **Lesson:**
  - Track forgetting metrics for each family on a frozen probe set.
  - The trusted kernel must validate statements, which RLS does.

**Sleep-time Compute.** Lin et al. Apr 2025. [2504.13171](https://arxiv.org/abs/2504.13171) [primary-verified]
- Offline pre-computation over contexts, with no weight consolidation. Do not confuse it with the Sleep paper.

**Synthesis**

| Mechanism | Evidence | Cost at 10^4–10^6 parameters on M4 | Use in Ananta |
| --- | --- | --- | --- |
| On-policy regeneration (expert iteration from the current scorer's search) | Strong: two groups, five LLM families and a 3-layer MLP (2509.04259, 2510.18874) | Free; it is the loop | Core |
| Accumulating replay of verified data (never replace) | Strong for collapse (2404.01413). Moderate for forgetting: LeanAgent's full merge lowered plasticity | Trivial | Core |
| Retrain from init on the cumulative buffer | ReST-EM transfer; STP final retrain | Minutes | Sleep phase |
| Averaging weights with the base or previous model | Goedel-Prover-V2: interior optimum for pass@N | Trivial | Sleep phase; choose α on dev families |
| KL anchor or EWC | Weak, or negative in LeanAgent | Trivial | Monitor only |
| Sparse slot updates | One study: 11% vs 71–89% forgetting | Cheap | Optional, per-lemma slots |
| Upward distillation into new capacity | One group, no seeds, about 1 point | Cheap | Optional, ablated |
| Dreaming selected by measured improvement | SEAL; Sleep's largest ablation effect | Seconds per inner loop | Sleep phase, ablated |

---

## 7. Evidence standards: how the strongest papers separate self-learning from extra compute

1. **Matched-budget arms on the binding resource.**
   - Polu 2022: same compute for expert iteration and search-only.
   - STP: same per-iteration sample budget; curves against tokens.
   - HTPS: "similar computational budget".
   - 2612.08936: arms matched on generated tokens. It also reports that machine time, not tokens, was binding, and that matching tokens left learning rate and step size unmatched.
   - LEGO audit: cost counted per attempt, with mining and maintenance included. This is the test the original paper failed.
2. **Seeds and evaluation noise.**
   - Pass@1 standard deviation is 5–15 points across 20 seeds on AIME'24 and AMC'23. Average over 10 seeds for small sets [2504.07086](https://arxiv.org/abs/2504.07086) [primary-verified].
   - Re-evaluating the same checkpoint disagreed on 303/2,000 problems (2612.08936).
   - Use IQM and stratified bootstrap intervals over tasks [2108.13264](https://arxiv.org/abs/2108.13264) (NeurIPS 2021) [primary-verified, metadata].
   - Seeds and implementation matter [1709.06560](https://arxiv.org/abs/1709.06560) [primary-verified, metadata].
3. **Paired inference over problems, not pointwise error bars.** 2609.22547: adjacent pass@k values reuse the same samples, and more prompts add more statistical power than deeper sampling.
4. **Curves and asymptotes, not single budgets.**
   - Rankings flipped between half and full budget (2612.08936).
   - SGS fits scaling laws to cumulative solve rate and checks fit stability.
   - AlphaProof reports solve rate against compute per problem, in TPU-hours for search and TPU-days for TTRL, without the amortised training cost.
5. **Strong non-learning baselines at the same budget.**
   - Repeated sampling is a strong baseline when a verifier exists. Coverage rises log-linearly with samples, for example SWE-bench Lite from 15.9% to 56% at 250 samples [2407.21787](https://arxiv.org/abs/2407.21787) [primary-verified].
   - Compute-optimal test-time scaling [2408.03314](https://arxiv.org/abs/2408.03314) [primary-verified, metadata].
   - Unbiased pass@k estimator [2107.03374](https://arxiv.org/abs/2107.03374) [primary-verified, metadata].
   - Ananta's equivalents: the frozen scorer with N× budget, and the symbolic portfolio.
6. **Held-out families and leakage control.**
   - Leak-free generated test sets (2507.10532).
   - Manual audits of provability (STP).
   - Statement validation (LeanAgent's exploits; ETP's Prover9 error).
   - The LEGO-Prover release that, per the audit, initialised with test queries.
7. **Behavioural evidence for mechanism claims.**
   - Reuse measured directly (LEGO audit).
   - Habit statistics (2612.08936).
   - Degeneracy statistics (SGS).
   - Ablations of the component claimed to matter (Minimo hindsight; SGS guide; DreamProver library).
8. **Selection discipline.** Do not choose arms or checkpoints on cheap proxies (2612.08936). Predeclare budgets and stopping points. Keep a fresh blinded split for confirmatory claims (journal).

---

## 8. Comparison table

| Work | Verifier | Self-learning loop | Curriculum source | Library or memory | Anti-collapse guards | Evidence standard | Scale | Lesson for Ananta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ExIt 2017 / AlphaZero 2017 | Game outcome | Search → imitate → search | Self-play | None | Search keeps exploring | Ablations | Large | The template |
| Polu 2022 | Lean | Expert iteration | Statements of varied difficulty | None | n/a | **Same compute vs search-only** | Large LM | Expert iteration beats search alone |
| ReST-EM 2023 | Answer check | Generate, filter, fine-tune base | Fixed set | None | **Restart from base each round** | Held-out transfer | PaLM-2 | Retrain from init |
| HTPS 2022 | Metamath, Lean | Online AlphaZero-style | Unproved theorems | None | n/a | Similar budget | Large | Online training helps (65.4 → 82.6) |
| Minimo 2024 | Peano type checker | Conjecture + MCTS proving | Self-conjectures, difficulty-conditioned | Fixed (stated limitation) | **Hindsight relabelling** | **3 seeds** | **8.45M params, 1 GPU** | From-scratch precedent |
| LEMMA 2022 | Environment | Expert iteration + abstraction | Task distribution | **Compression-mined macros** | n/a | Held-out, harder split | Small agent | Macros help generalisation |
| Self-Improving Transformers 2025 | Weak filters | Self-generated harder data | Easy → hard | None | Length and majority filters | Error-avalanche analysis | **14M, from scratch** | Small models can bootstrap |
| STP 2025 | Lean, Isabelle | Conjecturer + prover (expert iteration) | **Pass rate (0, 1/4]**, seed-lemma reuse | None | **Elegance filter, Wasserstein re-weighting, final retrain** | Token-matched curves, single run | 7B, 51.3B tokens | Frontier band, replay window |
| SGS 2026 | Lean | Solver + conjecturer + guide | Variants of *unsolved* targets | None | **Guide (relevance, cleanness)**, entropy care | **Scaling-law asymptotes, fit checks** | 7B, 200 rounds | Anchor curriculum to targets, monitor degeneracy |
| AlphaProof 2025 | Lean | AlphaZero RL; **test-time RL** | 80M autoformalised; TTRL variants | None | Prove *and* disprove; matchmaker | Compute-per-problem curves | ~180k TPU-days | Separate test-time budget; refutation |
| R-Zero 2025 | **Majority vote** | Challenger + solver | Self-questions | None | Consistency filter | Iteration curves | 0.6–8B | Label noise causes collapse |
| 2612.08936 (2026) | Lean | Expert iteration vs GRPO, value model | Proof-length band | None | KL anchor after hacking | **Matched tokens, paired CIs, noise estimate**, single runs | 4B + 2B, 4×3090 | Expert iteration ≈ GRPO; value model matters |
| Goedel-Prover-V2 2025 | Lean | Expert iteration + RL | **Scaffolded synthesis** | None | **Model averaging; pass rate (0, 0.75]** | Large benchmarks | 8B/32B | Averaging restores pass@N |
| LEGO-Prover 2023 / audit 2025 | Isabelle | Prompt library | Fixed | 20k lemmas | None | **Audit: matched cost, reuse metrics** | API LLMs | Reuse ≈ 0; gains vanish |
| DreamProver 2026 | Lean | Wake-sleep library | Training sets, decomposition | **<100 lemmas, eviction** | Capacity cap | Usage stats; no-library ablation (no seeds) | API LLMs | Compact library wins; oversized hurts |
| 2606.28747 (2026) | Hilbert system | Search + theorem extraction | Goal buffer | **Generality + reprovability** | n/a | Independent Kleene set | Small | Admission by substitution generality |
| Twitch 2026 | Twee (UEQ) | Mine abstractions, re-run | Failed attempts, solved domain | **Hints, not lemmas** | Hints cannot change the search space | Plain Twee only; parameter sweeps | 1 CPU core | Separate hints from lemmas |
| Rózsa 2026 | Lean | None (staged search) | n/a | Derivation sharing | n/a | Official benchmark, no ablations | CPU | Baseline bar |
| ETP 2025 | Lean (generating set) | Human + ATP collaboration | n/a | Implication graph | n/a | Full enumeration | Community | Labels, baselines, split hazards |
| Sleep 2026 | Reward model or metric | Consolidation + dreaming | Dreams | New experts | Distil, reset fast blocks | **No seeds; not matched** | 1–8B | Dreaming by measured improvement |
| SEAL 2025 | Downstream metric | Self-edits + ReST-EM | Self-edits | Weights | None (forgets) | Small task sets | 1–7B | Inner-loop reward works |
| RL's Razor / Retaining by Doing 2025 | Task reward | RL vs SFT | n/a | n/a | **On-policy data** | Pareto sweeps, several families | MLP to 8B | Regenerate data each round |

---

## 9. A concrete self-learning loop for Ananta

### 9.1 Design principles taken from the literature

1. **The only teacher is the exact verifier.** Labels come only from RLS evidence: a verified certificate, a checked counterexample, or a checked necessary-condition violation. Unresolved means unlabelled (STP's audit; R-Zero; SRT).
2. **On-policy expert iteration is the learning rule.** The current E_θ drives search, RLS labels the trees, and E_θ trains on its own outcomes (ExIt, Polu, 2612.08936, RL's Razor, Retaining by Doing).
3. **The curriculum sits at the frontier and is anchored to targets.**
   - Spend effort on low-but-nonzero success, plus a quota of zero-success targets with their exact sub-goals.
   - Stop spending updates on saturated problems.
   - Variants must be relevant to unsolved targets and non-degenerate.
   - Sources: STP, SGS, Goedel-V2, 2606.15455, 2510.02230, Minimo.
4. **Knowledge must be compact, verified and audited.**
   - Admit library items by substitution generality, compression and measured utility.
   - Cap the library and evict unused items.
   - Freeze it before evaluation and prove its effect by removal (LEGO audit, DreamProver, 2606.28747, Twitch).
5. **Consolidate deliberately.** Accumulate data and never replace it. Retrain from init periodically. Average weights. Monitor drift and probe-set retention (2404.01413, ReST-EM, STP, Goedel-V2, LeanAgent).
6. **Each piece must win its own matched-compute, multi-seed ablation on held-out families before it is kept** (§7).

### 9.2 Objects, labels and their scope

These follow the journal's contract and the RLS v1 and proof-tree interfaces.

- **Problem** `p`: ∀x∈ℝⁿ, p(x) ≥ 0 over ℚ. Each problem carries its family ID and split. Its verdict is PROVED, REFUTED or UNKNOWN.
- **State** `s = (p, C, m, r)`:
  - `C` is an append-only list of weighted squares (w_i, q_i), or lemma instances.
  - `m` is the number of slots remaining.
  - `r = p − Σ w_i q_i²` is the exact residual from `inspect_partial`.
  - Repair search, which deletes or replaces squares, uses separate states and labels.
- **Actions:**
  - insert a square from a support dictionary pruned by the Newton polytope;
  - change a coefficient (repair mode);
  - `apply-lemma(ℓ, σ)`: add a substitution instance of a library identity, using the RLS `lemma` rule with its `map`.

  E_θ scores **states**, so new library actions need no new network. (Contrast 2606.28747, which retrains its policy each time the action space grows.)

**Labels:**

| Label | Exact condition | Scope | Permanence |
| --- | --- | --- | --- |
| `POS_viable(s)` | `s` is a prefix (canonical order) of a certificate RLS verified. Or, in hindsight, `s`'s residual `r` was later PROVED with ≤ m squares or lemma instances. | Append-only completion within `m` slots | Permanent: the certificate is replayable |
| `NEG_blocked(s)` | `inspect_partial` returns `partial.negative_residual`, a rational probe x₀ with r(x₀) < 0. Appending squares only adds nonnegative terms, so no append-only completion exists in **any** SOS language. | Language-independent for append-only | Permanent |
| `NEG_refuted(s)` | `p` is REFUTED by `check_counterexample`, so no certificate exists for any state of `p` | Problem level | Permanent. Cap its share: these are easy negatives |
| `NEG_bounded(s)` | Exhaustive enumeration in a *declared* bounded language Λ with `m` slots finds no completion | Tagged (Λ, m) | **Invalidated** when Λ changes, for example new lemmas or rational weights (journal: scope and invalidation) |
| `INVALID(witness)` | `check_candidate` returns `INVALID`: identity mismatch, or a negative weight | Complete-witness validity | Permanent |
| unlabelled | Budget exhausted, timeout, resource limit, UNKNOWN | — | **Never a negative** |

### 9.3 Data flow for each round k

```
Inputs: θ_k (energy scorer), L_k (frozen library snapshot, hash h_k), pool P (train families + variants),
        replay buffer D (all labelled pairs so far), RLS version v (pinned)

1  SAMPLE   B_k ← curriculum_sampler(P, stats)                    # §9.5: frontier band, zero-success quota,
                                                                    #       saturation skip, retention quota
2  SEARCH   for p in B_k (parallel): tree_p ← best_first(p, E_θk, L_k, budget=b checker calls,
                                                          T (Boltzmann temperature), ε exploration, visited set)
3  LABEL    every node → RLS: check_candidate / inspect_partial(probes) / check_counterexample / check_proof
                                                                    # §9.2 labels; dependencies recorded
4  HINDSIGHT  (a) open states with small residual r → residual subproblems (inherit family ID) → P
              (b) when a residual is later PROVED → relabel ancestor states POS_viable
              (c) the sum S = Σ w_i q_i² actually built is a certified target; add with difficulty
                  d = −log π_θk(certificate) (Minimo-style), only if non-degenerate (§9.8)
5  PAIRS    (s⁺, s⁻) within the same problem and same remaining budget m; s⁻ preferentially the
            lowest-energy blocked/bounded state (on-policy hard negatives); per-problem weight ∝ 1/#certs;
            cap pairs per problem → D (accumulate; never replace)
6  TRAIN    θ_{k+1} ← few epochs on mix(current round, replay D, generator-teacher fraction τ_g)
            (pairwise logistic loss; separate viability and validity heads)
7  LIBRARY  candidates ← mine(verified training certificates) → RLS verify (parameters as variables)
            → admission tests (§9.6) → L_{k+1} (cap C, eviction by least use) → snapshot hash h_{k+1}
8  GATE     zero false acceptances; probe-set retention; drift KL; habit/degeneracy stats (§9.8)
            → accept θ_{k+1}, or roll back / raise replay / switch to retrain-from-init
9  SLEEP    every K rounds (§9.7): consolidate library; retrain from init or average; dreaming
10 LOG      the journal's evaluation contract: revision + diff, versions, split and library hashes,
            seeds, trees, decisions, proof objects, counters, timings
```

### 9.4 What is trained on what

| Component | Trained on | Never trained on | Objective |
| --- | --- | --- | --- |
| E_θ viability head | Pairs from **on-policy** search trees: `POS_viable` vs `NEG_blocked`, `NEG_bounded` (in scope) or `NEG_refuted` (capped), same problem and same `m` | Unlabelled states; held-out or dev problems; planted witnesses as *inputs* | Pairwise logistic, ℓ = log(1 + exp(E(s⁺) − E(s⁻))) (journal) |
| E_θ validity head | Verified complete witnesses vs `INVALID` complete witnesses for the same problem | Same | Pairwise logistic |
| Generator-teacher signal (separately credited) | Prefixes of planted certificates. Hard negatives from the bounded exhaustive teacher, as in the pilot | — | Same losses. Fixed share τ_g, "real data accumulation". Ablated |
| Matched control: policy/value network | The same pairs and outcomes | Same | Cross-entropy and value regression |
| Variant generator (v0) | **Not learned.** Symbolic operators with a bandit over operator and parameter choice. Reward is the lagged frontier progress on the parent targets | — | — |
| Library | **Not a network.** Mined and admitted by rule. Its effect is measured only by removal | — | — |

The pilot's mined-energy result came from an exhaustive *teacher*, which is the SFT-like regime. The self-learning claim is the difference between the on-policy arm and the teacher-only arm at equal gradient steps and search budget (§9.10, A2 vs A3).

### 9.5 Curriculum and replay

- **Per-problem statistics.** Keep attempts and successes per round, first-solved round, a "solved then lost" flag (2606.15455's entry/loss tracking), and the best certificate size.
- **Sampling weights:**
  - Frontier band. Estimated solve probability in (0, 1/4] gets the highest weight (STP), and (1/4, 3/4] gets medium.
  - Zero-success quota of about 20%. Each such target is attempted directly, and spawns its residual subproblems and symbolic variants (SGS: condition generation on unsolved targets).
  - Saturated problems (≥3/4 in each of the last 3 rounds) get a retention quota of about 10% and are otherwise skipped. This is the "overtraining" and winner-take-all fix (2606.15455, 2510.02230; Goedel-V2's (0, 0.75] band).
- **Symbolic variant operators.** Each applies only to *training-family* targets, and each variant inherits the parent's family ID.
  1. Residual extraction: the exact sub-goal.
  2. Restriction to a face of the Newton polytope. By the classical face restriction, if p is SOS then each face restriction is SOS. It is a cheap, frequently easier sub-problem.
  3. Specialising variables (x_i := 0, x_i := x_j).
  4. Perturbing coefficients within the family's range.
  5. Removing a planted square: a generator-side "simplification".

  Every variant's truth comes from RLS. An unresolved variant stays unlabelled.
- **Relevance and non-degeneracy, a symbolic stand-in for SGS's Guide.**
  - Score each variant by the overlap of its support and Newton polytope with the parent's.
  - Reject variants that are **sums of already-certified targets**. These are SOS by union, the SOS analogue of SGS's degenerate disjunctions. Detect them by checking whether the variant's certificate is a union of existing ones.
  - Cap degree, term count and coefficient height growth.
  - Re-weight accepted variants toward the distribution of unsolved targets in a feature space: a Wasserstein projection as in STP, or simple stratification.
- **Replay.**
  - Accumulate all labelled pairs, stratified by family and difficulty.
  - Each round's batch is the current round's pairs plus a replay sample (STP uses a window of the last three iterations; keep the full archive for the sleep phase).
  - Weight per problem in inverse proportion to its number of verified certificates (STP).
  - Keep a fixed generator-teacher share τ_g as the "real data" anchor against selection-bias collapse (2404.01413, 2606.13732). Tune τ_g on dev, and include 0 as an arm.

### 9.6 Library growth, admission, eviction and freezing

**What a lemma is.** A lemma is an SOS identity P(y) = Σ_j c_j g_j(y)², with c_j ≥ 0 in ℚ, over *pattern variables* y.
- RLS verifies it as a polynomial identity in y, so parameters are just more variables.
- For any polynomial substitution σ: y → ℚ[x], applying σ to both sides preserves the identity, so P(σ(x)) is SOS. Lemma application is therefore the RLS `lemma` rule with a `map`.
- Every use is checked by `check_proof`, which returns dependency IDs. Library bugs cannot cause false acceptance; they can only waste budget.
- Statements are content-addressed by `lemma_id`.

**Two tiers.**
- **Verified lemmas:** new macro-actions.
- **Advisory hints:** ordering or weighting patterns, which cannot affect soundness. Twitch shows the two behave differently.

**Mining**, from verified *training* certificates only:
- (i) recurring sub-certificates, found by anti-unification of square groups under variable substitution (Stitch-style compression over certificate expression trees);
- (ii) residual subproblems solved in several families;
- (iii) hindsight targets.

**Admission.** All tests use training families.
1. RLS-verified identity, with replay from the stored certificate. Record its scope: an SOS identity over ℚ, valid under any polynomial substitution.
2. **Generality.** It must not be a substitution instance of an admitted lemma. If it generalises one, replace that lemma (2606.28747).
3. **Compression.** The description length of the verified training corpus drops by at least τ_c (DreamCoder, Stitch, LEMMA).
4. **Cross-family support.** It occurs in at least 2 training families.
5. **Measured utility, with E_θ frozen.** Re-solving a held-in sample of training problems with L ∪ {ℓ} instead of L gives a speedup of at least τ_s, or more solves, at the same checker budget (Twitch's t(P)/t(P⊕A) filter).
6. **Optional hardness signal.** Prefer lemmas the current search cannot reliably re-derive (2606.28747's reprovability).

**Capacity.** Cap the library at C, starting at 32–64. The in-progress `proof.py` has `MAX_LEMMAS = 64` per request. When the cap is reached, evict the least-used lemma by usage in verified proofs (DreamProver). Oversized libraries hurt (DreamProver: 53 < 55).

**Freezing and provenance.**
- Each round ends with a snapshot hash. Evaluation loads only frozen snapshots.
- Lemma provenance lists its source problem IDs, and **all must be in the training split**.
- Exclude lemmas that transitively depend on an evaluation target (journal).
- If the RLS version changes, re-replay every lemma and certificate (journal's invalidation rule).

**Accounting.** Mining, verification and utility tests count against the arm's total compute (LEGO audit).

### 9.7 The sleep phase

Run it every K rounds. Each part is ablated separately.

- **(a) Library consolidation.** This is the DreamCoder/DreamProver sleep. Re-mine over the full verified corpus, re-run admission, evict, and re-compress.
- **(b) Scorer consolidation.**
  - Option 1: train a **fresh** E_θ from init on the full archive D (ReST-EM; STP's final retraining).
  - Option 2: continue training.
  - Option 3: average weights with the previous checkpoint, θ = (1−α)θ_prev + αθ_new, choosing α on dev families with the large-budget solve rate (Goedel-V2).
  - Option 4, optional: grow capacity and distil the previous scorer's energies on its own recent search states into the larger one. This is the Sleep paper's "Knowledge Seeding" analogue; its evidence is weak.
- **(c) Dreaming.**
  - Generate candidate variant batches.
  - For each batch, run a short inner loop on a *copy*: search, RLS labels, a few training steps.
  - Keep only batches that raise held-in validation solve rate at a fixed budget (SEAL/Sleep-style selection by measured improvement). Discard the rest, but log them.
  - At 10^4–10^6 parameters an inner loop takes seconds.

### 9.8 Safeguards: collapse modes, guards and monitors

| Failure mode (where it was observed) | Guard | Monitor or alarm |
| --- | --- | --- |
| Label noise, error avalanche (Lee 2025; R-Zero 79% → 63%; SRT) | Only RLS-checked labels. No self-consistency or confidence rewards | Any false acceptance halts the run and reopens step 1. Cross-check every certificate by independent replay |
| Hacking of proxy or step rewards (2612.08936: bare claims 19% → 54%) | Train only on terminal or exactly-checked labels. Residual norms are features, not rewards | Habit statistics: certificate size, share of residual-increasing edits, macro share |
| Degenerate curriculum (SGS: toward 100% disjunctions, 10× length; Minimo without hindsight) | Variants anchored to targets; relevance score; reject sums of certified targets; complexity caps; hindsight relabelling | Degree, term-count and coefficient-height distributions of variants vs the target distribution |
| Diversity or entropy collapse; winner-take-all (Yue 2025; 2510.02230; 2606.15455; Cui 2025) | Exploration ε; temperature T; frontier-band sampling; skip saturated problems; weight averaging | Solve rate vs budget out to B_max; share of problems at 0 or 1 success (curriculum starvation, as in SGS's CISPO) |
| Selection-bias collapse (2606.13732; 2510.16657 "knowledge center") | Generator-teacher share τ_g; independently sourced evaluation set; exploration | Coverage on independent sets; unseen-family gap |
| Forgetting (SEAL; LeanAgent; RL's Razor) | On-policy regeneration; accumulating replay; retrain from init; averaging | Frozen probe set: per-family solve rate must stay within δ of the best so far (paired CI). Forward KL between successive scorers' Boltzmann distributions on round-k states |
| Library bloat or irrelevance (LEGO 20k lemmas, about 6% ever retrieved; DreamProver oversize) | Admission tests; cap C; eviction | Per-lemma citations from dependency IDs; dead-lemma rate |
| Scope error: a bounded-language negative reused after the language changes (journal) | (Λ, m) tags; invalidation on language change | Count of stale-scope labels; must be 0 |

### 9.9 Leakage controls

- **Family-level splits.** Group variable renamings, sign symmetries, scaled duplicates, related source problems and all corruptions of one target into one split (journal). For magmas, group equivalence classes, duals and implication chains (§5).
- **Canonical hashing.** Every training item, variant, hindsight target and lemma statement is canonicalised (variable permutation, sign, scaling) and hashed. Any collision with a dev or held-out hash is dropped and logged.
- **Generation stays on the training side.** Variants and residuals are generated only from training-family items. Test-time adaptation (AlphaProof-style TTRL from the target alone) is a **separately declared and budgeted** evaluation mode.
- **Hard separation of artifacts.** The training process cannot read evaluation splits: a separate directory, hash-pinned, with a CI test. The evaluation harness loads only frozen θ and L snapshots by hash. This guards against failures like the LEGO-Prover release that initialised with test queries.
- **Feature-vector exclusion.** Keep the pilot's rule of withholding test feature vectors.
- **Controls.**
  - Independent problems: literature inequalities and inequalities outside the generator.
  - False controls, refuted by exact negative evaluation.
  - **True controls outside the grammar** for abstention, for example the Motzkin polynomial: nonnegative but not SOS, so the correct output is UNKNOWN.

### 9.10 Ablations, the claim each proves, and the statistics

All arms share the search algorithm, edit menu, RLS version, family splits and **total compute**. Total compute is counted in checker calls, scorer forward passes, training steps, variant generation, library mining and wall-clock time on the M4. Report both per-problem test budgets with amortised training cost, and total-cost matching at the actual query volume (journal).

| Arm | Change | Claim it can support |
| --- | --- | --- |
| A0 | Symbolic portfolio: enumeration, meet-in-the-middle, filtered greedy and beam, backtracking with propagation, SDP with rational rounding | The bar. Learning must beat it where it leaves room (journal step 2B) |
| A1 | Frozen round-0 scorer with the search budget extended to equal total compute | "Learning beats search alone" (Polu 2022) |
| A2 | Teacher-only training (planted prefixes and exhaustive negatives), same gradient steps | Separates the generator's credit |
| A3 | On-policy expert iteration (core loop, no curriculum, no library) | **Self-learning adds value** (A3 vs A2, A1) |
| A4 | A3 + hindsight relabelling + residual subproblems | Exact sub-goals beat the plateau (Minimo, STP) |
| A5 | A4 + symbolic variants, with relevance and degeneracy filters; vs random variants; vs frozen operator mixture | Curriculum design matters (SGS, STP) |
| A6 | A5 + library | **Recursive knowledge helps.** Run with controls: no library; *no sharing* (mined within each family only); *shuffled* library of the same size and complexity; flat facts vs typed relations (journal); **per-lemma removal** on held-out; whole-library removal |
| A7 | Sleep variants: (a), (b) options 1–4, (c), each alone | Which consolidation works |
| A8 | Test-time adaptation per held-out target, budget counted | Test-time RL value (AlphaProof, LADDER), reported separately |
| Planted-library task | Families whose certificates compose K hidden parametric identities | Mined-library precision and recall up to substitution; removal must hurt (LEGO audit's recommendation) |

**Statistics.**
- At least 5 training seeds for confirmatory arms; 3 for exploratory ones.
- Paired by problem and family. Stratified bootstrap intervals with IQM across families (2108.13264).
- Re-evaluate checkpoints twice to measure evaluation noise (2612.08936).
- Report solve rate against budget out to B_max, separating sharpening from boundary expansion (§2.3).
- Predeclare budgets, stopping rounds and selection on dev families. Never select on cheap proxies.
- Use a fresh blinded split for any confirmatory claim.
- Zero false acceptances is a precondition for any correctness claim (journal).
- Fit cumulative solve rate against compute for asymptote comparisons, checking fit stability (SGS).

### 9.11 Configuration at M4 scale

**Measured here (2026-12-22).** On this M4, single-threaded, with Python 3.14 (the free-threaded build on PATH), the working-tree RLS was timed on 200 random ternary quartics, each built from 3 planted squares of quadratics:
- `check_candidate`: about **7,400 calls/s**;
- `inspect_partial`: about **14,700 calls/s**, with one probe each.

Checking is cheap at pilot scale. Scorer inference and Python search overhead will dominate. Profile both before fixing budgets. The free-threaded build may allow threaded parallel search across the 10 cores; verify that RLS is thread-safe first.

**Starting configuration** (estimates to be replaced by measurements):

| Item | v0 setting |
| --- | --- |
| Scorer | Pilot MLP (2,784 parameters) as a control. Main model: a permutation-invariant set-Transformer over typed monomial, coefficient and factor records, 2–4 layers, width 64–128 (about 10^5–10^6 parameters). Ceiling at M4 scale is about 10^7 (Minimo 8.45M; Lee et al. 14M, from scratch). PyTorch MPS, MLX or NumPy |
| Families | Pilot family as a regression check. Then the journal's harder slice: 4–5 variables, 4–6 factors, sparse sextics, and cancellation-heavy cases. Run only where A0 leaves room |
| Round | 1,000–3,000 targets; budget b = 500–5,000 checker calls; Boltzmann T and ε = 0.1–0.2 tuned on dev |
| Rounds | 10–20, with sleep every 3–5 rounds |
| Library | C = 32–64; τ_c, τ_s set on dev. Twitch-style τ_s ≥ 1.5× is a starting point [inference] |
| Seeds | 3 for exploratory runs; ≥5 for the arms A2, A3, A6 and A1 that carry claims |
| Logging | Full search trees compressed, kept per round. Pairs and certificates kept forever |

### 9.12 Scaling path and decision gates

| Gate | Pass condition (held-out families, matched compute, ≥5 seeds, CI excluding 0) | If it fails |
| --- | --- | --- |
| G0 | Slices exist where A0 leaves meaningful room | Keep symbolic methods as the solver. Move learning upstream to choosing invariants or representations (journal) |
| G1 | A3 > A2 and A3 > A1 | Self-learning adds nothing over the generator's supervision. Stop scaling the scorer |
| G2 | A4 or A5 > A3 on the hard slice, and degeneracy monitors stay flat | Keep the best curriculum only |
| G3 | A6 > A5 with mining charged; ≥ m lemmas cited in ≥2 held-out families; per-lemma removal hurts; shuffled library does not help; planted-library task recovered | Treat the library as an engineering cache, not a scientific claim |
| G4 | The chosen sleep variant keeps probe retention within δ while improving | Default to retrain-from-init each round |
| G5 | All of the above replicate on a fresh blinded split | Only then scale model size, domains or rented compute |

**Scaling path.**
- **S1, on the M4:** the SOS families above. Lean replay of admitted lemmas once journal step 2A lands.
- **S2, on the M4 or a few rented GPUs:**
  - scorer up to 10^7 parameters;
  - more rounds;
  - the magma second domain, using ETP labels and learning-free baselines (magmas of size ≤4, Vampire, Rózsa-style staging);
  - the test-time adaptation mode.
- **S3:** Lyapunov certificates with coupled obligations, where library templates (shared V, multiplier patterns) are most likely to pay off. Use asymptote fits to decide whether more compute is worth it.
- Model size grows only after G1–G5 (journal: "Require a reproducible improvement over the strongest applicable comparator on independent held-out families at matched cost before increasing model size").

### 9.13 Risks and open questions

- **Generator artifacts.** Planted families may teach generator quirks. Alternative factorisations can cross families (journal). Use independently sourced problems and unseen generator families.
- **Sharpening only.** Expert iteration may only reduce the budget needed. That is still useful, but it must be claimed as efficiency, not new capability (§2.3).
- **Library payoff in SOS.** Plain square insertion is already compositional, so lemmas may pay off mainly in structured families (AM-GM chains, Lyapunov templates). The planted-library task tests this cheaply before spending effort.
- **Moving interface.** The RLS proof-tree and lemma interface is uncommitted and changing. Pin the version in every artifact, and re-replay on change.
- **Thin evidence for "sleep".** The Sleep paper's results lack seeds and matched compute, so components (b4) and (c) are hypotheses, not defaults.

---

## 10. Items not verified or left open

- **Venues not confirmed:** DreamCoder (often cited as PLDI 2021), STaR (NeurIPS 2022), HTPS (NeurIPS 2022), the EWC journal version and the Nature version of *The Curse of Recursion*. None of these labels is relied on above.
- **[secondary]:**
  - NSPI's use of progressive GRPO, from a search summary.
  - Seed-Prover's "lemma pool", from DreamProver's related work.
  - The content of [2608.00326](https://arxiv.org/abs/2608.00326), seen only in search results.
- **Papers cited by Rózsa but not checked:** arXiv 2609.00706, 2508.15856 and 2602.16324.
- **Not found:**
  - Any SOS or inequality work with an iterated, verifier-filtered self-improvement loop.
  - Any library-learning work with per-lemma removal at matched budget across seeds.
  - These gaps are where Ananta's experiments would be new evidence.
