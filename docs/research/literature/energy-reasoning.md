# Energy-based reasoning, verifiers and latent refinement: literature survey for SLEB

| | |
| --- | --- |
| Scope | Energy-based transformers and successors; energy/verifier-guided reasoning and search; learned verifiers and PRMs vs exact checkers; contrastive training of energies; test-time optimization in continuous space then decoding; latent/recurrent reasoning; calibration with UNKNOWN outcomes. |
| Window | Mainly 2024 to 22 December 2026; older foundations where they still set the bar. |
| Context | Ananta = proposer + exact RLS checker (rational SOS proof trees) + SLEB energy trained from checker outcomes. Read with `docs/research/papers/sleb.md` (§h.1: the SLEB §6.3 gradient is wrong; §h.2: Appendix B labels are unchecked; §h.4: energy must score candidates *before* verification) and the literature table in `ANANTA_RESEARCH.md`. |
| Tags | **[verified]**: the arXiv abstract page (or proceedings page) was opened in this review and the claim matches its title/abstract. **[inferred]**: my reading, extrapolation or memory of details beyond the abstract; check before relying on it. Numbers are the authors' reported results. Nothing was replicated. |
| Status | Complete. Written incrementally after a previous attempt was lost to a network outage. |
| Date | 2026-12-22 |

## 0. Verification of the journal's citations

`ANANTA_RESEARCH.md` (§"Closest prior work", items 1–2) cites five works by ID. Each abstract page was opened on 2026-12-22; EBT, EBR and EMS were also read in full text (`pdftotext`).

| Journal label | ID | Title on arXiv (first author, date) | Verdict |
| --- | --- | --- | --- |
| EBT | [2507.02092](https://arxiv.org/abs/2507.02092) | *Energy-Based Transformers are Scalable Learners and Thinkers* (Gladstone, 2025-07-02) | **Verified.** |
| EBR | [2611.08977](https://arxiv.org/abs/2611.08977) | *Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model* (Chen, Gladstone, …, 2026-11-06) | **Verified.** The journal's gloss "optimizes latent states and explicitly reports second-order training costs" is correct: §3.1 and the Limitations say training through descent "requires second-order derivatives", mitigated by truncated backprop over the last H = 7 steps and custom kernels. [verified] |
| EMS | [2612.07853](https://arxiv.org/abs/2612.07853) | *Unifying Reasoning and Planning through Energy Minimization* (Rodriguez, 2026-12-04) | **Verified.** "Separates fixed-energy training from inference search" is correct (time-invariant energy; γ not given to the model). "Reports a tradeoff between more starting points and more optimization steps" is **only partly supported**: the paper says compute "can be allocated to more refinement steps or more candidates", sweeps each axis separately (candidate count, Fig. 6; refinement steps, Fig. 4) and reports diminishing returns past 128–512 candidates. I did not find a matched-cost steps-vs-starts frontier. [verified for the text; "no joint frontier" is inferred from a grep of the full text] |
| "Learning to Coordinate Symbolic Tools" | [2608.00326](https://arxiv.org/abs/2608.00326) | *Learning to Coordinate Symbolic Tools: LLM Agents for Verified Sum-of-Squares Certificates* (Chen, Patel, Hoffmann, 2026-07-31) | **Verified.** SFT on 1.35M synthetic examples over eight auxiliary polynomial tasks, then GRPO with symbolic rewards; SymPy tools at evaluation; exact expansion check; 78.96% verified weighted-SOS success vs 44.73% for base model + tools, on **same-generator** held-out problems. This upgrades `self-learning.md`'s "[secondary]" tag for this ID. [verified] |
| NSPI | [2605.15445](https://arxiv.org/abs/2605.15445); PMLR v306 [zuo26f](https://proceedings.mlr.press/v306/zuo26f.html) | *From LLM-Generated Conjectures to Lean Formalizations: Automated Polynomial Inequality Proving via Sum-of-Squares Certificates* (Zuo, Zhao, He, 2026-05-14) | **Verified.** The arXiv page and the PMLR page carry the same title. LLM proposes approximate SOS → symbolic refinement to exact SOS → Lean certification; up to 10 variables. The journal's description is accurate. [verified] |

None of the five IDs is wrong. The only correction is EMS's tradeoff wording.

## 1. Energy-based transformers and their 2025–26 successors

### 1.1 EBT (Gladstone et al., [2507.02092](https://arxiv.org/abs/2507.02092))

- **Setup.** A transformer E_θ(x, ŷ) scores input/candidate pairs; prediction is gradient descent ŷ_{i+1} = ŷ_i − α∇_ŷE_θ(x, ŷ_i) from an initial guess. Text tokens are predicted as continuous distributions over the vocabulary, so the relaxation is built in. [verified: abstract, §3.2]
- **Training is not contrastive.** The loss is ordinary cross-entropy (text) or MSE (images) on the *endpoint* of the unrolled optimization, backpropagated through the whole unroll, which needs Hessian-vector products. [verified: §3.2, lines "requires second-order derivatives (i.e., gradients of gradients)"] This is the "train the optimizer, not the density" route: no negatives, no partition function.
- **Three landscape regularizers are essential:** a replay buffer (longer effective trajectories), Langevin-style noise during training descent, and randomized step size and step count. The ablation (Table 2) shows that removing randomized step size "nearly eliminates" thinking gains and removing Langevin noise trades multi-candidate (self-verification) performance for single-path performance. [verified]
- **Inference-time compute has two axes:** "thinking longer" (more descent steps) and "self-verification" (optimize N candidates, return the lowest energy). [verified]
- **Reported results:** up to 35% higher scaling rate than Transformer++ in pretraining; 29% more improvement from System 2 Thinking on language tasks; tested up to 800M parameters. [verified: abstract, Limitations]
- **Stated limitations:** extra hyperparameters (step size, steps) cause unstable training if mis-set; more expensive training and inference; trouble with highly multimodal targets because training assumes a locally convex landscape. [verified: Limitations]
- **For Ananta.** EBT's energy is a *learned verifier of compatibility*, trained only from data likelihood. It has no notion of a checker outcome. Its self-verification is BoN selection by energy, which is exactly the pre-verification ranking role the SLEB critique (§h.4) assigns to the energy. The multimodality limitation matters: a polynomial usually has many valid SOS certificates. [inferred]

### 1.2 EBR: energy-based recurrent reasoners (Chen, Gladstone et al., [2611.08977](https://arxiv.org/abs/2611.08977))

- **Idea.** Replace the learned transition z_{t+1} = f_θ(z_t, x) of HRM/TRM-style looped models by gradient descent on a scalar latent energy, z_{t+1} = z_t − α∇_zE_θ(z_t; x). One function then gives refinement (gradient), candidate scoring (value) and stopping (convergence). [verified: abstract, §3]
- **Training.** HRM/TRM-style deep supervision in segments; truncated BPTT through the last H = 7 steps (second-order); projected Langevin dynamics with states renormalized to unit RMS; randomized step count and step size per segment; stablemax cross-entropy on decoded states. [verified: §3.1, App. A]
- **Convergence loss.** A score p_n = σ((δ − r_n)/κ) from the relative latent change r_n is trained with BCE against *whether the decoded prediction is correct*. Correct trajectories are pushed to become stationary; incorrect ones to keep moving. Stopping therefore needs no extra halt head. [verified: eqs. 4–5] This is the closest published analogue to "train the energy so that its fixed points coincide with checker-accepted outputs". [inferred]
- **State-based Explorative Modeling (SXM).** K parallel trajectories per input are rolled out without gradients; only the trajectory best matched to *some* valid solution is supervised (forward selection, then reverse selection of the target from the valid set Y(x)); unselected trajectories persist. Y(x) may be incomplete. [verified: §3.2] This is a min-over-K ("best-of-many") loss, designed for multi-solution problems. [verified]
- **Results.** Four algorithmic benchmarks (Sudoku-Extreme, Maze-Hard, N-Queens, Graph Coloring); 1.8M parameters; 99.4% single-sample / 99.9% multi-sample on Sudoku-Extreme, "345× less inference compute than the next-best model"; 87.4% on Maze-Hard; near-100% validity and state-of-the-art coverage of distinct solutions on the multi-solution tasks. Single H200 GPU per run. Baseline numbers come from the original papers. [verified]
- **Caveat.** Trained with four iterations, it keeps improving with more descent, with diminishing gains. [verified] Tasks are fixed-size grids with cheap exact validity, so they say nothing direct about variable-size symbolic certificates. [inferred]

### 1.3 EMS: Energy Minimization Search (Rodriguez et al., [2612.07853](https://arxiv.org/abs/2612.07853))

- **Objective.** One time-invariant energy trained with (i) explicit-energy **Equilibrium Matching**: corrupt y_γ = γy + (1 − γ)ε and regress ∇_yE_θ(x, y_γ) onto λ(ε − y)(1 − γ), with γ *not* given to the model; plus (ii) optional **InfoNCE** over task-specific perturbed negatives, sharing γ and ε with the positive: L = L_EqM + βL_CL. [verified: eqs. 2–4, Alg. 1] No differentiation through the optimizer, so no second-order terms. [verified: related-work contrast with IREM/EBT]
- **Inference.** P particles from Gaussian noise, K gradient steps (seven search variants tested, including ULA and PEM), argmin energy, decode. Energies can be composed from local pieces (rows/columns, clauses) following Oarga & Du. [verified]
- **Key ablation for Ananta.** Contrastive supervision is decisive: without it EMS solves **0/100** 3-SAT formulas, and 8-Queens success falls from 100 to 77. [verified] Gradient-matching alone shapes directions, not the ranking of valid vs invalid points.
- **Cost.** 8-Queens: 2,688 evaluations/instance vs 5,377,024 for DiffEBM+PEM; 3-SAT: 64.7/100 solved vs 57 for pretrained DiffEBM (DiffEBM reports 91 after a full-formula fine-tune that is missing from its released code). [verified]
- **Limitations stated.** Many steps or candidates when started from noise; task-dependent architectures and search settings; unreliable long-horizon trajectory stitching. [verified]

### 1.4 Other successors and relatives (2024–26)

| Work | What it does | Relevance | Tag |
| --- | --- | --- | --- |
| IRED, Du et al. [2406.11179](https://arxiv.org/abs/2406.11179) | Energy diffusion: a sequence of annealed energy landscapes for reasoning/decision tasks | Baseline EMS and EBR compare against; needs noise-level conditioning | [verified] |
| IREM, Du et al. [2206.15448](https://arxiv.org/abs/2206.15448) | Iterative reasoning as energy minimization, trained through the optimizer | The 2022 template EBT scaled up | [verified] |
| Compositional energy minimization (DiffEBM), Oarga & Du [2510.20607](https://arxiv.org/abs/2510.20607) | Learns energies of small subproblems and sums them at test time for larger instances | Directly suggestive for SOS: a certificate is a sum of local terms; compose per-monomial/per-factor energies [inferred] | [verified] |
| Equilibrium Matching, Wang & Du [2510.02300](https://arxiv.org/abs/2510.02300) | Learns the equilibrium gradient of an implicit energy; sampling by gradient descent with adaptive steps | EMS's training signal | [verified] |
| Explorative Modeling, Gladstone et al. [2607.27372](https://arxiv.org/abs/2607.27372) | Explore K candidate matches between generations and data, train on the best | Source of EBR's SXM; a min-over-K loss for many-mode targets | [verified] |
| EBT-Policy, Davies et al. [2510.27545](https://arxiv.org/abs/2510.27545) | EBT for robot policies; some tasks converge in two inference steps | Evidence EBT training transfers off text; not reasoning | [verified] |
| Equilibrium Transformers (EqT), Jafari et al. [2511.21882](https://arxiv.org/abs/2511.21882) | Per-token latent refinement by descent on an unsupervised consistency energy | Unsupervised energy terms only; no verifier | [verified] |
| EBM-CoT, Chen et al. [2511.07124](https://arxiv.org/abs/2511.07124) | An EBM calibrates latent thought vectors of an implicit CoT model toward low-energy, consistent regions, base LM frozen | Latent refinement then decode, LLM scale | [verified] |
| Distributional EBMs, Manchingal et al. [2605.18871](https://arxiv.org/abs/2605.18871) | Energy = learned LoRA-ensemble quality scorer + deterministic constraint penalties; ensemble std triggers regeneration **or abstention** | Closest published design to "learned score + exact checks + UNKNOWN"; benchmarks are LLM tasks | [verified] |
| RW-EBR, Sun et al. [2606.26476](https://arxiv.org/abs/2606.26476) | IRED + Hopfield trajectory memory; five-arm ablation (oracle, constant, random, shuffled, aligned) to attribute warm-start gains | Methodology worth copying for any "memory/library helps" claim | [verified] |
| ASP + EBMs, Suchan et al. [2607.08136](https://arxiv.org/abs/2607.08136) | Joint optimisation in continuous latent space under answer-set-program semantics | Symbolic constraints inside an energy; perception tasks only | [verified] |
| RL-tuned LMs as EBMs, Tan et al. [2512.18730](https://arxiv.org/abs/2512.18730) | The KL-regularized optimal policy is π_ref·exp(r/β); RLVR analysed as KL minimization toward an optimal reasoning distribution | Theory link: a proposer trained by RLVR already *is* a residual EBM with reward as negative energy [inferred] | [verified] |

## 2. Latent and recurrent reasoning (as far as relevant)

The 2025–26 looped-model line is the direct backdrop for EBR: small networks iterate a latent state many times, trained on ~1,000 puzzles, with no language pretraining.

| Work | Mechanism | Headline (authors' numbers) | Tag |
| --- | --- | --- | --- |
| Coconut, Hao et al. [2412.06769](https://arxiv.org/abs/2412.06769) | Feed the last hidden state back as the next input embedding ("continuous thought") instead of decoding a token | Continuous thoughts can encode several next steps, enabling BFS-like search; beats CoT on search-heavy logical tasks | [verified] |
| Reasoning by Superposition, Zhu et al. [2505.12514](https://arxiv.org/abs/2505.12514) | Theory for Coconut on graph reachability | Continuous CoT can hold multiple frontier nodes in superposition | [verified] |
| CODI, Shen et al. [2502.21074](https://arxiv.org/abs/2502.21074) | Self-distils explicit CoT into continuous thoughts | Narrows the implicit-vs-explicit CoT gap | [verified] |
| Recurrent depth (Huginn), Geiping et al. [2502.05171](https://arxiv.org/abs/2502.05171) | Iterate a recurrent block at test time; 3.5B params, 800B tokens | Gains up to compute equivalent to 50B params | [verified] |
| Looped transformers, Saunshi et al. [2502.17416](https://arxiv.org/abs/2502.17416) | k layers looped L times ≈ kL-layer model on reasoning; looped models simulate T CoT steps in T loops | Depth, not parameters, drives many reasoning tasks | [verified] |
| Ouro / LoopLM, Zhu et al. [2510.25741](https://arxiv.org/abs/2510.25741) | Looping built into pretraining (7.7T tokens), entropy-regularized learned depth | 1.4B/2.6B match up to 12B models | [verified] |
| HRM, Wang et al. [2506.21734](https://arxiv.org/abs/2506.21734) | Two coupled recurrent modules (slow/fast), 27M params, ~1,000 training examples, deep supervision, learned halting | Near-perfect Sudoku-Extreme/Maze; ARC results | [verified] |
| HRM mechanistic critique, Ren & Liu [2601.10679](https://arxiv.org/abs/2601.10679) | Finds HRM fails some one-unknown-cell puzzles, has multiple fixed points, "guesses" the first and can get trapped | Recommends scaling guesses (augmentation, input perturbation, …) | [verified] |
| TRM, Jolicoeur-Martineau [2510.04871](https://arxiv.org/abs/2510.04871) | One 2-layer network recursing on (answer, latent); 7M params | 45% ARC-AGI-1, 8% ARC-AGI-2 | [verified] |
| URM, Gao et al. [2512.14693](https://arxiv.org/abs/2512.14693) | Universal transformer + short convolution + truncated backprop; ablation says gains come from recurrence and nonlinearity, not elaborate design | 53.8% pass@1 ARC-AGI-1 | [verified] |
| PTRM, Sghaier et al. [2605.19943](https://arxiv.org/abs/2605.19943) | Gaussian noise at each recursion step → parallel trajectories, selected by TRM's existing Q (halt) head; no retraining | Sudoku-Extreme 87.4% → 98.75% | [verified] |
| Equilibrium Reasoners (EqR), Huang et al. [2605.21488](https://arxiv.org/abs/2605.21488) | Learn task-conditioned attractors; scale depth (iterations) and breadth (stochastic restarts) | 2.6% feed-forward → >99% Sudoku-Extreme with up to ~40,000 effective layers | [verified] |
| FPRM, Movahedi et al. [2606.18206](https://arxiv.org/abs/2606.18206) | Pre-norm + residual scaling for stable deep loops; halt at fixed-point convergence | Competitive without hierarchy | [verified] |
| GRAM, Baek et al. [2605.19376](https://arxiv.org/abs/2605.19376) | Stochastic latent trajectories → multi-hypothesis recursive reasoning | Multi-solution coverage baseline for EBR | [verified] |
| Flow Reasoning Models [2606.29150](https://arxiv.org/abs/2606.29150); Looped Flows [2609.11801](https://arxiv.org/abs/2609.11801) | Flow/denoising objectives for recurrent refinement over discrete structured outputs | Generative alternatives to energy descent | [verified] |
| LatentSeek, Li et al. [2505.13308](https://arxiv.org/abs/2505.13308) | Test-time, per-instance policy gradient on latent representations of a frozen LLM | Test-time latent optimization at LLM scale | [verified] |
| SoftCoT, Xu et al. [2502.12134](https://arxiv.org/abs/2502.12134) | A small assistant model produces soft thought tokens projected into a frozen LLM | Cheap latent CoT | [verified] |

**What this line establishes, and what it does not.**

1. A small looped network can learn an iterative constraint solver from ~1k examples on **fixed-size grids with a single canonical output layout**. [verified across HRM/TRM/EBR/EqR abstracts]
2. The recurring failure mode is **convergence to a wrong fixed point**. Every 2026 fix (PTRM noise + Q-head selection, EqR restarts, EBR Langevin + SXM + convergence loss) adds stochastic breadth and a learned selector. [verified for each paper's mechanism; the synthesis is inferred]
3. The selector is always a *learned* head (Q-head, energy, convergence score). On Sudoku/maze an exact validity check is trivial, yet these papers report "without an external verifier" as a virtue. Ananta already owns an exact checker, so the selector's role shrinks to **ordering what to check** under a budget. [inferred]
4. None of these works handles variable-arity outputs like an SOS certificate (unknown number of squares, unbounded rational coefficients). A grid-latent design would need a fixed slot layout, e.g. a Gram matrix over a fixed monomial basis. [inferred]

## 3. Energy- and verifier-guided reasoning and search; learned verifiers vs exact checkers

### 3.1 Learned verifiers as rerankers (energy-flavoured)

- **ORM baseline.** Cobbe et al. [2110.14168](https://arxiv.org/abs/2110.14168) train an outcome verifier and rerank samples. This is still the baseline any "energy as verifier" must beat at matched samples. [verified]
- **EORM**, Jiang et al. [2505.14999](https://arxiv.org/abs/2505.14999). An energy-based outcome reward model (55M parameters) ranks CoT solutions using only outcome labels: 90.7% GSM8K and 63.7% MATH for Llama-3-8B, matching or beating heavier BoN verifiers. Training uses a pairwise or listwise ranking objective over correct vs incorrect candidates of the same problem. [verified: abstract; the objective form comes from a search summary, so treat it as inferred]
- **EBRM**, Lochab & Zhang [2504.13134](https://arxiv.org/abs/2504.13134). Post-hoc energy refinement of a frozen reward model, with conflict-aware filtering and label-noise-aware contrastive training. [verified] The label-noise machinery is unnecessary with exact labels but relevant to UNKNOWN handling (§6). [inferred]
- **Distributional EBMs** [2605.18871](https://arxiv.org/abs/2605.18871). A learned scorer plus exact constraint penalties, with ensemble disagreement used for abstention. [verified] (See §1.4.)
- **Generative verifiers.** GenRM, Zhang et al. [2408.15240](https://arxiv.org/abs/2408.15240), casts verification as next-token prediction. ThinkPRM, Khalifa et al. [2504.16828](https://arxiv.org/abs/2504.16828), verbalizes step checks and is data-efficient. [verified] Both are irrelevant at laptop scale with a from-scratch model. [inferred]

### 3.2 Process reward models and their known failure modes

- **Let's Verify Step by Step** [2305.20050](https://arxiv.org/abs/2305.20050): process supervision beats outcome supervision on MATH with human step labels. [verified]
- **Math-Shepherd** [2312.08935](https://arxiv.org/abs/2312.08935): step labels from Monte Carlo rollouts, without human annotation. [verified]
- **PAV**, Setlur et al. [2410.08146](https://arxiv.org/abs/2410.08146): a good process reward measures **progress**, meaning the change in the probability of eventual success before and after a step, under a *prover policy distinct from the base policy*. Search against PAVs is >8% more accurate and 1.5–5× more compute-efficient than against ORMs. [verified] This is the cleanest theory for what SLEB's partial-state energy should estimate: an advantage or value under the search procedure that will actually be run, not "validity". [inferred]
- **Lessons of developing PRMs**, Zhang et al. [2501.07301](https://arxiv.org/abs/2501.07301): MC-estimated step labels are inaccurate; BoN evaluation inflates PRMs that tolerate correct answers reached through flawed processes; many PRMs drift into outcome scorers. [verified] **ProcessBench** [2412.06559](https://arxiv.org/abs/2412.06559) and **PRMBench** [2501.03124](https://arxiv.org/abs/2501.03124) measure step-error identification directly. [verified]
- **Is PRM necessary?** [2505.11227](https://arxiv.org/abs/2505.11227): outcome-only RL implicitly induces PRM-like capability. [verified]
- **Value-guided search**, Wang et al. [2505.17373](https://arxiv.org/abs/2505.17373): a 1.5B token-level value model trained on 2.5M traces. Block-wise value-guided search with weighted voting scales better than majority vote or BoN, and needs no notion of "step". [verified]

### 3.3 Exact verifiers in the loop (formal and symbolic)

- **Proof-assistant feedback as dense reward.** Kim & Yun [2606.20068](https://arxiv.org/abs/2606.20068) parse proofs into tactics and use Lean's elaboration to mark sound steps and the first failing step. These become tactic-level, verifier-grounded advantages in a GRPO objective with first-error propagation. They beat outcome-only baselines "in most settings" on MiniF2F and ProofNet. [verified] RLS's `inspect_partial` (exact residual, blocked-branch evidence) is the SOS analogue, and it is exact rather than learned. [inferred]
- **Formal tools as PRM labelers.** FoVer [2505.15960](https://arxiv.org/abs/2505.15960) labels step errors with Z3 and Isabelle; the resulting PRMs transfer to informal tasks. [verified]
- **Learned PRMs for Lean.** Leibniz/EVA [2606.01160](https://arxiv.org/abs/2606.01160) reads continuous scores out of a generative RM's token distribution. [verified] A learned PRM *on top of* Lean is still used because Lean only says "error here", not "this prefix is on a path to a proof". That gap is exactly the one SLEB must fill. [inferred]
- **Correction to a search summary.** "VPRM" [2601.17223](https://arxiv.org/abs/2601.17223) applies rule-based step verifiers to **medical risk-of-bias assessment**, not mathematics, contrary to a web-search snippet. [verified]
- **Search with exact checking.** DeepSeek-Prover-V1.5 [2408.08152](https://arxiv.org/abs/2408.08152) uses RL from proof-assistant feedback plus MCTS. BFS-Prover [2502.03438](https://arxiv.org/abs/2502.03438) shows plain best-first search with expert iteration, hard-problem filtering, DPO on compiler-error-labelled state–tactic pairs and length normalization reaches 72.95% miniF2F. DeepSeek-Prover-V2 [2504.21801](https://arxiv.org/abs/2504.21801) adds subgoal decomposition. Goedel-Prover-V2 [2508.03613](https://arxiv.org/abs/2508.03613) adds scaffolded synthesis and verifier-guided self-correction. Seed-Prover [2507.23726](https://arxiv.org/abs/2507.23726) adds lemma-style refinement from Lean feedback. HTPS [2205.11491](https://arxiv.org/abs/2205.11491) is AlphaZero-style with online training. rStar-Math [2501.04519](https://arxiv.org/abs/2501.04519) combines MCTS with a self-evolved process preference model. [all verified]
- **SOS specifically.** NSPI [2605.15445](https://arxiv.org/abs/2605.15445) and Chen et al. [2608.00326](https://arxiv.org/abs/2608.00326) (§0). Neural SOS [2510.13444](https://arxiv.org/abs/2510.13444) is cited by the journal but was not re-opened here.

### 3.4 Why exact verification changes the calculus

- **Imperfect verifiers cap resampling.** Stroebl et al. [2411.17501](https://arxiv.org/abs/2411.17501) show that with a non-zero false-positive rate, resampling cannot push accuracy beyond a ceiling; optimal attempts are often <10. [verified] With an exact checker (false-positive rate zero by construction, modulo checker bugs), coverage keeps growing with samples, as in Large Language Monkeys [2407.21787](https://arxiv.org/abs/2407.21787) (log-linear coverage over four orders of magnitude). [verified]
- **Consequence for SLEB.** The energy is **not** an acceptance test. Its only job is to raise solved-within-budget by ordering checker calls and edits. All evaluation should be **solve rate vs checker calls and wall-clock**, never energy accuracy alone. This matches the journal's evaluation contract. [inferred]
- **Compute-optimal allocation.** Snell et al. [2408.03314](https://arxiv.org/abs/2408.03314) found the best mix of search vs revision depends on problem difficulty; adaptive allocation gave >4× efficiency over BoN. [verified] The energy-model analogue is EMS's steps-vs-particles knob and EBR's convergence-based stopping. [inferred]

## 4. Contrastive training of energies from labelled pairs

### 4.1 The menu, and what each loss estimates

Notation: E_θ(x, s) is the energy of candidate s for problem x, and lower is better. Checked positives s⁺ have verdict PROVED (or a checked completion); checked negatives s⁻ are invalid witnesses or branches with a proved obstruction.

| Loss | Form | What it learns | Needs | Tag |
| --- | --- | --- | --- | --- |
| Pairwise logistic (Bradley–Terry / RankNet; the DPO loss [2305.18290](https://arxiv.org/abs/2305.18290) is this with an implicit reward) | log(1 + exp(E(s⁺) − E(s⁻))) | The *ordering* within a problem; invariant to per-problem offsets | Comparable pairs from the same x and budget | [verified for DPO's form; the rest is standard background, inferred] |
| InfoNCE (van den Oord et al. [1807.03748](https://arxiv.org/abs/1807.03748)) | −log e^{−E(s⁺)} / (e^{−E(s⁺)} + Σ_j e^{−E(s_j⁻)}) | A softmax over one positive and J negatives. Lower-bounds mutual information; with model-sampled negatives it approaches MLE | J negatives per positive; false negatives hurt | [verified] |
| NCE (Gutmann & Hyvärinen 2010; not on arXiv) | Logistic discrimination of data vs a known noise q, with log q as an offset | A self-normalized density ratio p/q | Tractable q (e.g. the proposer) | [inferred, from memory] |
| Residual EBM (Deng et al. [2004.11714](https://arxiv.org/abs/2004.11714)) | p(s) ∝ π_LM(s)·e^{−E(s)}, trained by NCE against proposer samples | A correction on top of a proposer; sampling by importance resampling or reranking | A proposer with tractable likelihood | [verified] |
| Hard-negative NCE theory (Zhang & Stratos [2104.06245](https://arxiv.org/abs/2104.06245)) | NCE with negatives from the model distribution | Shows model-distribution negatives *reduce bias* of the contrastive gradient relative to cross-entropy | Mining from the current model | [verified] |
| Hard negatives / debiasing ([2010.04592](https://arxiv.org/abs/2010.04592), [2007.00224](https://arxiv.org/abs/2007.00224)) | Reweight negatives by hardness; correct for false negatives | Better boundaries; robustness when "negatives" may be positive | An estimate of the false-negative rate | [verified] |
| MLE / contrastive divergence (Du & Mordatch [1903.08689](https://arxiv.org/abs/1903.08689); survey: Song & Kingma [2101.03288](https://arxiv.org/abs/2101.03288)) | ∇ = E_data[∇E] − E_model[∇E] | A full density. Negatives are *model samples*, not "wrong" items (the SLEB §h.1 point) | A working MCMC sampler, replay buffer | [verified] |
| Optimizer-unrolled loss (IREM, EBT, EBR) | Task loss on the endpoint of k descent steps, backprop through steps | A landscape whose descent from typical inits lands on targets | Second-order gradients; continuous y | [verified, §1] |
| Equilibrium Matching (+ InfoNCE) (EMS) | Regress ∇E onto a target field at corrupted points | Descent directions, without unrolling | A corruption path between noise and data | [verified, §1.3] |

### 4.2 Recent evidence specific to reasoning

- **ReNCE**, Zhang & Stratos [2601.22432](https://arxiv.org/abs/2601.22432). Online RL for LLM reasoning recast as multi-label NCE: split K sampled outcomes into verified-positive and negative sets and maximize the likelihood of positives. Competitive with DAPO and online DPO on math. [verified] This is the proposer-side counterpart of a checked-contrastive energy loss. [inferred]
- **EMS** ablation (§1.3): without the InfoNCE term, 0/100 3-SAT formulas solved. **Directional training alone does not order valid above invalid.** [verified]
- **"Reasoning as energy minimization over structured latent trajectories"**, Johansson [2603.28248](https://arxiv.org/abs/2603.28248). Hinge-style contrastive shaping with hard negatives over a latent trajectory, plus descent or Langevin at inference. Reports a **critical failure**: latent planning *lowered* CNF accuracy from ≈95% to ≈56% because the decoder was trained on encoder outputs but evaluated on planner outputs that drift off-distribution. Fixes: dual-path decoder training and latent anchoring. [verified] This is the most important cautionary result for SLEB's gradient-refinement step (journal step 4). [inferred]
- **Earlier energy + MCTS for math**, Xu [2309.03224](https://arxiv.org/abs/2309.03224): a residual EBM over a fine-tuned LLM, trained by NCE, used as a path verifier in MCTS on GSM8K and AQuA. [verified]
- **EORM** (§3.1): a pairwise/listwise energy from outcome labels only. [verified/inferred as tagged there]

### 4.3 Reading for SLEB

1. The journal's choice (pairwise logistic over *same-problem, same-budget* checked pairs) is the right default. It is the loss whose stationary point depends only on *orderings*, which is all search consumes. Per-problem offsets in E are harmless and unidentified. [inferred]
2. Use **InfoNCE with J mined negatives** once the per-state candidate set is enumerable (it is: the edit menu). It is the listwise generalization, and it matches the decision "pick one of these edits". [inferred]
3. **Negatives must come from the current model's top choices** (hard-negative NCE theory; the pilot's mined variant gained 3.8 points at 13 points of evaluation). Random negatives teach the trivial boundary. [verified theory; pilot numbers from `ANANTA_RESEARCH.md`]
4. MLE/CD is the wrong tool here: it needs a sampler over a discrete, variable-size certificate space and only yields a density, while Ananta needs a ranking under a budget. [inferred]
5. Optimizer-unrolled losses (EBT/EBR) need a continuous candidate space and second-order gradients. Use them only in the gradient-refinement experiment, and prefer the EMS route (EqM + InfoNCE, first-order) on a 16 GB laptop. [inferred]

## 5. Test-time optimization in continuous space, then decoding

### 5.1 Approaches

| Approach | Relaxation → optimization → decode | Evidence | Tag |
| --- | --- | --- | --- |
| COLD decoding, Qin et al. [2202.11705](https://arxiv.org/abs/2202.11705) | Soft token logits; Langevin dynamics on a sum of constraint energies; guided discrete decoding | Constrained text generation | [verified] |
| MuCoLa, Kumar et al. [2205.12558](https://arxiv.org/abs/2205.12558) | Langevin in embedding space under LM likelihood + differentiable constraints | Constrained sampling | [verified] |
| Gumbel-softmax [1611.01144](https://arxiv.org/abs/1611.01144); straight-through estimator [1308.3432](https://arxiv.org/abs/1308.3432) | Differentiable surrogates for categorical choices | Standard tools for "logits z → softmax features" | [verified] |
| EBT [2507.02092](https://arxiv.org/abs/2507.02092) | Descent on a distribution over vocabulary; trained through the unroll | Language and vision; BoN by energy | [verified] |
| EMS [2612.07853](https://arxiv.org/abs/2612.07853) / DiffEBM [2510.20607](https://arxiv.org/abs/2510.20607) | Continuous assignment vectors; P particles × K steps; decode; composed local energies | N-Queens, 3-SAT, graph colouring, crosswords. Energy can fall while the decoded discrete state is unchanged, then conflicts resolve | [verified] |
| EBR [2611.08977](https://arxiv.org/abs/2611.08977) | Latent descent, decode each step, stop on convergence | Sudoku, maze, N-Queens, colouring | [verified] |
| LatentSeek [2505.13308](https://arxiv.org/abs/2505.13308) | Per-instance policy gradient on latent reps of a frozen LLM, using a self-reward | LLM math benchmarks | [verified] |
| EBM-CoT [2511.07124](https://arxiv.org/abs/2511.07124) | Descent on latent thought vectors, frozen LM decodes | LLM math/commonsense | [verified] |
| Latent-trajectory EBRM [2603.28248](https://arxiv.org/abs/2603.28248) | Descent/Langevin over z_{1:T}, decode z_T | **Negative result**: 95% → 56% on CNF from decoder distribution shift; partly fixed by dual-path decoder and anchoring | [verified] |
| First-order SOS, Keren et al. [2410.19844](https://arxiv.org/abs/2410.19844) | Replace the SDP by an over-parameterized non-convex factorized form solved with first-order (deep-learning) optimizers | Handles polynomials with >4M coefficients | [verified] |
| Neural SOS, Pelleriti et al. [2510.13444](https://arxiv.org/abs/2510.13444) | Transformer predicts a near-minimal monomial basis; SDP finishes; fallback guarantees termination | >100× speedups over 200+ benchmark sets | [verified] |

### 5.2 What transfers to SOS certificates

1. **SOS already has a natural continuous relaxation, and it is not a learned energy.** p = mᵀQm with Q ⪰ 0 is a convex feasibility problem; Q = LLᵀ (Burer–Monteiro style, as in [2410.19844](https://arxiv.org/abs/2410.19844)) gives an unconstrained descent problem whose loss is the exact coefficient residual ‖coeffs(p − mᵀLLᵀm)‖². Rational rounding then projection recovers exact certificates when Q is strictly feasible (the Peyrl–Parrilo-style approach; not re-verified here). [inferred] **Any learned-energy descent must beat this "explicit residual descent" baseline**, which the journal already lists. [inferred]
2. **Where a learned energy could add value:** choosing the *discrete* skeleton (monomial basis, sparsity pattern, which factors, where to split), which the residual alone does not rank well, as the pilot showed (L1 left 620 completion failures). Neural SOS is the evidence: learned basis selection, exact finishing. [verified for Neural SOS; inferred for Ananta]
3. **Decoder mismatch is the main known failure.** [2603.28248](https://arxiv.org/abs/2603.28248) The safe design keeps decoding *deterministic and exact* (argmax/threshold → canonicalize → RLS check) and trains the energy on the **decoded** candidates' checker outcomes, not on relaxed points alone. [inferred]
4. **The energy is piecewise-constant in its exact verdict.** Gradients come only from the learned surrogate (sleb.md §h.3(d)). EMS's observation that energy can keep falling while the decoded state is unchanged means one should decode and check on a schedule (every k steps), not only at the end. [verified for EMS; inferred for the schedule]

## 6. Calibration when outcomes include UNKNOWN

RLS returns PROVED / REFUTED / UNKNOWN at problem level, and malformed / invalid / incomplete / checked / resource-limited at candidate level. Learned energies in the literature almost always assume binary labels.

### 6.1 Relevant evidence

- **Verifier false negatives poison training.** TinyV [2505.14625](https://arxiv.org/abs/2505.14625): over 38% of model responses on Big-Math-RL-Verified were wrongly rejected; these false negatives "severely impair RL training" by removing informative gradient signal. [verified] An UNKNOWN treated as a negative is exactly a false-negative channel. [inferred]
- **Timeouts and integrity.** Verifier-grounded code RL [2610.19298](https://arxiv.org/abs/2610.19298) reads diagnostics (fraction of discharged obligations) rather than the bare verdict, and runs an integrity audit that rejects candidates altering the specification. [verified] (A search summary said timeouts are scored as failures; that detail was not seen in the abstract and is unverified.) Lean process-RL [2606.20068](https://arxiv.org/abs/2606.20068) also studies timeout thresholds, according to a search summary only. [unverified detail]
- **Dense partial credit can hurt calibration.** SymCE [2610.02444](https://arxiv.org/abs/2610.02444): sparse and dense rewards give statistically indistinguishable in-domain success but diverge by 33 points on a held-out calibration probe, traced to the partial-credit term. Counterexample-only SFT collapsed true-theorem recognition from 0.27 to 0.00. [verified] This directly bears on using `inspect_partial` residuals as reward. [inferred]
- **PU learning.** If UNKNOWN is "unlabelled" (it contains both provable-in-budget and not), the nnPU risk estimator [1703.00593](https://arxiv.org/abs/1703.00593) and the survey [1811.04820](https://arxiv.org/abs/1811.04820) give unbiased training from positives + unlabelled data, given a class prior. [verified]
- **Abstention and selective prediction.** Selective classification [1705.08500](https://arxiv.org/abs/1705.08500), temperature scaling [1706.04599](https://arxiv.org/abs/1706.04599), conformal prediction [2107.07511](https://arxiv.org/abs/2107.07511) and conformal LM sampling-with-stopping [2306.10193](https://arxiv.org/abs/2306.10193); LLM abstention [2407.18418](https://arxiv.org/abs/2407.18418), [2311.09677](https://arxiv.org/abs/2311.09677), [2207.05221](https://arxiv.org/abs/2207.05221). [verified] Distributional EBMs [2605.18871](https://arxiv.org/abs/2605.18871) use ensemble disagreement to trigger regeneration or abstention. [verified]
- **Energy-based OOD.** JEM [1912.03263](https://arxiv.org/abs/1912.03263) and energy OOD scores (cited by EBR as Liu et al. 2020): energy magnitude can flag inputs off the training manifold. [verified for JEM]

### 6.2 What "calibrated" should mean for SLEB

The energy itself never decides truth, so calibration targets are **search quantities**:

1. **P(checked completion within budget b | state)**: the PAV-style value of §3.2. Calibrate on held-out search logs with temperature scaling of σ(−E), and report a reliability diagram per budget. [inferred]
2. **Abstention = "stop spending, report UNKNOWN"**: a conformal or selective rule on that value, e.g. stop when the upper confidence bound on P(solve in remaining budget) < τ. The guarantee is about wasted checker calls, never about truth. [inferred]
3. **Label handling:**
   - invalid witness or blocked branch → negative;
   - checked completion → positive;
   - candidate-level resource-limited or problem-level UNKNOWN → **excluded from pairwise losses** (journal rule), but kept as **unlabelled** for an optional nnPU term or a separate "budget-exhausted" head.

   Never fold UNKNOWN into negatives. [inferred, consistent with `ANANTA_RESEARCH.md`]

## 7. Comparison table

"Labels" means where the training signal comes from. "2nd-order" means training differentiates through descent steps. "Exact check" means an external sound checker decides acceptance.

| Method | Candidate space | Training signal | Loss | 2nd-order | Test-time compute axes | Stop rule | Exact check | Scale shown | Fit for SLEB at laptop scale |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EBT [2507.02092] | Continuous (soft tokens, pixels) | Data likelihood | CE/MSE on unrolled endpoint | Yes | Steps; BoN by energy | Fixed steps | No | ≤800M params | Low: second-order cost, unimodal assumption |
| EBR [2611.08977] | Latent grid state | Ground-truth solutions + correctness of decoded state | Stablemax CE + convergence BCE; SXM min-over-K | Yes (truncated, H=7) | Steps; K trajectories | Latent convergence | No (task validity trivial) | 1.8M params, H200 | Medium: convergence loss and min-over-K transfer; latent grid does not |
| EMS [2612.07853] | Continuous assignment | Valid solutions + perturbed negatives | EqM + InfoNCE | No | Particles × steps | Fixed steps, argmin E | No | Small task models | **High for the refinement experiment**: first-order, InfoNCE essential |
| DiffEBM / IRED [2510.20607], [2406.11179] | Continuous | Valid solutions (+ contrastive) | Diffusion-style energy + contrastive | No | Particles × annealed steps | Schedule | No | Small | Medium: composition of local energies is SOS-shaped |
| HRM / TRM / PTRM / EqR / FPRM | Latent grid | Ground truth (deep supervision) | CE + halt head / convergence | BPTT (truncated) | Loops; noisy restarts | Learned halt or fixed point | No | 2–27M params | Low–medium: needs fixed output layout |
| Coconut / CODI / LatentSeek / EBM-CoT | LLM hidden states | CoT distillation / self-reward | LM losses | No / PG | Latent steps | Fixed | No | ≥1B | Low: needs pretrained LLM |
| ORM / EORM [2110.14168], [2505.14999] | Complete candidates | Outcome labels | BCE / pairwise ranking | No | N samples | — | Optional | 55M–6B | **High** as the reranking baseline |
| PRM / PAV / VGS [2305.20050], [2410.08146], [2505.17373] | Partial traces | MC rollouts or human labels; progress under a prover policy | BCE/regression | No | Beam/BFS width | Budget | Optional | ≥1B | **High in concept**: target = progress/value under *our* search |
| Lean process-RL [2606.20068], FoVer [2505.15960] | Tactic steps | Exact checker step verdicts | GRPO advantages / PRM BCE | No | Samples | — | **Yes** | 7B | High in concept: dense exact labels like `inspect_partial` |
| ReNCE [2601.22432] | Complete outputs | Verified positive/negative split | Multi-label NCE | No | Samples | — | Yes (math answers) | LLM | Medium: the proposer-side loss if a learned proposer is added |
| Residual EBM [2004.11714] | Complete outputs | Proposer samples vs data | NCE | No | Importance resampling | — | No | LM | Medium: clean framing of proposer × energy |
| Neural SOS [2510.13444] | Monomial basis (discrete) | Generated SOS polynomials | Supervised | No | Fallback expansions | SDP success | SDP + fallback | 100M+ training polys | **High**: same domain; learn the discrete skeleton |
| NSPI [2605.15445] | Approximate SOS | LLM conjecture | (inference pipeline) | — | Repair iterations | Exact + Lean | **Yes** | LLM | Baseline for repair |
| SOS-tools agent [2608.00326] | Tool-call traces | Synthetic tasks + symbolic reward | SFT + GRPO | No | Agent turns | Exact | **Yes** | LLM | Baseline; same-generator test only |
| First-order SOS [2410.19844] | Factor matrix L | None (optimization) | Coefficient residual | No | Iterations | Residual tol | Post-hoc | >4M coeffs | **Must-beat baseline** for any gradient refinement |
| Latent-trajectory EBRM [2603.28248] | Latent trajectory | Teacher trajectories + hard negatives | Hinge contrastive | No | Steps / Langevin | Fixed | No | Small | Cautionary: decoder drift |

All rows: [verified] for the facts quoted in §§1–6; the "Fit" column is [inferred].

## 8. Recommendations for SLEB's objective and inference loop (M4 laptop, 16 GB unified memory, PyTorch MPS)

All of this is [inferred] design advice grounded in the sections above. It refines, and does not replace, the journal's steps 3–4.

### 8.1 Objective (discrete learner, journal step 3)

1. **Primary loss: listwise InfoNCE over the edit menu of one state**, with the pairwise logistic loss as the J=1 special case and ablation.
   - For state s with admissible edits {a_1…a_M}, the positives are edits whose resulting state has a checked completion within the declared budget. The negatives are edits with a proved obstruction (blocked residual, exact negative evaluation of the residual, invalid complete witness).
   - Loss: −log Σ_{a∈P} e^{−E(s,a)} / Σ_{a∈P∪N} e^{−E(s,a)} (the multi-positive form, as in ReNCE).
   - Group by (problem, state, remaining budget), so per-state offsets cancel.
2. **Mine negatives from the current model.** Each epoch, add the top-k lowest-energy *checked-negative* edits per state (hard-negative NCE [2104.06245]). Keep a fixed fraction of random negatives to avoid boundary myopia. This generalizes the pilot's "mined" variant, which was the only learned arm that beat its L1 baseline at 13 points.
3. **Second head, separate from ranking: value.** v(s, b) = P(checked completion within b more checker calls). Train it with BCE on search-log outcomes, censoring budget-exhausted runs as unlabelled (an nnPU term or simply excluded). Calibrate it with temperature scaling on a held-out family. Use v only for stopping and abstention, never for acceptance (§6.2).
4. **Optional convergence-style term (from EBR):** penalize low energy on states whose decoded completion failed the check. This is the discrete analogue of EBR's L_conv.
5. **Never:**
   - put verifier outputs of the *candidate being scored* into E's inputs (sleb.md §h.4);
   - train λᵀf̃ terms;
   - treat UNKNOWN or resource-limited outcomes as negatives;
   - use the §6.3 "positive minus negative" gradient with unchecked S⁻.

   Inputs may include diagnostics of the *parent* state (the residual after previous edits), because those were known before the edit.
6. **Architecture:** start with the pilot MLP (2.8k params), then a permutation-invariant set encoder over factor records (DeepSets or a 2–4-layer transformer without positional encoding across factors, ≤5M params). Use typed monomial tokens with exact exponents, and coefficient features as sign + log|num| + log den, never raw floats of huge rationals.

### 8.2 Inference loop

1. **Best-first or beam search over edits, ordered by E**, with ε-exploration (or sampling at temperature T from softmax(−E)), a visited set keyed on canonical form, and backtracking. Same edit menu for every baseline.
2. **Check eagerly and cheaply.** `inspect_partial` on every expanded state (exact residual, point probes); `check_candidate` the moment a state is complete. Charge every call to the budget. RLS is the only acceptance test.
3. **Two compute axes, reported as a frontier (EMS/EBT/EBR all have them):** breadth (beam width or restarts) × depth (edits per branch). Sweep both at equal total checker calls and wall-clock; this produces the steps-vs-starts frontier EMS did not report.
4. **Stop rule:** stop a branch when v(s, b) falls below τ (calibrated), and stop the problem when the max over the frontier falls below τ. Report UNKNOWN with the rejected branches and residuals.
5. **Gradient-refinement experiment (journal step 4), only after the discrete learner beats its baselines:**
   - Relax only the *choices* (logits over a fixed candidate set per slot, or a factor matrix L over a fixed monomial basis).
   - Train E with **EqM + InfoNCE** (EMS), which is first-order, *not* with EBT/EBR unrolling.
   - At inference run P particles × K steps. Decode deterministically every k steps, canonicalize, check exactly, and keep the best checked or blocked result.
   - Mandatory baselines at equal calls: zero steps, random steps, **explicit residual descent on L** ([2410.19844]), discrete ranking.
   - Train the decoder or labels on *decoded* candidates to avoid the [2603.28248] drift failure.

### 8.3 Fitting in 16 GB on MPS

- **Model size.** A ≤5M-parameter energy with batch 512–2048 states uses well under 1 GB, so the bottleneck is exact-rational checking on CPU, not the GPU. Run RLS checks in a `multiprocessing` pool (M4 has 10 cores) and batch energy scoring on MPS. Measure both: if MPS kernel-launch overhead dominates at this size, CPU PyTorch may be faster. Decide by timing, not assumption.
- **Precision.** Use float32 on MPS; float64 is unsupported on MPS. Keep exact `Fraction` arithmetic entirely outside autograd (journal rule).
- **Second order.** Double-backward through descent is possible in principle, but avoid it (EBR needed custom kernels on an H200). EqM/InfoNCE keep everything first-order.
- **Reproducibility.** MPS kernels can be nondeterministic. Pin seeds, log `torch.backends.mps` availability and version, and make the CPU path the reference for any reported number.
- **Data scale.** The pilot used 14,480 comparisons; Neural SOS used >100M generated polynomials. Expect to need 10⁵–10⁶ checked states from self-generated search logs (expert-iteration style; see `self-learning.md`). This is feasible on a laptop only if RLS throughput is ≥10³ checks/s on the target sizes, so measure it first.

### 8.4 Evaluation additions suggested by this survey

- A **five-arm attribution** (oracle, constant, random, shuffled, aligned) from RW-EBR [2606.26476] for any claim that energy, memory or library helps.
- **Calibration probes** on held-out families (SymCE's dense-vs-sparse divergence shows in-domain success can hide calibration collapse).
- **Coverage of distinct certificates** (EBR/GRAM metric) alongside solve rate, since SOS has many valid witnesses.

## 9. Open questions

1. **Is there headroom for a learned energy on harder SOS families?** The pilot showed first-move viability is nearly saturated by filtered L1, while exact pair lookup solved 100%. Step 2B's classical-baseline benchmark decides whether SLEB has anything to rank. [inferred from `ANANTA_RESEARCH.md`]
2. **What should E estimate: validity, progress (PAV) or cost-to-go?** PAV theory says progress under a *different* prover policy is best for search. Which policy is "the prover" in a from-scratch loop? [inferred]
3. **Multimodality.** EBT struggles with many-mode targets; EBR needed SXM's min-over-K. Is pairwise/InfoNCE over edits enough, or does the certificate-level energy also need min-over-K matching to many valid certificates? [inferred]
4. **Does gradient refinement ever beat explicit residual descent plus rational rounding on SOS?** No paper surveyed tests a learned energy against [2410.19844]-style first-order SOS at matched cost. [inferred: absence of evidence from this survey, not exhaustive]
5. **UNKNOWN as PU data.** Can the class prior of "provable within budget b′ > b" among budget-exhausted states be estimated from runs with larger budgets, making nnPU usable? [inferred]
6. **Composition.** Can per-factor or per-monomial energies trained on small polynomials compose (DiffEBM/EMS style) to larger ones, as EMS did for N-Queens and 3-SAT? This would be the cleanest generalization test across unseen structure families. [inferred]
7. **Second-order vs first-order.** EBR's evidence for unrolled training is on grids with a 1.8M model and an H200. Is there any regime at laptop scale where truncated second-order training beats EqM + InfoNCE? Unmeasured. [inferred]
8. **Unverified details to close.** EORM's exact loss form; whether Lean process-RL [2606.20068] scores timeouts as failures; whether [2610.19298] scores timeouts as failures. Each came from a search summary, not the abstract.

## Appendix: verification log

Every arXiv ID above was opened at `https://arxiv.org/abs/<id>` on 2026-12-22 (title, first authors, date and abstract extracted from page metadata). Full text was read for 2507.02092, 2611.08977 and 2612.07853. Search-engine snippets that disagreed with abstracts were corrected (2601.17223 is medical, not math). Works cited without an arXiv ID (Gutmann & Hyvärinen 2010 NCE; LeCun et al. 2006; Peyrl & Parrilo; Burer–Monteiro) are from memory and marked [inferred]. Per the task instructions, no web searches were run for the project's author or their papers.
