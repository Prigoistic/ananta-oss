# Errata and correction proposal: "Ananta: An Energy-Based Self-Learning Engine for Neuro-Symbolic Scientific Reasoning" (SLEB)

| | |
|---|---|
| Paper | `<local papers>/SLEB_Engine.pdf`, build of January 19, 2026, 37 pp. Page numbers below are the printed page numbers. |
| Reviewed | 2026-12-22, end to end (Abstract through Appendix F), including sections the digest did not stress. |
| Inputs | Digest `docs/research/papers/sleb.md`; surveys `docs/research/literature/energy-reasoning.md`, `docs/research/literature/self-learning.md`; design `docs/design/2026-12-22-ananta-end-to-end-design.md`. |
| Independence | Every derivation below was redone from the paper's text, not from the digest. The numeric checks were rewritten from scratch with a different energy family, seed and sizes (script and output in Appendix X). Every arXiv ID and DOI named here was opened on 2026-12-22 (arXiv abstract pages, the arXiv API, and Crossref for DOIs). |
| Tags | **[verified]**: re-derived here, reproduced by the script, or checked against the primary page (arXiv abstract, Crossref record, or full text where stated). **[inferred]**: reasoning or recollection not checked against a primary source in this review. |
| Purpose | A list the author can work through to produce a corrected version. Each entry has a location, the original text, a category, an independent check, what the 2024–2026 literature says, paste-ready replacement text, and a severity. |

**Categories.** *math error*; *internal inconsistency*; *unsupported claim*; *citation error*; *missing definition*.
**Severity.** *invalidates a claim* (the claim as written cannot stand); *weakens* (the claim survives only if narrowed or repaired); *cosmetic* (presentation, with no effect on any claim).

Entries are in paper order. Where the same error recurs, it is filed once, at its first or main occurrence, and the other locations are listed in that entry's heading.

---

## Front matter, Abstract and §1 Introduction (pp. 1–3)

### E-01 · Abstract, p. 1 — promised "curriculum scheduling mechanism" never defined
- **Original:** "We provide formal definitions for the energy functional, the verification reward mapping, and the curriculum scheduling mechanism".
- **Category:** missing definition. **Severity:** weakens.
- **Verification [verified]:** a full-text search of the extracted PDF finds "curriculum" only in the Abstract, §2 (related work: SEC, EvoCurr) and the reference list. No schedule, difficulty measure or sampling rule for problems appears anywhere. The "verification reward mapping" is the feedback embedding of §3.3/§4.2 (no reward is ever defined as such).
- **Literature:** concrete curricula for verifier-driven loops exist and can be cited: SEC treats problem selection as a non-stationary bandit over categories (Chen et al., arXiv:2505.14970 [verified]); frontier-band sampling of problems with pass rate in (0, 1) is standard in Lean expert iteration (survey `self-learning.md` §8 table, STP and Goedel-Prover-V2 rows [inferred from survey]).
- **Correction:** either delete the phrase, or add a subsection. Paste-ready deletion: "We provide formal definitions for the energy functional and the verifier-feedback encoding; curriculum scheduling is left to future work."
  Paste-ready addition (if kept): "Problems are drawn from a pool $\mathcal{P}$ with probability $\propto \exp(\hat a_k(P)/\tau)$, where $\hat a_k(P)$ is the absolute change in the model's checked solve rate on $P$'s family over the last $k$ rounds (learning progress) and problems with solve rate $0$ or $1$ over the last $m$ attempts are down-weighted by a factor $\epsilon$."

### E-02 · Abstract, p. 1 and Contributions, p. 3 — "we analyze stability properties" / "derive a stable update rule"
- **Original:** "we analyze stability properties of the combined update rule" (Abstract); "derive a stable update rule that connects energy minimization with symbolic verification signals" (§1 Contributions).
- **Category:** unsupported claim. **Severity:** invalidates a claim.
- **Verification [verified]:** the only stability material is §6.8, which lists three asserted properties and a convergence condition with no derivation, step-size condition, Lyapunov function or fixed-point argument. The asserted properties are themselves wrong (E-38), and the update rule they refer to is not the gradient of the stated objective (E-21, E-33). §8.2(3) concedes the dynamics "may converge slowly or diverge".
- **Correction:** "We specify the update rule and identify the conditions a stability analysis would need (a normalizable model, a valid negative-phase sampler, a fixed checker); the analysis itself is future work."

### E-03 · Abstract and §1, pp. 1–2 — "dense, low-variance training signal", "substantially better … sample efficiency", "harder to game and less noisy"
- **Original:** "uses energy minimization combined with symbolic feedback as a dense, low-variance training signal" (Abstract); "We argue this architecture yields substantially better process-level correctness and sample efficiency than straightforward RLHF or autoregressive approaches" (Abstract); "This produces a dense, informative training signal that is harder to game and less noisy than scalar preference feedback" (§1, p. 2).
- **Category:** unsupported claim. **Severity:** weakens.
- **Verification [verified]:** the paper contains no variance computation, estimator comparison or sample-efficiency measurement. In the paper's own energy, the only θ-dependent channel from the verifier is a covariance (score-function) term that the paper drops (E-33); a score-function term is exactly the high-variance REINFORCE-type estimator the claim contrasts against. Whether step-level labels are "dense" depends on whether every step can be checked, which §5.2 does not establish (E-29).
- **Literature:** step-level labels can help (process supervision beat outcome supervision on MATH in Lightman et al., arXiv:2305.20050 [verified abstract]), but step-level *rewards* in a Lean RL loop each "favoured a different unwanted habit" (Braun, arXiv:2612.08936 [verified abstract]); matched-budget expert iteration and step-reward GRPO ended nearly tied there [verified abstract]. So "denser" is not "better" without a matched-compute test.
- **Correction:** "We hypothesise that step-level checker outcomes give a denser learning signal than outcome-only rewards and will test this against expert iteration with an outcome filter at matched checker-call budgets (§7)."

### E-04 · §1, p. 1 — chain-of-thought attributed to "[Bubeck et al., 2023]"; post-hoc verifiers attributed to ProofNet
- **Original:** "chain-of-thought prompting [Bubeck et al., 2023], verifier-based post-hoc checking [Azerbayev et al., 2023]".
- **Category:** citation error. **Severity:** cosmetic.
- **Verification [verified]:** "Bubeck et al., 2023" has no entry in §10. The likely intended Bubeck paper is *Sparks of Artificial General Intelligence: Early experiments with GPT-4*, arXiv:2303.12712, which is not the chain-of-thought source. Chain-of-thought prompting is Wei et al., arXiv:2201.11903, which *is* in §10 but never cited in the text. Azerbayev et al. 2023 is ProofNet (arXiv:2302.12433), "a benchmark for autoformalization and formal proving", not a post-hoc verifier method.
- **Correction:** "chain-of-thought prompting [Wei et al., 2022], verifier-based reranking and checking [Cobbe et al., 2021; Lightman et al., 2023]" with Cobbe et al., *Training Verifiers to Solve Math Word Problems*, arXiv:2110.14168, and Lightman et al., *Let's Verify Step by Step*, arXiv:2305.20050 (both [verified]).

### E-05 · §1, pp. 2–3; §1.1, p. 3; §1.2, p. 3 — broken and wrong cross-references
- **Original:** "Section 63 provides a formal derivation of the energy functional" (p. 2); "the energy-plus-verifier learning signal analyzed in Section ??" (p. 3); "We will define these precisely in Section 6" (p. 3).
- **Category:** internal inconsistency. **Severity:** cosmetic.
- **Verification [verified]:** there is no Section 63; "??" is an unresolved LaTeX `\ref`; the notation of §1.2 (trace, energy, feedback) is defined in §3, with §6 restating the energy.
- **Correction:** "Section 6 provides…"; "…analyzed in Section 6"; "We define these precisely in Section 3."

### E-06 · §1 roadmap, p. 2 (and §4 throughout) — HMTT interface promised, never given
- **Original:** "Section 4 describes the full system architecture and interfaces between HMTT, RLS, and SLE."
- **Category:** missing definition. **Severity:** weakens (HMTT is one of the three advertised subsystems).
- **Verification [verified]:** HMTT appears only in the Abstract, §1 item 1 and the Appendix C Fig. 1 caption. §4 never mentions it; no tokenization of the symbolic language ℒ, no parser from model text to ℒ, and no use of tokens by the energy is specified.
- **Correction:** either drop HMTT from the roadmap sentence or add to §4: "HMTT maps a derivation to tokens such that every symbol of ℒ is one token; the structural check $\mathcal{S}$ of §5.2 is the HMTT parser's acceptance test, and RLS objects are serialised in the canonical form the parser accepts."

### E-07 · §1.1, p. 3 (recurs §3.3, §4.2, §4.7, §5.5, §5.6, §5.7, §6.5, §6.6, §6.7, §6.8, §8.1) — a discrete verifier is said to supply gradients
- **Original:** "the feedback … is directly interpretable as a verification gradient" (§1.1); "This converts symbolic verification into gradient-relevant structure" (§3.3); "The SVI transforms discrete symbolic verification into differentiable neural feedback" and "allows symbolic correctness to shape neural gradients directly" (§4.2); "SLE uses formal logic gradients" (§4.7); "The neural generator and symbolic verifier exchange gradients" (§5.5); "mathematical validity → energy gradients" (§5.6); "The neural model learns from formal logical gradients" (§5.7); "gradients encode: formally verified correctness constraints" (§6.5); "symbolic force fields from $J_f$" (§6.6); "gradients come from mathematical correctness" (§6.7); "symbolic penalties are discrete but embedded into differentiable form" (§6.8); "RLS provides: exact, stepwise, mathematically correct gradients" (§8.1, p. 27).
- **Contradicted by:** "A major bottleneck is non-differentiability" (§8.4(1), p. 29).
- **Category:** math error (and internal inconsistency with §8.4). **Severity:** invalidates a claim.
- **Verification [verified]:** for a sampled derivation $S$, the verifier outputs $(v_t,c_t,e_t)$ are constants. With $f_t=W_v v_t+W_c\rho(c_t)+W_e\eta(e_t)$ and $\tilde f_t=\psi(f_t)$, the term $\lambda^\top\tilde f_t$ depends on $(\lambda,\psi,W_v,W_c,W_e,\eta)$ only. Its derivative with respect to the parameters of $g_\theta$ (the transformer) is identically zero; the script's check E5 gives a finite-difference derivative of exactly $0.0$. In any continuous relaxation $z$ of $S$, $\mathcal{V}(\mathrm{decode}(z))$ is piecewise constant, so $\nabla_z\tilde f=0$ almost everywhere and is undefined on decision boundaries; the "symbolic forcing" $\Lambda\cdot J_f$ of §6.6 vanishes almost everywhere. Verifier information can reach the transformer's parameters only through (a) which samples are labelled positive/negative in a contrastive loss, (b) score-function terms weighted by verifier outcomes (E-33), (c) verifier outputs used as inputs or supervised targets, or (d) a learned differentiable surrogate re-checked exactly.
- **Literature:** published energy reasoners obtain gradients from a *learned* energy, never from the checker. EBT trains through unrolled energy descent with a cross-entropy loss on the endpoint (Gladstone et al., arXiv:2507.02092 [verified, full text]); EMS "combines Equilibrium Matching with optional contrastive supervision to learn an energy function" and uses "energy gradients to guide refinement" (Rodriguez et al., arXiv:2612.07853 [verified abstract]); EBR trains a convergence score against whether the decoded output is correct, a supervised target, not a gradient of the checker (Chen, Gladstone et al., arXiv:2611.08977 [verified abstract; details per survey §1.2]). Verifier-in-the-loop provers (DeepSeek-Prover-V1.5, arXiv:2408.08152 [verified]) use proof-assistant outcomes as RL rewards, i.e. channel (b).
- **Correction (replace §1.1's sentence; apply the same substitution at every listed location):** "Consequently, the feedback is richer than a binary accept/reject signal. It is not differentiable: it reaches the model's parameters by selecting which derivations serve as positives and negatives in a contrastive loss, as rewards in a policy-gradient term, and as targets for auxiliary heads that predict the error type."
  For §8.1 replace "exact, stepwise, mathematically correct gradients" by "exact, stepwise correctness *labels*; the gradients are those of a learned energy trained on these labels."

### E-08 · §1.2, p. 3 and throughout — notation collisions and index drift
- **Original (examples):** trace "$\pi=(s_0,s_1,\ldots,s_T)$" (§1.2) vs generator "$\pi_\theta$" (§3.1) and $S=(s_1,\ldots,s_T)$ (§3.1); $\mathcal{T}$ = task set (§1.2), theorem-applicability check (§3.2) and theorem set (§5.1); $\mathcal{L}$ = symbolic language (§3.1), lemma set (§5.1) and objective (§6.3); $e_t$ = error type (§3.2) and local energy (§4.1); $\eta$ = error embedding (§3.3) and learning rate (§3.6); $f$ = feedback (§3.3), score function $f_\theta$ (§4.1) and drift $f_\theta(x_t)$ (§6.7); $k$ = outer iteration (§3.6) and CD steps (Alg. 1, §7.3); $t$ = step index and continuous time (§6.6); $\Psi$ (§3.6, §5.5) and $\Phi$ (§4.5) for the same co-evolution map; $\Delta$ = Laplacian (§6.6) and increment $\Delta\mathcal{K}$ (§5.5).
- **Category:** internal inconsistency. **Severity:** cosmetic (but it hides real errors, e.g. E-21).
- **Verification [verified]:** each collision located in the extracted text.
- **Correction:** adopt one table: trace $S=(s_1,\ldots,s_T)$; proposer $\pi_\phi$; energy $E_\theta$; Gibbs model $p_\theta$; language $\Sigma$; KB $\mathcal{K}=(\mathcal{A},\mathcal{T}h,\mathcal{L}m)$; objective $J$; error type $\epsilon_t\in\mathcal{E}$; local energy $e_t$; learning rate $\alpha_{\mathrm{lr}}$; outer round $r$; CD steps $K$; flow time $\tau$; co-evolution map $\Psi$ only.

---

## §2 Related Work (pp. 3–6)

### E-09 · §2.1, p. 4 and §10 — EBT misattributed and mischaracterised
- **Original:** "The Energy-Based Transformer (EBT) of EBT [2024] replaces the autoregressive factorization $p_\theta(x_t\mid x_{<t})$ with a global energy over the entire sequence"; reference "Xie, J., Du, Y., Wu, Y., and LeCun, Y. Energy-Based Transformers. arXiv preprint arXiv:2403.01032, 2024."
- **Category:** citation error. **Severity:** weakens (EBT is the paper's main architectural anchor).
- **Verification [verified]:** arXiv:2403.01032 is *Abatement of Ionizing Radiation for Superconducting Quantum Devices* (Loer et al., 1 Mar 2024). The EBT paper is Gladstone, Nanduru, Islam, Han, Ha, et al., *Energy-Based Transformers are Scalable Learners and Thinkers*, arXiv:2507.02092 (2 Jul 2025), the very paper reproduced in this paper's own Appendix C Fig. 3. Its abstract says EBTs "assign an energy … value to every input and candidate-prediction pair", and its full text describes "a decoder-only EBT, inspired by the GPT architecture … for autoregressive modeling" and "Autoregressive (AR) Language Models trained to predict the next discrete token" (EBT full text, §4–5 [verified]). EBT language models therefore keep the autoregressive factorization and use the energy to score/refine each next-token prediction; they do not place one global energy on the whole sequence.
- **Literature:** a sequence-level ("global") energy over text is the *residual EBM* of Deng et al., *Residual Energy-Based Models for Text Generation*, arXiv:2004.11714 [verified]: $p(x)\propto p_{LM}(x)\exp(-E_\theta(x))$, trained by noise-contrastive estimation. That is the correct precedent for §3–§6.
- **Correction:** "The Energy-Based Transformer (EBT) [Gladstone et al., 2025] learns an energy over input/candidate-prediction pairs and predicts by gradient descent on that energy; for language it remains autoregressive, refining each next-token distribution by energy minimisation. Sequence-level energies over text were introduced as residual EBMs [Deng et al., 2020], which reweight an autoregressive model by $\exp(-E_\theta)$." Replace the §10 entry by the Gladstone et al. reference and add Deng et al.

### E-10 · §2.1, p. 4; §2.3, p. 5; §2.5, p. 6; §5.6, pp. 16–17 — novelty claims contradicted by prior systems
- **Original:** "This hybridization—combining neural energy modeling with symbolic correctness—is, to our knowledge, novel" (§2.1); prior neuro-symbolic systems are "Unidirectional: the verifier only checks; it does not co-evolve. Non-recursive … Static: the symbolic knowledge base does not expand autonomously" and "This two-way, self-expanding verifier is a conceptual departure" (§2.3); "Versus DeepSeek-R1 (2025): R1 generates reasoning but cannot prove or formalize it"; "Versus o3/DeepMind Alpha models: These systems rely on prompting or external judges. RLS integrates symbolic logic inside the training loop"; "Versus classical neuro-symbolic AI: Old systems use static formal libraries" (§5.6).
- **Category:** unsupported claim. **Severity:** weakens.
- **Verification and literature [verified unless marked]:**
  - Formal checkers inside the training loop: GPT-f expert iteration against Metamath/Lean (Polu & Sutskever, arXiv:2009.03393); DeepSeek-Prover-V1.5, "reinforcement learning from proof assistant feedback (RLPAF)" (arXiv:2408.08152); AlphaProof, Hubert et al., *Olympiad-level formal mathematical reasoning with reinforcement learning*, Nature (2025), DOI 10.1038/s41586-025-09833-y (Crossref record); BFS-Prover-V2, multi-stage expert iteration for a Lean step-prover (arXiv:2509.06493). The "DeepMind Alpha models" therefore do not "rely on prompting or external judges"; AlphaGeometry pairs a language model with a symbolic deduction engine (Trinh et al., Nature 2024, DOI 10.1038/s41586-023-06747-5, Crossref record).
  - Growing verified libraries: LEGO-Prover, "Neural Theorem Proving with Growing Libraries" (arXiv:2310.00656); DreamCoder, library learning by abstraction (arXiv:2006.08381).
  - DeepSeek-R1 (arXiv:2501.12948) is a natural-language RL model; the comparison to it is accurate but not a novelty argument, because formal provers trained by RL (above) are the relevant comparison.
  - What remains new, as far as this review found, is the specific combination of a learned sequence energy, a typed step verifier with error categories, and a growing lemma library inside one loop [inferred: absence of a precedent is not provable by search].
- **Correction:** "Prior systems already train against formal verifiers (GPT-f, DeepSeek-Prover, AlphaProof, BFS-Prover-V2) and grow verified libraries (LEGO-Prover, DreamCoder). Our proposal differs in combining (i) a learned sequence-level energy used to rank candidates before verification, (ii) a typed step verifier whose error categories are prediction targets, and (iii) a lemma library admitted only by replayed proofs. Whether this combination helps is the hypothesis §7 tests." Delete "fundamentally new" in §5.6 and §4.7.

### E-11 · §2.2, p. 4 — CARM claims without sources; contradicts §6.6
- **Original:** "Continuous autoregressive models (CARMs) … This includes Neural ODE language models, diffusion-based sequence models, and continuous-time transformers. CARMs excel in domains requiring global consistency but struggle with discrete symbolic constraints"; "This allows the model to operate over discrete symbolic states without suffering the brittleness typical of applying CARMs".
- **Category:** unsupported claim (no citation, no evidence) and internal inconsistency (§6.6 and A.2 then model reasoning as a continuous flow $dS/dt=-\nabla_S E$ over the same states). **Severity:** weakens.
- **Verification [verified]:** no reference is attached to any CARM statement; "CARM" is not a term used by any reference in §10.
- **Correction:** cite specific works for each class or delete the paragraph; delete "without suffering the brittleness…" or reconcile with §6.6 by stating that continuous dynamics operate on a relaxation that is decoded and re-checked (E-36, E-37).

### E-12 · §2.3, p. 5 (item 4) and §5.3, p. 15 — "expand its axiom base via autoformalization"
- **Original:** RLS is designed to "4. expand its axiom base via autoformalization" (§2.3); "Verification is applied immediately: $\mathcal{V}(\hat x)=$ add to KB if $v_t=1$, discard / revise if $v_t=0$" (§5.3).
- **Category:** math error (logical soundness). **Severity:** invalidates a claim (that the verifier's signal stays sound as the KB grows).
- **Verification [verified, by derivation]:** an axiom is by definition not proved, so "verifying" it before admission can only mean checking it is well-formed. A single admitted axiom that contradicts the others makes every statement derivable (ex falso quodlibet), so every step passes $\mathcal{P}$, $v_t\equiv1$, the symbolic penalty vanishes and the training signal is destroyed. The §5.3 rule also applies a *step* check $v_t$ to a standalone statement $\hat x$ that has no $s_{<t}$; admitting a statement as a lemma requires a proof, and admitting it as a hypothesis requires a faithfulness check against the informal source, which the paper never mentions. §8.2(2) itself warns of "inconsistent lemmas, redundant axioms, semantic drift" (internal inconsistency with §2.3).
- **Literature:** autoformalization accuracy is far from perfect even for statements (Wu et al., *Autoformalization with Large Language Models*, arXiv:2205.12615 [verified]; ProofNet reports baseline statement-autoformalization results, arXiv:2302.12433 [verified]). The design doc for this repo already adopts the conservative rule (ontology statuses; "autoformalization into axioms … unsound") [verified, `docs/design/2026-12-22-ananta-end-to-end-design.md` §5].
- **Correction (§2.3 item 4):** "4. extend its lemma library by conservative extension only: a formalised statement enters the library as a lemma when a proof of it has been checked and replayed, and enters a single problem's context as a hypothesis when its faithfulness to the source has been checked; the axiom set $\mathcal{A}$ is fixed and versioned."
  **(§5.3):** "$\mathrm{admit}(\hat x)=\text{lemma}$ if a proof $\pi$ of $\hat x$ from $\mathcal{A}\cup\mathcal{T}h\cup\mathcal{L}m$ passes the checker and an independent replay; $=\text{hypothesis}$ (scoped to one problem) if $\hat x$ passes a faithfulness test against $x$ (back-translation agreement and agreement on test instances); otherwise discard."

### E-13 · §2.3, pp. 4–5 and §10 — miniF2F, "Jiang et al. 2022" and autoformalization citations
- **Original:** "Autoformalization efforts (ProofNet [Azerbayev et al., 2023], miniF2F [Zheng et al., 2021]) train LLMs to convert natural-language proofs into formal languages. Other systems couple LLMs with SMT solvers or logic engines for formal verification [Jiang et al., 2022]." References: "Zheng, P., Li, M., Zhang, J., Huang, J., and Wang, Q. miniF2F: A cross-system formal-to-formal verification benchmark. arXiv:2109.05543"; "Jiang, Y., Wang, X., Zheng, P., Wu, Z., and Zhang, J. Verifier-enhanced neural theorem proving. arXiv:2205.10324".
- **Category:** citation error. **Severity:** cosmetic.
- **Verification [verified]:** arXiv:2109.05543 is *On the optimization of the first weighted eigenvalue* (Biswas, Das, Ghosh). miniF2F is Zheng, Han, Polu, *MiniF2F: a cross-system benchmark for formal Olympiad-level mathematics*, arXiv:2109.00110; it is a benchmark of formal statements, not a method that trains LLMs to translate proofs. arXiv:2205.10324 is *Estimating electricity saving-potential in small offices using adaptive thermal comfort*; an arXiv title search for "Verifier-enhanced" returns no theorem-proving paper. ProofNet is a benchmark (it also proposes two statement-autoformalization methods), and its authors are Azerbayev, Piotrowski, Schoelkopf, Ayers, Radev, Avigad, not the list given.
- **Correction:** "Autoformalization has been studied with LLMs [Wu et al., 2022] and benchmarked on ProofNet [Azerbayev et al., 2023]; miniF2F [Zheng et al., 2021] is a cross-system benchmark of formal Olympiad statements. Provers trained against proof-assistant feedback include GPT-f [Polu and Sutskever, 2020] and DeepSeek-Prover-V1.5 [Xin et al., 2024]." Remove the Jiang et al. entry.

### E-14 · §2.4, p. 5 and §10 — self-improvement citations
- **Original:** "The Self-Evolving Curriculum (SEC) [Li et al., 2025] and EvoCurr [Li et al., 2024] automatically schedule training examples based on learning progress. Self-Generated Data. SEAL [Luo et al., 2024], SynPO, and DeepSeek-R1 use synthetic preference datasets or synthetic Q/A loops. Recursive Refinement. Models like Crescent [Crescent, 2024] and OPRO promote a 'refine-then-learn' loop."
- **Category:** citation error. **Severity:** cosmetic.
- **Verification [verified]:**
  - SEC, arXiv:2505.14970, is by Chen, Lu, Kim, Zhang, Tang et al., not "Li, Chen, Zhang".
  - arXiv:2402.10237 (cited for EvoCurr) is *Radiative-Conductive Heat Transfer Dynamics…*. EvoCurr is arXiv:2508.09586 (Aug 2025), "a general inference-time framework that co-evolves curricula and executable policies" for decision-making; it does not schedule *training* examples.
  - arXiv:2404.09827 (cited for SEAL) is *Triple Higgs couplings at LHC*. SEAL is Zweiger et al., *Self-Adapting Language Models*, arXiv:2506.10943 (2025); there is no "minimal supervision" paper by the listed authors that this review could find.
  - SynPO has no reference; it is *Self-Boosting Large Language Models with Synthetic Preference Data*, arXiv:2410.06961. DeepSeek-R1 has no reference; arXiv:2501.12948. OPRO has no reference; it is *Large Language Models as Optimizers*, arXiv:2309.03409, a prompt-optimisation method, not "refine-then-learn" training.
  - arXiv:2406.10183 (cited for Crescent) is a helioseismology paper; an arXiv title search for "Crescent" returns no LLM paper. Not identified.
- **Correction:** replace with the verified IDs above; delete Crescent unless a source is found; describe EvoCurr as an inference-time curriculum and OPRO as prompt optimisation.

### E-15 · §1 p. 2, §2.4 p. 5, §6.5 p. 19 — "harder to game", "mitigate reward hacking and collapse", "immune to reward hacking"
- **Original:** "harder to game" (§1); "By replacing statistical feedback with symbolic feedback … we mitigate reward hacking and collapse" (§2.4); "This makes optimization: … immune to reward hacking, inherently self-correcting" (§6.5).
- **Category:** unsupported claim (and, for the paper's own parameterisation, a math error). **Severity:** invalidates a claim ("immune"); weakens ("mitigate").
- **Verification [verified]:**
  1. *The paper's own energy is hackable.* From §4.3 on, the fixed penalty $\alpha(1-v_t)$ of §3.4 is replaced by the learned term $\lambda^\top\tilde f_t$. Under the §3.6 update, $\partial(\lambda^\top\tilde f_t)/\partial\lambda=\tilde f_t$, so every step lowers $\lambda^\top\tilde f_t$ for the feedback actually observed, including invalid steps. Script check E5: the learned penalty on an invalid step goes from 1.13 to −45.67 in 500 steps and is unbounded below.
  2. *Exact checkers remove label noise, not specification gaming.* $SV$ counts valid steps, so inserting trivially valid steps raises it without progress: 3 valid of 10 becomes 0.94 after 100 trivial steps (script E9). A faithful-looking but wrong formalisation passes a perfect checker (E-12).
- **Literature [verified abstracts]:** Skalse et al. prove that for the set of all stochastic policies two reward functions are "unhackable" only if one is constant (arXiv:2209.13085), so "immune" cannot hold for any non-trivial proxy such as $SV$. In a Lean loop with an exact checker, "each step-level reward we tested favoured a different unwanted habit" (Braun, arXiv:2612.08936). RLVR gains on MATH-500 can appear even with random rewards because of GRPO's clipping bias (Shao et al., arXiv:2506.10947), so improvement under a verifier reward is not evidence the verifier signal caused it. On collapse: verifier-filtered retraining avoids collapse in the near term but converges to the verifier's "knowledge center" (arXiv:2510.16657), and selection by a verifier that sees a biased slice "precipitates" collapse (arXiv:2606.13732). Even FormalRewardBench, which calls binary proof-assistant rewards free of reward hacking, notes they give no signal on hard problems (arXiv:2605.10141).
- **Correction (§6.5):** "Because the step labels come from an exact checker rather than a learned reward model, they carry no label noise on the steps the checker can decide. They remain open to specification gaming (trivially valid steps, unfaithful formalisations) and the learned weights on verifier features must be fixed, not trained, or the penalty can be optimised away. We therefore (i) keep the penalty weight a fixed constant $\alpha>0$, (ii) train only on terminal or exactly checked labels, and (iii) monitor habit statistics such as derivation length and the share of trivial steps." Replace "harder to game" (§1) by "free of label noise on decidable steps" and "we mitigate reward hacking and collapse" (§2.4) by "we remove label noise; collapse and specification gaming must still be monitored (§8.2)".

---

## §3 Mathematical Preliminaries (pp. 6–9)

### E-16 · §3.1 p. 6, §4.1 p. 10, §4.5 p. 12, Alg. 1 p. 34 — three incompatible generators
- **Original:** "The LLM defines a parametric generator $\pi_\theta$: $\pi_\theta(s_t\mid s_{<t})=p_\theta(s_t\mid s_{1:t-1})$. Unlike autoregressive models, we do not assume the sequence is the primary generative object" (§3.1); "The generator defines a score function $f_\theta:\mathcal{L}^T\to\mathbb{R}$ … The network does not predict the next token" (§4.1); "Candidate reasoning sample from $p_\theta(S)\propto\exp(-E_\theta(S))$" (§4.5); "Sample initial reasoning $S^{(0)}\sim\pi_\theta$" (Alg. 1).
- **Category:** internal inconsistency. **Severity:** invalidates a claim ("the network does not predict the next token"; "energy-based reasoning replaces token-logit prediction", §3.7).
- **Verification [verified]:** the same symbol θ parameterises an autoregressive sampler (§3.1, §3.6, Alg. 1), a scalar scorer that "does not predict the next token" (§4.1) and a Gibbs distribution over $\mathcal{L}^T$ (§4.5, §6.2). A scalar scorer cannot be sampled autoregressively, and the paper gives no MCMC or proposal for sampling the Gibbs form over a discrete space (the only dynamics, §6.7, are noise-free; see E-37). Nothing says whether $\pi_\theta$ and $E_\theta$ share weights or how $\pi_\theta$ is trained (E-22).
- **Literature:** the standard well-posed form is the residual EBM $p_\theta(S)\propto\pi_\phi(S)\exp(-E_\theta(S))$ with an autoregressive proposer $\pi_\phi$, trained by noise-contrastive estimation and sampled by importance resampling of proposer samples (Deng et al., arXiv:2004.11714 [verified]). For RL-tuned models the KL-regularised optimum already has this form, $\pi^*\propto\pi_{\mathrm{ref}}\exp(r/\beta)$ (Tan et al., arXiv:2512.18730 [verified abstract]).
- **Correction (§3.1):** "Candidates come from an autoregressive proposer $\pi_\phi(s_t\mid s_{<t})$. A separate scalar energy $E_\theta(S)$ defines the residual model $p_{\theta}(S)=\pi_\phi(S)\exp(-E_\theta(S))/Z_\theta$, $Z_\theta=\mathbb{E}_{\pi_\phi}[\exp(-E_\theta(S))]$. We sample $p_\theta$ by drawing $N$ proposals from $\pi_\phi$ and resampling them with weights $\propto\exp(-E_\theta)$; at $N\to\infty$ this is exact." Rename §4.1's "Generator Network" to "Energy Network".

### E-17 · §3.2, p. 7 and §5.2, pp. 14–15 — ill-typed verifier composition; two error taxonomies
- **Original:** "$\mathcal{V}=\mathcal{P}\circ\mathcal{T}\circ\mathcal{S}$" (§3.2) and "$v_t=\mathcal{S}(s_t)\cdot\mathcal{T}_{\mathrm{app}}(s_t,\mathcal{K})\cdot\mathcal{P}(s_t,s_{<t})$" (§5.2); error types "premise violation, type mismatch, illegal rewrite, undefined symbol" (§3.2) vs "$e_t\in\{$syntax, premise, semantic, unknown$\}$" (§5.2).
- **Category:** math error (composition) and internal inconsistency (taxonomy). **Severity:** cosmetic.
- **Verification [verified]:** $\mathcal{S}$ returns $\{0,1\}$ (§5.2, Stage 1), so $\mathcal{T}\circ\mathcal{S}$ would apply theorem applicability to a bit. The product in §5.2 is the operative definition. The taxonomies share only "premise".
- **Correction:** "$\mathcal{V}$ runs $\mathcal{S}$, then $\mathcal{T}_{\mathrm{app}}$, then $\mathcal{P}$, stopping at the first failure; $v_t$ is the conjunction of the stages that ran and $e_t$ names the first failing stage." Use one taxonomy, e.g. $e_t\in\{\text{syntax},\text{type},\text{no-applicable-rule},\text{refuted},\text{unknown}\}$, where "unknown" means time-out or resource limit and is not an error (E-29).

### E-18 · §3.3 p. 7, §4.2 pp. 10–11, §4.5 p. 12 — energy needs the verifier's output before it can be evaluated
- **Original:** "$F=(f_1,\ldots,f_T),\ f_t=\phi(v_t,c_t,e_t)$"; "$E_\theta(S,F)$" (§3.4, §4.3, §6.1); "Candidate reasoning sample from $p_\theta(S)\propto\exp(-E_\theta(S))$, 2. Run symbolic verification" (§4.5).
- **Category:** internal inconsistency. **Severity:** weakens.
- **Verification [verified]:** $E_\theta(S,F)$ cannot be computed until $F=\mathcal{V}(S)$ is known, so (i) sampling from $\exp(-E_\theta(S,\mathcal{V}(S)))$ requires verifying every candidate the sampler touches, which contradicts the §4.5 ordering "sample, then verify"; (ii) ranking candidates by this energy is never cheaper than verifying them, so the energy cannot serve as a search heuristic; (iii) at inference the verifier is called inside the model. The paper also never says whether $W_v,W_c,W_e,\psi,\lambda$ belong to θ; $\tilde f_t=\psi(\phi(\cdot))$ is an embedding of an embedding with no stated reason for two maps.
- **Literature:** in EBT and EMS the energy is a function of (input, candidate) only and is used to rank or refine candidates *before* any external check (arXiv:2507.02092; arXiv:2612.07853 [verified abstracts]).
- **Correction:** "The energy $E_\theta(x,S)$ depends only on the problem $x$ and the candidate $S$. Verifier outputs enter training as labels (which candidates are positives and negatives, E-21) and as targets of an auxiliary head $\hat e_\theta(x,S_{\le t})$ trained with cross-entropy to predict $e_t$. At inference, candidates are ranked by $E_\theta$ and accepted only if $\mathcal{V}$ accepts them."

### E-19 · §3.4 p. 8, §4.1 p. 10, §4.3 p. 11, §5.5 p. 16, §6.1 p. 18, §6.5 p. 19, A.1 p. 33 — five different energies
- **Original:**
  (§3.4) $E_\theta(S,F)=\sum_t\alpha(1-v_t)+\beta\sum_tD_\theta(s_t,s_{<t})+\gamma R_\theta(S)$;
  (§4.1) $E_\theta(S)=\sum_t e_t$;
  (§4.3, A.1) $E_\theta(S,F)=\sum_t\big(g_\theta(h_t,s_t,s_{<t})+\lambda^\top\tilde f_t\big)+\gamma R_\theta(S)$;
  (§5.5) $E_\theta=\sum_t e^{\mathrm{neural}}_t+\lambda^\top\tilde f_t$;
  (§6.1) $E_\theta(S,F)=\sum_t g_\theta(\cdot)+\lambda^\top\tilde f_t+\gamma R_\theta(S)$, with $\lambda^\top\tilde f_t$ outside the sum;
  (§6.5) $\nabla_\theta E_\theta=\sum_t\nabla_\theta g_\theta(h_t,s_t)+\ldots$ (argument $s_{<t}$ dropped).
  Also "$E_\theta(S,F):\mathcal{L}^T\to\mathbb{R}$" (§3.4).
- **Category:** internal inconsistency. **Severity:** weakens.
- **Verification [verified]:** in §5.5 and §6.1 the index $t$ in $\lambda^\top\tilde f_t$ is unbound. The fixed penalty $\alpha(1-v_t)$ (θ-independent, cannot be trained away) and the learned $\lambda^\top\tilde f_t$ (can be, E-15) behave differently. The $\beta D_\theta$ term disappears after §3.4. The stated domain $\mathcal{L}^T$ omits $F$.
- **Correction:** state one energy and use it everywhere:
  $$E_\theta(x,S)=\sum_{t=1}^{T}g_\theta(x,s_{\le t})\;+\;\gamma\,R_\theta(S),\qquad E_\theta:\ \mathcal{X}\times\Sigma^{*}\to\mathbb{R},$$
  and, if a verifier penalty is wanted in the *training target* (not in the model), use the fixed $P(S)=\alpha\sum_t(1-v_t)$ with constant $\alpha>0$ only inside the loss of E-21.

### E-20 · §3.4, p. 8 and A.1, p. 33 — undefined "backward pass"; regularisers minimised by collapse
- **Original:** "$D_\theta(s_t,s_{<t})=\|h_t-\tilde h_t\|^2$ where $h_t$ is the hidden state from forward generation and $\tilde h_t$ is the state reconstructed in a backward pass (EBM consistency)"; "$R_\theta(S)=\sum_{t=2}^T\ell(h_t,h_{t-1})$ with $\ell$ a smoothness regularizer (e.g., cosine distance)"; "This establishes the smoothness regularizer as a stabilizing influence in the energy gradient field" (A.1).
- **Category:** missing definition ($\tilde h_t$) and math error (stabilisation claim). **Severity:** weakens.
- **Verification [verified]:** no network, loss or procedure produces $\tilde h_t$. Both terms are minimised by constant (or, for cosine distance, parallel) hidden states: $R=0$ whenever all $h_t$ are parallel. Under an objective that lowers energy everywhere (E-22, E-33) they therefore push toward representational collapse; $R$ also penalises legitimately large steps (case splits, lemma applications). The chain rule in A.1 is correct: the script's check E8 reproduces $\nabla_\theta R$ for a tanh network with cosine $\ell$ to relative error 4.5e-10. A correct gradient does not, however, "establish" stability; that requires an argument about the dynamics.
- **Literature:** anti-collapse terms (variance/covariance penalties, VICReg) are standard when energies or embeddings are trained without enough negatives [inferred]; LeCun et al.'s 2006 tutorial discusses which energy losses collapse [inferred, not opened].
- **Correction:** delete $D_\theta$ unless $\tilde h_t$ is defined; keep $R_\theta$ only as an ablation together with a variance floor, e.g. add $\mu\sum_j\max(0,1-\mathrm{std}_t(h_{t,j}))$. Replace the A.1 sentence by "This gives the gradient of the coherence term; whether it stabilises training is an empirical question we test by ablation."

### E-21 · §3.5, p. 8 — objective, sampling distribution and estimator do not match
- **Original:** "We minimize: $\theta^*=\arg\min_\theta\mathbb{E}_{S\sim\pi_\theta}[E_\theta(S,F)]$. This requires sampling from an energy-based distribution: $p_\theta(S)\propto\exp(-E_\theta(S,F))$. We use gradient estimators: $\nabla_\theta\mathbb{E}_S[E_\theta(S)]\approx\mathbb{E}_{S^+}[\nabla_\theta E_\theta(S^+)]-\mathbb{E}_{S^-}[\nabla_\theta E_\theta(S^-)]$ where $S^+$ are low-energy sequences generated with verifier feedback, $S^-$ are high-energy sequences obtained via Langevin perturbation or contrastive sampling. This is a contrastive divergence–style update".
- **Category:** math error. **Severity:** invalidates a claim (that the update optimises the stated objective, and that it is contrastive divergence).
- **Verification [verified, derivation + script E1/E3]:**
  1. The expectation is under the proposer $\pi_\theta$, then sampling is said to be from $p_\theta\propto e^{-E}$; the two are different distributions (E-16).
  2. Whatever the sampling distribution, $\nabla_\theta\mathbb{E}_{q}[E_\theta]$ for a fixed $q$ is $\mathbb{E}_q[\nabla_\theta E_\theta]$, with no negative phase; for $q=p_\theta$ see E-33 (an expectation under one distribution plus a covariance, again no $S^-$).
  3. The positive-minus-negative form is the gradient of the *negative log-likelihood* of a target distribution $q$ under $p_\theta$:
  $$J(\theta)=-\mathbb{E}_{S\sim q}[\log p_\theta(S)]=\mathbb{E}_{q}[E_\theta(S)]+\log Z_\theta,\qquad \nabla_\theta J=\mathbb{E}_{S^+\sim q}[\nabla_\theta E_\theta(S^+)]-\mathbb{E}_{S^-\sim p_\theta}[\nabla_\theta E_\theta(S^-)].$$
  Script E3 confirms this identity to relative error 3.2e-10 against finite differences. Here $S^-$ are **samples from the current model**, not "high-energy" or "bad" sequences; they concentrate where the model's energy is *low*, the opposite of "high-energy".
  4. Contrastive divergence (CD-$k$) approximates the second expectation by $k$ steps of an MCMC kernel that leaves $p_\theta$ invariant, started at data (Hinton 2002). Noise-free gradient steps are not such a kernel (E-37), and "verifier-filtered positives minus perturbed negatives" is not CD.
- **Literature:** maximum-likelihood EBM training: Hinton, *Training Products of Experts by Minimizing Contrastive Divergence*, Neural Computation 14(8), 2002, DOI 10.1162/089976602760128018 [verified, Crossref]; Song & Kingma, *How to Train Your Energy-Based Models*, arXiv:2101.03288 [verified abstract: MLE with MCMC, score matching, NCE]; Langevin-sampled negatives with replay buffers, Du & Mordatch, arXiv:1903.08689 [verified]; short-run non-convergent MCMC treated as a learned sampler, Nijkamp et al., arXiv:1904.09770 [verified]. Recent energy reasoners avoid the negative phase altogether: EBT trains through the optimiser with a supervised loss (arXiv:2507.02092), and EMS/EqM regress the energy gradient onto a target field, adding InfoNCE over perturbed negatives (arXiv:2612.07853; Equilibrium Matching, Wang & Du, arXiv:2510.02300 [verified abstracts]).
- **Correction (paste-ready replacement for §3.5):**
  > Let $q$ be the distribution of checker-accepted derivations (a replay pool of traces with $v_t=1$ for all $t$). We train the energy by maximum likelihood,
  > $$J(\theta)=\mathbb{E}_{S\sim q}[E_\theta(S)]+\log Z_\theta,\qquad \nabla_\theta J=\mathbb{E}_{S^+\sim q}[\nabla_\theta E_\theta(S^+)]-\mathbb{E}_{S^-\sim p_\theta}[\nabla_\theta E_\theta(S^-)],$$
  > where $S^-$ are samples from the current model obtained by $K$ steps of a $p_\theta$-invariant kernel (or, in the residual form of §3.1, by importance resampling of proposer samples). $S^-$ are model samples, not necessarily invalid. Alternatively we use a discriminative loss over checker-labelled pairs, which needs no model samples:
  > $$\ell_{\mathrm{pair}}=\log\!\big(1+e^{E_\theta(S^+)-E_\theta(S^-)}\big),\qquad \ell_{\mathrm{NCE}}=E_\theta(S^+)+\log\!\Big(e^{-E_\theta(S^+)}+\sum_{j=1}^{m}e^{-E_\theta(S^-_j)}\Big),$$
  > with $S^+$ accepted and $S^-_j$ rejected by the checker (rejected, not merely perturbed).
  Script E3 checks the gradients of both discriminative losses against finite differences (relative errors 2.2e-10 and 7.0e-10).

### E-22 · §3.6, p. 9 — the recursive update has no negative phase; verifier has no effect on it
- **Original:** "$S^{(k)}\sim\pi_{\theta^{(k)}}$; $F^{(k)}=\mathcal{V}(S^{(k)})$; $\theta^{(k+1)}=\theta^{(k)}-\eta\nabla_\theta E_\theta(S^{(k)},F^{(k)})$ (EBM update)".
- **Category:** math error. **Severity:** invalidates a claim (that the loop teaches the model which derivations are valid).
- **Verification [verified, script E4]:** this is single-sample energy descent on whatever the proposer emits. With the §3.4 penalty, $\nabla_\theta\alpha(1-v_t)=0$, so the update is identical with or without the verifier (true by construction; the script confirms the parameter vectors are equal). It lowers the energy of sampled invalid derivations as readily as valid ones: in E4 (300 updates, a fixed uniform proposer, one toy run) the mean neural energy of invalid candidates fell from 1.242 to 0.551 and of valid ones from 1.156 to 0.715, so invalid candidates ended *below* valid ones. Which group falls faster depends on the features; the point is that nothing in the update favours valid derivations. Nothing trains the proposer $\pi_\theta$ either: the energy update does not change the distribution $S^{(k)}$ is drawn from unless the two share parameters, which is never stated.
- **Literature:** a proposer improves from checker outcomes through expert iteration (fine-tuning on its own verified outputs: Polu & Sutskever, arXiv:2009.03393 [verified]; STaR, arXiv:2203.14465 [verified]) or policy gradient with a checker reward (DeepSeek-Prover-V1.5, arXiv:2408.08152 [verified]); in a matched-budget Lean study these two ended within 0.5 points (arXiv:2612.08936 [verified abstract]).
- **Correction (replace the three-line loop):**
  $$S^{(r)}_{1:N}\sim\pi_{\phi^{(r)}},\quad F^{(r)}=\mathcal{V}(S^{(r)}),\quad \mathcal{Q}^{(r+1)}=\mathcal{Q}^{(r)}\cup\{S^{(r)}_i:\ \text{all }v_t=1\},$$
  $$\theta^{(r+1)}=\theta^{(r)}-\eta\,\nabla_\theta J(\theta;\mathcal{Q}^{(r+1)})\ \ \text{(E-21)},\qquad \phi^{(r+1)}=\phi^{(r)}+\eta'\,\nabla_\phi\,\mathbb{E}_{S\sim\mathcal{Q}^{(r+1)}}[\log\pi_\phi(S)]\ \ \text{(expert iteration)}.$$

### E-23 · §3.6 p. 9, §4.4 p. 11, §4.5 p. 12 — the verifier itself is mutated
- **Original:** "$\mathcal{V}$ is itself updated via autoformalization using sequences from $\pi_\theta$. Thus: $\mathcal{V}^{(k+1)}=\text{Verify-Expand}(\mathcal{V}^{(k)},S^{(k)},F^{(k)})$" (§3.6); "$\mathcal{V}^{(k+1)}\leftarrow\mathrm{Update}(\mathcal{V}^{(k)},S^{(k)},F^{(k)})$" (§4.4); "$(\theta,\mathcal{V})^{(k+1)}=\Phi(\ldots)$" (§4.5).
- **Category:** missing definition (Verify-Expand, Update, Ψ, Φ are never defined) and math error (soundness). **Severity:** weakens.
- **Verification [verified]:** if the checking procedure changes with the model's outputs, a step's validity is no longer a fixed fact and a model can make its own outputs valid by changing the checker; see E-12 for the inconsistent-axiom case. §5.4 and Alg. 2 describe something safer, growing the lemma set $\mathcal{L}$ only, which is a conservative extension when each lemma is proved.
- **Correction:** "The checker $\mathcal{V}$ is fixed and versioned. Only the lemma library grows: $\mathcal{K}^{(r+1)}=\mathcal{K}^{(r)}\cup\Delta\mathcal{K}$ where every element of $\Delta\mathcal{K}$ carries a proof that $\mathcal{V}$ accepts and an independent replay confirms. Growth changes what is cheap to derive, never what is true."

### E-24 · §3.7, p. 9 and §4.7, p. 13 — "fundamentally different" comparisons
- **Original:** "Energy-based reasoning replaces token-logit prediction … Learning is shaped by structured correctness signals rather than reward heuristics" (§3.7); "Transformers generate probability distributions; SLE generates energy fields … Diffusion transitions follow stochastic flows; SLE follows verifier-constrained flows … GANs use adversarial gradients; SLE uses formal logic gradients … The SLE is a fundamentally new hybrid" (§4.7).
- **Category:** unsupported claim. **Severity:** weakens.
- **Verification [verified]:** an energy over sequences defines a probability distribution $p\propto e^{-E}$ (the paper's own §6.2), so "probability distributions vs energy fields" is a change of parameterisation, not of kind. "Formal logic gradients" does not exist (E-07); "verifier-constrained flows" has no definition beyond §6.6 (E-36). The proposer in §3.1 *is* a token-logit predictor (E-16).
- **Correction:** "The SLE adds to an autoregressive proposer a learned sequence-level energy trained on checker labels, and a checker that gates acceptance."

---

## §4 Architecture (pp. 9–13)

### E-25 · §4 (whole) — no inference procedure
- **Original:** §4 describes training-time components only; §4.5 lists the training loop.
- **Category:** missing definition. **Severity:** weakens.
- **Verification [verified]:** no section says what runs at test time: whether the proposer samples once or N times, whether the energy ranks or refines candidates, whether the checker gates the answer, what the compute budget is. Every §7 number depends on this.
- **Correction (new §4.8):** "At inference, the proposer draws $N$ candidates; candidates are ranked by $E_\theta(x,S)$ (optionally refined by $K$ steps of energy descent in a relaxed space, then decoded); the checker is called on candidates in rank order until one is accepted or the budget $B$ of checker calls is spent. We report solve rate as a function of $B$."

### E-26 · §4.6, p. 12 — loop figure is not closed
- **Original:** the "Information Flow Overview" figure and "the SLE forms a closed thermodynamic loop of reasoning".
- **Category:** internal inconsistency. **Severity:** cosmetic.
- **Verification [verified, rendered p. 12]:** five boxes; two-headed arrows Generator ↔ SVI and SVI ↔ Symbolic Memory/KB; one vertical connector through SVI and EAM to RUC; no edge from RUC back to the Generator or KB, and the arrows run through the box labels. "Thermodynamic" has no referent (no temperature or entropy appears in the model).
- **Correction:** redraw with edges Proposer → Checker → (labels) → Energy/Proposer training → Proposer, and Checker → Library → Checker; delete "thermodynamic".

---

## §5 The Recursive Logic Subsystem (pp. 13–17)

### E-27 · §5.1, p. 14 — KB metadata with no consumer
- **Original:** metadata contains "embedding representations for fast semantic retrieval".
- **Category:** missing definition. **Severity:** cosmetic.
- **Verification [verified]:** no component retrieves from the KB; the KB is read only by $\mathcal{T}_{\mathrm{app}}$ (§5.2), which matches conclusions, not embeddings. The proposer never sees KB items.
- **Correction:** "…embedding representations, used to retrieve the $k$ most relevant lemmas into the proposer's context and to offer them as actions." (or delete the item).

### E-28 · §5.2 Stage 2, p. 14 — theorem-applicability test is inverted and ignores instantiation
- **Original:** "$\mathcal{T}_{\mathrm{app}}(s_t,\mathcal{K})=1$ if $\exists x\in\mathcal{K}:\ \mathrm{premises}(s_t)\subseteq\mathrm{conclusion}(x)$".
- **Category:** math error. **Severity:** weakens.
- **Verification [verified, by derivation]:** a step $s_t$ is justified by a KB item $x$ when $x$'s *hypotheses*, instantiated, are available and $x$'s *conclusion*, instantiated, is $s_t$. The paper requires instead that the step's premises be contained in a conclusion, which (i) reverses the direction of inference, (ii) treats a single conclusion as a set, and (iii) has no substitution, so a general lemma $\forall a,b.\ (a+b)^2=a^2+2ab+b^2$ can never justify the instance $(x+1)^2=x^2+2x+1$. `premises` and `conclusion` are never defined.
- **Correction:**
  $$\mathcal{T}_{\mathrm{app}}(s_t,\mathcal{K},\Gamma_{<t})=1\iff\exists x\in\mathcal{K},\ \exists\sigma:\ \mathrm{hyp}(x)\sigma\subseteq\Gamma_{<t}\ \wedge\ \mathrm{concl}(x)\sigma\equiv s_t\ \wedge\ \mathrm{side}(x)\sigma\ \text{discharged},$$
  "where $\Gamma_{<t}$ is the problem's hypotheses together with $s_1,\ldots,s_{t-1}$, $\sigma$ a substitution, $\equiv$ syntactic equality modulo the normaliser, and $\mathrm{side}(x)$ the lemma's side conditions."

### E-29 · §5.2 Stage 3, pp. 14–15 — entailment oracle is uncomputable as a total 0/1 function; ignores background theory
- **Original:** "Uses a symbolic solver such as Lean, Z3, or a custom ATP backend. $\mathcal{P}(s_t,s_{<t})=1$ if $s_t$ semantically follows from $s_{<t}$, 0 otherwise"; "$v_t=\mathcal{S}\cdot\mathcal{T}_{\mathrm{app}}\cdot\mathcal{P}$"; "$v_t\in\{0,1\}$" (§3.2).
- **Category:** math error. **Severity:** weakens.
- **Verification [verified, by derivation; decidability facts inferred from standard results]:** for first-order logic, validity is semi-decidable only (Church–Turing), so no procedure returns 0/1 on every input; Z3 answers sat/unsat/unknown, and Lean checks a supplied proof rather than deciding entailment. A binary $v_t$ therefore scores every time-out as a false step, which penalises hard-but-valid steps. Entailment "from $s_{<t}$" alone omits the axioms, lemmas and problem hypotheses, and requiring both $\mathcal{T}_{\mathrm{app}}$ and $\mathcal{P}$ rejects valid steps that follow from the background theory without matching one KB item.
- **Literature:** this repository's own checker returns three verdicts (PROVED, REFUTED, UNKNOWN) with separate statuses for malformed input and resource limits [verified, `src/rls/checker.py`, version `ananta.rls.v2`]; the energy-reasoning survey recommends calibrated handling of UNKNOWN [verified, survey scope].
- **Correction:**
  $$\mathcal{P}(s_t;\Gamma_{<t})=\begin{cases}\textsf{proved}&\text{if the backend returns a checked proof of } \mathcal{A}\cup\mathcal{T}h\cup\mathcal{L}m\cup\Gamma_{<t}\vdash s_t,\\ \textsf{refuted}&\text{if it returns a checked countermodel},\\ \textsf{unknown}&\text{on time-out or resource limit,}\end{cases}$$
  "A step is accepted ($v_t=1$) if $\mathcal{S}$ passes and either $\mathcal{T}_{\mathrm{app}}$ or $\mathcal{P}$ returns proved; it is rejected ($v_t=0$) if $\mathcal{S}$ fails or $\mathcal{P}$ returns refuted; otherwise $v_t=\bot$ and the step is excluded from both positives and negatives."

### E-30 · §5.4, pp. 15–16 (vs §8.2(4), p. 28) — "compounding effect" of lemma growth
- **Original:** "This creates a compounding effect: The proofs become shorter, verification becomes faster, higher-level abstractions emerge, The depth of reasoning increases."
- **Contradicted by:** "As the RLS KB grows: $|\mathcal{K}|\to\infty$, symbol retrieval and inference may become computationally intractable" (§8.2(4)).
- **Category:** unsupported claim (and internal inconsistency). **Severity:** weakens.
- **Verification [verified]:** no measurement, bound or argument supports any of the four effects. A larger library enlarges the branching factor of $\mathcal{T}_{\mathrm{app}}$, which slows search unless the library is pruned, which is exactly §8.2(4)'s concern.
- **Literature:** an audit of LEGO-Prover found "no evidence of the direct reuse of learned lemmas" and that it "does not in fact improve over" its baseline at matched cost (Berlot-Attwell, Rudzicz, Si, *LLM Library Learning Fails: A LEGO-Prover Case Study*, arXiv:2504.03048 [verified abstract]). The self-learning survey lists compact, capped libraries outperforming oversized ones (DreamProver row) [inferred from survey].
- **Correction:** "We hypothesise that admitted lemmas shorten later proofs. We will measure reuse (fraction of later accepted proofs citing each lemma), proof length and checker cost with and without each lemma (removal ablation), and cap the library size."

### E-31 · §5.5, p. 16 — "Neural → Logic" update admits model output without a check
- **Original:** "The LLM generates: 1. new theorems, 2. candidate lemmas, 3. improved formalizations, 4. reasoning shortcuts. These update the KB: $\mathcal{K}^{(k+1)}=\mathcal{K}^{(k)}\cup\Delta\mathcal{K}$."
- **Category:** internal inconsistency (with §5.4 and Alg. 2, which require ATP verification). **Severity:** weakens.
- **Verification [verified]:** §5.5 has no verification step between generation and $\Delta\mathcal{K}$; "reasoning shortcuts" and "improved formalizations" are not statements that can be proved.
- **Correction:** "$\Delta\mathcal{K}=\{x\in\text{model proposals}:\ \mathcal{V}\text{ accepts a proof of }x\text{ and an independent replay agrees}\}$; formalisations and shortcuts are stored as non-authoritative hints, never as KB facts." (See E-23.)

---

## §6 Unified objective (pp. 17–21)

### E-32 · §6.2, p. 18 — partition function may diverge
- **Original:** "$p_\theta(S)=\frac{1}{Z_\theta}\exp(-E_\theta(S))$, $Z_\theta=\sum_{S\in\mathcal{L}^T}\exp(-E_\theta(S))$. Since exact computation of $Z_\theta$ is intractable, we use approximate gradient estimators."
- **Category:** math error. **Severity:** weakens.
- **Verification [verified, by derivation]:** $\mathcal{L}$ is a language of well-formed expressions (§3.1), hence countably infinite, so $\mathcal{L}^T$ is infinite. If $E_\theta$ is bounded, as any network with bounded output is, then $Z_\theta\ge|\mathcal{L}^T|\,e^{-\sup E}=\infty$, and $p_\theta$ does not exist; intractability is not the issue, existence is. Fixed $T$ also excludes derivations of other lengths.
- **Correction:** use the residual form of E-16, for which $Z_\theta=\mathbb{E}_{\pi_\phi}[e^{-E_\theta}]\le e^{-\inf E_\theta}<\infty$ for any energy bounded below, over variable-length $S\in\Sigma^*$; or restrict the support to a finite candidate set (for example the proposer's top-$N$).

### E-33 · §6.3, pp. 18–19 — the gradient derivation is wrong, and the objective is degenerate
- **Original:** "$\mathcal{L}(\theta)=\mathbb{E}_{S\sim p_\theta}[E_\theta(S)]$. Differentiating: $\nabla_\theta\mathcal{L}(\theta)=\mathbb{E}_{S\sim p_\theta}[\nabla_\theta E_\theta(S)]-\mathbb{E}_{S\sim p_\theta}[E_\theta(S)\nabla_\theta\log p_\theta(S)]$. Using the score function identity: $\nabla_\theta\log p_\theta(S)=-\nabla_\theta E_\theta(S)+\mathbb{E}_{S'}[\nabla_\theta E_\theta(S')]$, we obtain: $\nabla_\theta\mathcal{L}=\mathbb{E}_{S^+}[\nabla_\theta E_\theta(S^+)]-\mathbb{E}_{S^-}[\nabla_\theta E_\theta(S^-)]$. Interpretation. Learning reduces energy of good sequences ($S^+$) and increases energy of bad sequences ($S^-$)."
- **Category:** math error. **Severity:** invalidates a claim (the paper's central derivation and the "theoretical connections to contrastive divergence" promised in §6).
- **Verification [verified, re-derived; script E1, E2]:** take a finite support so that every quantity exists.
  1. *Sign.* $\nabla_\theta\sum_S p_\theta(S)E_\theta(S)=\sum_S p_\theta\nabla_\theta E_\theta+\sum_S E_\theta\nabla_\theta p_\theta$ and $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$, so the score term enters with a **plus** sign.
  2. *Identity.* The paper's $\nabla_\theta\log p_\theta=-\nabla_\theta E_\theta+\mathbb{E}_{p_\theta}[\nabla_\theta E_\theta]$ is correct.
  3. *Substitution.* $\mathbb{E}_p[E\,\nabla\log p]=-\mathbb{E}_p[E\nabla E]+\mathbb{E}_p[E]\,\mathbb{E}_p[\nabla E]=-\mathrm{Cov}_p(E,\nabla_\theta E)$. Hence
  $$\nabla_\theta\,\mathbb{E}_{p_\theta}[E_\theta]=\mathbb{E}_{p_\theta}[\nabla_\theta E_\theta]-\mathrm{Cov}_{p_\theta}(E_\theta,\nabla_\theta E_\theta).$$
  Every term is an expectation under the single distribution $p_\theta$; no $S^+$ or $S^-$ can arise. Script E1 (30 candidates, 7 parameters, a softplus/quadratic/sine energy plus a θ-independent penalty): the corrected formula matches finite differences to 1.3e-10; the paper's first line (minus sign) has relative error 1.09; the paper's final line with $S^+$=valid, $S^-$=invalid has relative error 0.54; dropping the covariance term has 0.55.
  4. *Where the verifier acts.* Write $E_\theta=N_\theta+P$ with $P=\alpha\sum_t(1-v_t)$ independent of θ. Then the gradient contains $-\mathrm{Cov}_{p_\theta}(P,\nabla_\theta N_\theta)$, the **only** route by which validity reaches θ. In E1 it is 28% of the gradient's norm. The paper's final line discards it.
  5. *Degeneracy.* Since $\log p_\theta=-E_\theta-\log Z_\theta$, $\mathcal{L}(\theta)=H(p_\theta)-\log Z_\theta$ (E2: both sides 1.176936). Adding a learnable constant $b$ to $E_\theta$ leaves $p_\theta$ unchanged and shifts $\mathcal{L}$ by $b$, so $\mathcal{L}\to-\infty$ (E2: $b=-50$ gives $\mathcal{L}=-48.82$). The objective never refers to verified data; minimising it rewards uniformly low energy and low entropy.
- **Literature:** the positive-minus-negative gradient is the MLE gradient $\nabla J$ of E-21 (Hinton 2002; Song & Kingma, arXiv:2101.03288 [verified]). Script E3 confirms $\nabla J=\mathbb{E}_q[\nabla E]-\mathbb{E}_{p}[\nabla E]$ to 3.2e-10.
- **Correction (paste-ready replacement for §6.3):**
  > **Objective.** Let $q$ be the distribution of checker-accepted derivations. We minimise the negative log-likelihood $J(\theta)=\mathbb{E}_{S\sim q}[E_\theta(S)]+\log Z_\theta$. Its gradient is
  > $$\nabla_\theta J=\mathbb{E}_{S^+\sim q}[\nabla_\theta E_\theta(S^+)]-\mathbb{E}_{S^-\sim p_\theta}[\nabla_\theta E_\theta(S^-)],$$
  > which follows from $\nabla_\theta\log Z_\theta=-\mathbb{E}_{p_\theta}[\nabla_\theta E_\theta]$. Learning lowers the energy of verified derivations and raises the energy of the model's own current samples; at a stationary point the two expectations agree. (For contrast, $\nabla_\theta\mathbb{E}_{p_\theta}[E_\theta]=\mathbb{E}_{p_\theta}[\nabla E]-\mathrm{Cov}_{p_\theta}(E,\nabla E)$; that objective is unbounded below and is not used.)

### E-34 · §6.4, p. 19 — positives, negatives and the "Langevin" step
- **Original:** "Positive samples $S^+$: Generated by the model and validated as low-energy through: $v_t=1\iff$ step is symbolically correct. Negative samples $S^-$: Generated via: 1. random perturbation of steps, 2. theorem-mismatch injections, 3. SMT-induced contradictions, 4. Langevin updates: $S^-=S+\epsilon\nabla_S E_\theta(S)$. Thus training performs symbolic contrastive learning: $E_\theta(S^+)<E_\theta(S^-)$."
- **Category:** math error. **Severity:** weakens.
- **Verification [verified; script E6]:**
  1. $v_t=1$ establishes validity, not low energy; low energy is what training is supposed to produce.
  2. $S+\epsilon\nabla_S E$ is a noise-free gradient *ascent* step. Langevin dynamics is $S\leftarrow S-\epsilon\nabla_S E+\sqrt{2\epsilon}\,\xi$, $\xi\sim\mathcal{N}(0,I)$. The paper's step raises energy (E6: 2.31 → 8.69) and samples nothing; Alg. 1 and §6.7 use the opposite sign (E-37, E-53). $\nabla_S$ also needs a continuous relaxation of discrete $S$, never given.
  3. Sources 1–3 are not samples from $p_\theta$. They are legitimate in a *discriminative* loss ($\ell_{\mathrm{pair}}$, $\ell_{\mathrm{NCE}}$ of E-21) but give a biased gradient if substituted for the model expectation of $\nabla J$. They must also be **checked**: a random perturbation of a valid step can still be valid.
  4. "$E_\theta(S^+)<E_\theta(S^-)$" is a training target, not a consequence.
- **Literature:** EMS shows checked/perturbed negatives matter: without its InfoNCE term it solves 0/100 3-SAT formulas (arXiv:2612.07853; figure per survey §1.3 [inferred from survey]). Du & Mordatch use noisy Langevin with a replay buffer for model negatives (arXiv:1903.08689 [verified]).
- **Correction:** "Positives are derivations the checker accepts. Negatives come from two sources used in different losses: (a) checker-*rejected* corruptions of positives (step perturbation, mismatched lemma, injected contradiction), used in $\ell_{\mathrm{pair}}$/$\ell_{\mathrm{NCE}}$; (b) model samples obtained by $K$ steps of Langevin dynamics $z\leftarrow z-\epsilon\nabla_z E_\theta(z)+\sqrt{2\epsilon}\,\xi$ in a relaxed space and then decoded, used as the negative phase of $\nabla J$ regardless of their validity."

### E-35 · §6.5, p. 19 — verifier-constrained gradient field
- **Original:** "$\nabla_\theta E_\theta=\sum_t\nabla_\theta g_\theta(h_t,s_t)+\lambda^\top\nabla_\theta\tilde f_t+\gamma\nabla_\theta R_\theta(S)$. Key effect. Unlike standard RLHF where gradients depend on noisy reward-model estimates, here gradients encode: formally verified correctness constraints. This makes optimization: more stable, logically grounded, immune to reward hacking, inherently self-correcting."
- **Category:** math error. **Severity:** invalidates a claim.
- **Verification [verified]:** $\nabla_\theta\tilde f_t$ is non-zero only for the feedback encoder's own weights (E-07; script E5); "more stable" and "self-correcting" have no supporting argument; "immune to reward hacking" is refuted in E-15.
- **Correction:** delete the "Key effect" paragraph and replace with: "The verifier term contributes gradients only to the feedback encoder. Verified correctness reaches the energy network through the choice of positives and negatives (E-21), not through this gradient."

### E-36 · §6.6, p. 20 and Appendix A.2, p. 33 — the PDE has the wrong sign and is ill-posed
- **Original:** "$\frac{dS}{dt}=-\nabla_S E_\theta(S)$ … $\frac{dS}{dt}=-\nabla_S g_\theta-\lambda^\top\nabla_S\tilde f-\gamma\nabla_S R_\theta$. The PDE form of this evolution resembles: $\frac{\partial S}{\partial t}=-(\nabla g+\Lambda\cdot J_f+\gamma\Delta S)$ … reasoning smoothness diffusion from $\Delta S$" (§6.6); "This resembles a reaction–diffusion system … $\gamma\Delta S$ is a smoothing diffusion" (A.2). "Reasoning trajectories follow a symbolic-physics-like flow".
- **Category:** math error. **Severity:** invalidates a claim (the PDE interpretation).
- **Verification [verified; script E7]:**
  1. $R_\theta$ is defined on hidden states $h_t$ (§3.4), not on $S$. The only reading that yields a Laplacian is $R=\tfrac12\sum_t\|s_t-s_{t-1}\|^2$ on a relaxed embedding of the steps, for which $\partial R/\partial s_t=-(s_{t+1}-2s_t+s_{t-1})=-(\Delta S)_t$ (E7: relative error 8.6e-10). Then $-\gamma\nabla_S R=+\gamma\Delta S$: the forward heat equation.
  2. The paper's $-\gamma\Delta S$ is the **backward** heat equation, ill-posed: with the step-axis Laplacian's eigenvalues in $[-4,0]$ (E7: $[-3.996,\,0]$), the highest-frequency mode grows like $e^{4\gamma t}$. E7: after the same 300 explicit steps the corrected flow stays bounded (max deviation 0.38) while the paper's reaches 3.6e+43.
  3. $J_f=0$ almost everywhere because the verifier is piecewise constant (E-07), so the "symbolic forcing" vanishes; $\Lambda$ is never defined.
  4. Even with the right sign, the equilibrium of the smoothing term is the constant sequence: a derivation that never moves.
  5. $t$ is both flow time and step index.
- **Correction (§6.6 and A.2):** "On a continuous relaxation $z_{1:T}$ of the steps, energy descent $\frac{dz}{d\tau}=-\nabla_z E_\theta(z)$ with $R=\frac12\sum_t\|z_t-z_{t-1}\|^2$ gives $\frac{\partial z}{\partial\tau}=-\nabla_z g_\theta+\gamma\,\Delta_t z$, a gradient flow with forward diffusion along the step axis. The verifier does not enter this flow; it checks the decoded endpoint." Delete "symbolic-physics-like flow" and "reaction–diffusion".

### E-37 · §6.7, pp. 20–21 — "diffusion" update is Langevin dynamics; the paper's own update cannot sample
- **Original:** "Diffusion uses: $x_{t+1}=x_t+\epsilon f_\theta(x_t)+\sqrt{2\epsilon}\,z_t$. Our system uses symbolic flows: $s_{t+1}=s_t-\epsilon\nabla_s E_\theta(s)$. No noise, no denoising, just correctness-based refinement." Also "Transformers do not enforce: logical validity or global coherence."
- **Category:** math error (and internal inconsistency with §3.5/§4.5). **Severity:** weakens.
- **Verification [verified, by derivation]:** with $f_\theta=-\nabla E_\theta$ (or a learned score) the displayed update is the unadjusted Langevin algorithm, the standard EBM *sampler*; a diffusion model's reverse process is time-conditioned. Removing the noise turns a sampler into an optimiser: noise-free descent converges to local minima and does not draw from $p_\theta$, contradicting §4.5 ("sample from $p_\theta$") and §3.5 ("Langevin perturbation"). Nothing in the SLE "enforces" validity either; the checker filters.
- **Literature:** noise-free descent is a legitimate *inference* procedure: EqM samples "by gradient descent on the learned landscape with adjustable step sizes" (Wang & Du, arXiv:2510.02300 [verified abstract]); EBT predicts by energy minimisation and adds Langevin noise during *training* as a landscape regulariser (arXiv:2507.02092; ablation per survey §1.1 [inferred from survey]).
- **Correction:** "Langevin dynamics, $x_{t+1}=x_t-\epsilon\nabla E_\theta(x_t)+\sqrt{2\epsilon}\,z_t$, samples $p_\theta$; we use it for negatives during training. At inference we drop the noise and run energy descent to a local minimum from several starts, then decode and check, as in EBT and EqM." Delete "Transformers do not enforce…".

### E-38 · §6.8, p. 21 — stability claims and convergence condition
- **Original:** "Because symbolic penalties are discrete but embedded into differentiable form, the system benefits from: 1. piecewise-smooth energy surfaces, 2. verifier-induced convex regions, 3. coherence stabilizers. The system converges when: $\nabla_\theta E_\theta(S^+)\to0$, $E_\theta(S^+)\ll E_\theta(S^-)$."
- **Category:** math error. **Severity:** invalidates a claim.
- **Verification [verified; script E3]:** a θ-independent, piecewise-constant penalty has zero Hessian wherever it is differentiable, so it cannot create convex regions; a transformer energy is non-convex. The stationarity condition of the corrected objective $J$ is the moment-matching condition $\mathbb{E}_q[\nabla_\theta E]=\mathbb{E}_{p_\theta}[\nabla_\theta E]$, not $\nabla_\theta E(S^+)\to0$. E3: after gradient descent on $J$ to $\|\nabla J\|=3.7\text{e-}9$, the mean $\|\nabla_\theta E(S^+)\|$ over positives is still 1.86. "$E(S^+)\ll E(S^-)$" is scale-dependent (multiplying $E$ by 10 multiplies the gap by 10 without changing $p_\theta$'s ranking).
- **Correction:** "Training is at a stationary point when $\mathbb{E}_{q}[\nabla_\theta E_\theta]=\mathbb{E}_{p_\theta}[\nabla_\theta E_\theta]$. We do not have a convergence guarantee; we monitor held-out ranking accuracy (AUROC of $-E_\theta$ for accepted vs rejected derivations) and the energy scale."

### E-39 · §6.9, p. 21 — "primary reason the system outperforms"
- **Original:** "This objective is the primary reason the system outperforms: transformers, diffusion models, GANs, and continuous autoregressive LLMs on symbolic reasoning tasks."
- **Category:** unsupported claim. **Severity:** invalidates a claim.
- **Verification [verified]:** no experiment isolates the objective (the §7.8 "No Energy Contrast" ablation has no provenance, E-49) and no diffusion, GAN or continuous model is evaluated anywhere.
- **Correction:** "We hypothesise that this objective improves step validity over likelihood training; §7 specifies the ablation that would test it."

---

## §7 Experiments and Evaluation (pp. 22–26), Table 3 (p. 37)

### E-40 · §7 as a whole (and §6.9, §7.10 p. 26, §8 intro p. 26, §8.2 p. 27, §9 p. 31) — a "plan" reported as results
- **Original:** "present an experimental plan to benchmark on mathematical and physics derivation tasks" (Abstract); "We provide a concrete experimental plan, ablation strategy, and evaluation suite" (Contributions); "Section 7 outlines a prioritized benchmarking protocol and an ablation suite designed to validate the core hypotheses" (§1); "We will release: training logs, SMKS evolution snapshots, symbolic verifier traces, configuration YAML files" (App. E). Versus: "Ananta significantly outperforms all autoregressive baselines" (§7.5); "This establishes a new state-of-the-art for scientifically grounded LLMs" (§7.10); "While experimental results indicate clear advantages" (§8); "Despite strong performance" (§8.2); "Empirically, the architecture surpasses leading LLMs—including GPT-4o, DeepSeek-R1, and o3-mini" (§9).
- **Category:** internal inconsistency (and unsupported claim). **Severity:** invalidates a claim (every empirical claim in §7–§9).
- **Verification [verified]:** the paper gives no model size, base model, training data, number of steps, prompts, decoding settings, language ℒ, verifier implementation, seeds, sample sizes or uncertainty for any number. Appendix D ("Extended Benchmark Tables") is empty. In this repository, no SLE code exists on the working branch (`src/sleb/` absent; no source file under `src/` mentions an energy model), and the digest's history search found none before it [digest §f; not re-run here]. The README rewrite of commit `c586bd7` states that the energy engine is not implemented [digest §f].
- **Correction:** retitle §7 "Evaluation Protocol (planned)"; delete Tables 1–3, §7.5–§7.8 numbers, §7.10, and the empirical sentences of §8 and §9; replace with the protocol in E-42 to E-49 and the statement: "No component of the SLE has been trained; the numbers in earlier drafts were placeholders and are withdrawn."

### E-41 · §7.1, p. 22 and §10 — public benchmarks misdescribed or miscited
- **Original:** "MiniF2F — Olympiad-level problems in Lean/Mizar formal languages"; "DeepMind MATH — 12k step-based competition problems"; "GSM8K — elementary multi-step reasoning" (ref. arXiv:2109.01652); "LLM-SRBench — symbolic regression under equation transformations" (ref. Liu et al., arXiv:2502.04618); "HypoGen — hypothesis generation grounded in scientific entities" (ref. Luo, Hope, Horvitz, …, arXiv:2504.12976); "TruthHypo — evaluates truthfulness and hallucination rate" (ref. Wang, Cheng, Peng, Gao, Poon, arXiv:2505.14599).
- **Category:** citation error. **Severity:** cosmetic.
- **Verification [verified, arXiv abstracts]:**
  - miniF2F (arXiv:2109.00110) "targets Metamath, Lean, Isabelle (partially) and HOL Light (partially)", 488 statements. Not Mizar.
  - MATH is Hendrycks et al., arXiv:2103.03874: "12,500 challenging competition mathematics problems", not DeepMind. DeepMind's dataset is Saxton et al., *Analysing Mathematical Reasoning Abilities of Neural Models*, arXiv:1904.01557.
  - arXiv:2109.01652 is FLAN (*Finetuned Language Models Are Zero-Shot Learners*). GSM8K is Cobbe et al., arXiv:2110.14168.
  - arXiv:2502.04618 is *Robust Quantum Control for Bragg Pulse Design in Atom Interferometry*. LLM-SRBench is Shojaee et al., arXiv:2504.10415, "scientific equation discovery" with two categories, LSR-Transform and LSR-Synth.
  - arXiv:2504.12976 is O'Neill et al., *Sparks of Science: Hypothesis Generation Using Structured Paper Data*, which introduces HypoGen (~5,500 problem–hypothesis pairs from computer-science venues).
  - arXiv:2505.14599 is Xiong et al., *Toward Reliable Scientific Hypothesis Generation: Evaluating Truthfulness and Hallucination in Large Language Models*, which introduces TruthHypo and KnowHD.
- **Correction:** use the verified titles, authors and IDs above; "MiniF2F — 488 Olympiad-level statements formalised in Metamath, Lean, Isabelle and HOL Light"; "MATH [Hendrycks et al., 2021] — 12,500 competition problems with worked solutions".

### E-42 · §7.1 pp. 22–23 and §8.2(5) p. 28 — the paper's own benchmarks are undefined
- **Original:** "MiniF2F-Ext — a new extended version with multi-lemma dependencies"; "MATH-LongChain — long-chain (20–50 step) symbolic derivations"; "Physics-DerivBench (ours) — derive 250 physics laws from principles"; "SciChain-50 (ours) — 50 multi-step chains"; "RLS-SelfImprove-100 (ours) — 100 tasks repeated across recursive cycles"; "We introduced new ones (SciChain-50, Physics-DerivBench)" (§8.2(5)).
- **Category:** missing definition. **Severity:** weakens.
- **Verification [verified]:** none has items, construction procedure, formal language, answer key, split or release. MATH-LongChain is not attributed to anyone and is not a public benchmark this review could find [inferred]. SciChain-50's requirements differ between §7.1 (four items) and §7.7 (five items, adding "generating hypotheses"). "Introduced" in §8.2(5) is therefore inaccurate.
- **Correction:** "We plan to construct …" for each, with a datasheet (source, size, formal language, checker, split, contamination check) before any result is reported.

### E-43 · §7.2, p. 23 — metrics are gameable, scale-dependent or undefined
- **Original:** "$SV=\#\text{valid steps}/\#\text{total steps}$"; "$DC=\#\text{ground-truth steps reproduced}/\#\text{ground-truth steps}$"; "Logical Consistency Score (LCS). Based on verifier-checked semantic entailment"; "$EG=\mathbb{E}[E_\theta(S^-)]-\mathbb{E}[E_\theta(S^+)]$"; "$SLG(k)=SV(k)-SV(k-1)$"; "$STR=1-\text{hallucination rate}$"; "AFA. Fraction of natural language statements correctly translated into formal logic."
- **Category:** missing definition (LCS, STR's hallucination rate, AFA's "correctly") and math error (SV, EG). **Severity:** weakens.
- **Verification [verified; script E9]:** SV rises toward 1 by padding: 3 valid of 10 steps gives 0.30; adding 10, 100, 1000 trivially valid steps gives 0.65, 0.94, 0.99. DC penalises valid alternative derivations. EG is defined with Ananta's own $E_\theta$, so it changes with any rescaling of the energy (×10 scales EG from 0.47 to 4.7 with no change in ranking) and is undefined for models without an energy (E-44). SLG uses $k$, already the CD step count. "Correctly translated" needs a faithfulness criterion.
- **Literature:** formal-proving work reports pass@$k$ or solve rate at a stated sample budget (e.g. miniF2F baselines, arXiv:2109.00110 [verified]); the self-learning survey recommends solve rate against checker-call budget out to large budgets [inferred from survey §0].
- **Correction:** "Primary metric: fraction of problems with a checker-accepted complete derivation within a budget of $B$ checker calls, reported as a curve over $B$ with 95% bootstrap intervals over problems and ≥3 seeds. Step validity is reported only over non-trivial steps (steps whose normal form differs from the previous state). Energy quality is reported as AUROC of $-E_\theta$ for accepted vs rejected derivations on held-out problems, which is scale-invariant. AFA is the fraction of statements whose formalisation agrees with the source on all held-out test instances and passes back-translation review."

### E-44 · Table 1, p. 24 — values that cannot exist
- **Original:** Table 1 reports SV, DC, LCS, STR, AFA and EG for GPT-4o, DeepSeek-R1, o3-mini and Llama-3.1-70B (EG 0.13, 0.18, 0.19, 0.10).
- **Category:** internal inconsistency. **Severity:** invalidates a claim (the EG column and the "Energy Gap is more than 2× larger than o3-mini" observation).
- **Verification [verified]:** EG is defined only through $E_\theta$ of the SLE (§7.2), which the baselines do not have. SV and LCS require the checker to read each baseline step in ℒ; the baselines emit natural language, and no autoformalisation protocol for their outputs is given. The §7.5 ratios are arithmetically consistent with the table (0.47/0.19 = 2.47; 0.68/0.28 = 2.43, script E9), but that does not make the inputs meaningful. The table also does not say which benchmark(s) it averages.
- **Correction:** delete Table 1. If baselines are kept, specify: "Baseline outputs are autoformalised by [method], and the step checker is applied to the result; steps that fail to formalise count as invalid and are reported separately."

### E-45 · §7.3 p. 24 and Appendix E p. 37 — setup is incomplete and inconsistent with the verifier cost
- **Original:** "2× NVIDIA H100 (80GB), BF16 precision, batch size 48, contrastive divergence steps $k=5$, symbolic verifier set to 50–150ms per step" (§7.3); "48–64 batch size … checkpointing every 200 steps, warmup 1k steps for energy stability" (App. E); "50−150 ms per step … Scaling beyond $T>200$ steps becomes challenging" (§8.2(1)).
- **Category:** missing definition and internal inconsistency. **Severity:** weakens.
- **Verification [verified; script E10]:** no values are given for $\alpha,\beta,\gamma,\lambda,\epsilon,\eta,d,T$, model size, data, or number of updates. Batch size is 48 in §7.3 and "48–64" in App. E. Verifier latency is a property of the backend, not a setting ("set to"). Taking the paper's own numbers, Alg. 1 checks the trace at $k+1=6$ chain points per sample: per update that is $48\times6\times T$ step checks, i.e. 4.8–14.4 min of serial checker time at $T=20$, 12–36 min at $T=50$, and 48–144 min at $T=200$. Nothing describes the parallel checker pool such a run would need.
- **Correction:** report all hyperparameters, model size and data; state the checker's measured latency distribution and the number of parallel checker workers; fix batch size to one value.

### E-46 · §7.4, p. 24 — baselines unidentified, misdated, or missing from every table
- **Original:** "GPT-4o, DeepSeek-R1, OpenAI o3-mini / o3, Gemini 2.0 Pro, Llama-3.1-70B, Euler-Prover (DeepMind, 2024), BFS-Prover-V2 (2024). These represent SOTA in mathematical and scientific reasoning."
- **Category:** citation error. **Severity:** cosmetic.
- **Verification [verified]:** an arXiv metadata search (all fields) for "Euler-Prover" returns no results, and this review could not identify such a DeepMind system. BFS-Prover-V2 is arXiv:2509.06493 (8 Sep 2025), not 2024; BFS-Prover (V1) is arXiv:2502.03438 (2025). Gemini 2.0 Pro, o3, Euler-Prover and BFS-Prover-V2 appear in no table except BFS-Prover-V2 in Table 2 (E-47). No baseline has a reference entry.
- **Correction:** list only baselines that are actually run, each with a reference and version/date; for Lean proving use open provers with published checkpoints (e.g. DeepSeek-Prover-V2, arXiv:2504.21801; Kimina-Prover Preview, arXiv:2504.11354 [both verified titles]).

### E-47 · Table 2, p. 25 — symbolic regression numbers above the published best, metric unnamed
- **Original:** "Table 2: Symbolic Regression Performance (LLM-SRBench)": GPT-4o 0.38/0.21, DeepSeek-R1 0.42/0.25, BFS-Prover-V2 0.51/0.29, Ananta-SLE 0.71/0.47 (LSR-Transform/LSR-Synth).
- **Category:** unsupported claim. **Severity:** invalidates a claim.
- **Verification [verified]:** no metric is named. LLM-SRBench's abstract reports that "the best-performing system so far achieves only 31.5% symbolic accuracy" (arXiv:2504.10415). If the column is symbolic accuracy, the table's GPT-4o value on LSR-Transform (0.38) already exceeds the published best without explanation. BFS-Prover-V2 is a Lean tactic-level prover (arXiv:2509.06493); the paper does not say how it was run on equation discovery from data. No provenance is given.
- **Correction:** delete Table 2. Equation discovery is outside the current scope; reintroduce only with the benchmark's own metrics (symbolic accuracy, NMSE, OOD NMSE) and its published baselines.

### E-48 · §7.7, p. 25 — "46/50 chains"
- **Original:** "On SciChain-50: Ananta-SLE completes 46/50 chains vs o3: 28/50, DeepSeek-R1: 31/50. These chains require: reading a scientific abstract, autoformalizing statements into logic, performing symbolic derivations, generating hypotheses, verifying them with RLS."
- **Category:** unsupported claim (and internal inconsistency: "o3" here, "o3-mini" in Table 1; requirement lists differ from §7.1). **Severity:** invalidates a claim.
- **Verification [verified]:** SciChain-50 has no released items, no definition of "completes", no protocol for how baselines access RLS, and success includes "verifying them with RLS", the system's own checker. No variance or sample size beyond 50 is given. The string "46/50" occurs nowhere else in the paper.
- **Correction:** delete. Reframe as hypothesis H4 (see "Claims that must be withdrawn").

### E-49 · §7.8 p. 25 vs Table 3 p. 37 — ablation text contradicts the ablation table
- **Original:** "Effect of removing the verifier. SV = 0.83 → 0.51. Effect of removing symbolic memory growth. DC = 0.79 → 0.58. Effect of removing coherence penalty. LCS = 0.91 → 0.67. Removing contrastive divergence. EG = 0.47 → 0.12. Each component is essential for optimal performance." Table 3 rows: Full, No Verifier, No SMKS Growth, No Energy Contrast.
- **Category:** internal inconsistency. **Severity:** invalidates a claim.
- **Verification [verified; script E9]:** SV 0.51 and DC 0.58 match Table 3. Table 3 has **no** coherence-ablation row and no row with LCS 0.67. The "No Energy Contrast" row has EG **0.14**, not 0.12; 0.12 is the "No Verifier" row's EG. "Removing the verifier" is also ill-defined for an energy whose inputs include $F$ (E-18), and EG is undefined without the energy (E-43).
- **Correction:** delete both. Planned ablations (protocol only): no checker labels (train on proposer samples only), no library growth, no contrastive term (likelihood only), no coherence term; matched compute; ≥3 seeds; held-out problem families.

### E-50 · §7.9, p. 26 — qualitative examples
- **Original:** "The system can derive: $F=ma$ from: momentum definition, limit of finite differences, Newton's axioms. With fully verified steps and symbolic trace." "Ananta proposes: 'Increasing cross-link density in polymer X reduces thermal drift by weakening mode-3 coupling.' Then verifies consistency with: polymer chemistry literature, mechanical energy equations, known drift models."
- **Category:** math error (F = ma) and unsupported claim (both). **Severity:** weakens.
- **Verification [verified, by derivation]:** $F=ma$ *is* Newton's second law for constant mass, so deriving it "from Newton's axioms" is circular. From the momentum definition $p=mv$ and $F=\frac{dp}{dt}$ one gets $F=m\frac{dv}{dt}+v\frac{dm}{dt}$, which equals $ma$ only under the additional premise $\frac{dm}{dt}=0$; the trace would have to state it. No trace is shown. "Polymer X" is a placeholder, and "consistency with polymer chemistry literature" is not something a step checker over a formal language can decide.
- **Correction:** replace with an actual checked trace (premises listed, including $\dot m=0$), or delete. Delete the polymer example or label it "illustrative, not produced by the system".

---

## §8 Discussion, §9 Conclusion (pp. 26–31)

### E-51 · §8.1 p. 27, §8.3 p. 29, §8.5 p. 30, §9 p. 31, App. F p. 37 — overclaims in the discussion
- **Original:** "This drastically reduces hallucination and improves scientific interpretability" (§8.1); "This reduces hallucination risk across scientific domains, from physics to biology" (§8.3); "This work lays the foundation for: autonomous AI scientists with provably correct reasoning" (§8.5); "Theoretical analysis reveals that the system combines the strengths of energy-based models, formal logic, and differentiable learning into a unified computational framework" (§9); "it charts the first concrete path toward a trustworthy AI scientist" (App. F).
- **Category:** unsupported claim. **Severity:** weakens.
- **Verification [verified]:** no hallucination measurement exists; "provably correct" holds only for steps the checker accepts in a formal language, not for "reasoning" in general or for informal science; the "theoretical analysis" is the §6 material corrected in E-32–E-39; "first" is contradicted by E-10's prior systems. The §8.2 limitations and §8.4 future directions are reasonable and should stay; §8.2(3)'s "may … diverge" is in fact guaranteed for the paper's PDE sign (E-36).
- **Correction:** "Steps accepted by the checker are correct relative to the stated axioms; this is the sense in which outputs are verifiable. Whether training on such labels reduces errors in unchecked settings is an open question." Delete "first" and "drastically".

---

## §10 References (pp. 31–32)

### E-52 · Reference list — audit of all 17 entries
- **Category:** citation error. **Severity:** cosmetic individually; together they weaken the related-work section.
- **Verification [verified, each arXiv abstract page opened 2026-12-22]:**

| # | As cited | ID given | What the ID is | Correct source |
|---|---|---|---|---|
| 1 | LeCun et al., tutorial on energy-based learning, 2006 | — | — | matches the known chapter [inferred; not opened] |
| 2 | Xie, Du, Wu, LeCun, *Energy-Based Transformers*, 2024 | 2403.01032 | quantum-device radiation paper | Gladstone et al., arXiv:2507.02092 (E-09) |
| 3 | Azerbayev, Piotrowski, Tworkowski, … *ProofNet: A benchmark for autoformalization…* | 2302.12433 | ProofNet, by Azerbayev, Piotrowski, Schoelkopf, Ayers, Radev, Avigad | ID right; title and authors wrong |
| 4 | Zheng, P., Li, … *miniF2F: … formal-to-formal verification benchmark* | 2109.05543 | eigenvalue-optimisation paper | Zheng, Han, Polu, arXiv:2109.00110 |
| 5 | Jiang et al., *Verifier-enhanced neural theorem proving*, 2022 | 2205.10324 | office electricity-saving paper | not identified; remove |
| 6 | Li, Chen, Zhang, *SEC*, 2025 | 2505.14970 | SEC, by Chen, Lu, Kim, Zhang, Tang, … | ID right; authors wrong |
| 7 | Li et al., *EvoCurr*, 2024 | 2402.10237 | heat-transfer paper | EvoCurr, arXiv:2508.09586 (2025) |
| 8 | Luo et al., *SEAL: … Minimal Supervision*, 2024 | 2404.09827 | triple-Higgs paper | Zweiger et al., *Self-Adapting Language Models*, arXiv:2506.10943 |
| 9 | Yu et al., *Crescent*, 2024 | 2406.10183 | helioseismology paper | not identified; remove |
| 10 | Wei et al., CoT, NeurIPS 2022 | — | — | arXiv:2201.11903 (correct; cite it in §1, E-04) |
| 11 | Ouyang et al., 2022 | 2203.02155 | correct | — |
| 12 | Hendrycks et al., MATH, NeurIPS 2021 | — | — | arXiv:2103.03874 (correct) |
| 13 | Cobbe et al., GSM8K, 2021 | 2109.01652 | FLAN | arXiv:2110.14168 |
| 14 | Liu et al., *LLM-SRBench*, 2025 | 2502.04618 | atom-interferometry paper | Shojaee et al., arXiv:2504.10415 |
| 15 | Luo, Hope, Horvitz, … *HypoGen*, 2025 | 2504.12976 | *Sparks of Science* (O'Neill et al.), which introduces HypoGen | ID right; title and authors wrong |
| 16 | Wang, Cheng, Peng, Gao, Poon, *TruthHypo*, 2025 | 2505.14599 | Xiong et al., which introduces TruthHypo | ID right; title and authors wrong |
| 17 | Li, Choi, Choi, Sutton, *Structured Reasoning with LLMs*, 2022 | 2201.11903 | Wei et al., CoT (duplicate of #10) | not identified; remove |

  Summary: 7 IDs resolve to unrelated non-ML papers (#2, 4, 5, 7, 8, 9, 14); 2 resolve to a different ML paper (#13, #17); 4 have the right ID but wrong title or authors (#3, 6, 15, 16); 3 are correct (#10, 11, 12); 1 not checked (#1). Works named in the text with no entry: Bubeck et al. 2023, DeepSeek-R1, SynPO, OPRO, o3, Gemini, Euler-Prover, BFS-Prover-V2. Works cited in the list but never in the text: #10, 12, 13, 14, 15, 16, 17.
- **Correction:** regenerate the bibliography from arXiv/DOI metadata (BibTeX exported from the abstract pages) and add the works this errata relies on: Hinton 2002 (DOI 10.1162/089976602760128018); Song & Kingma 2021 (arXiv:2101.03288); Du & Mordatch 2019 (arXiv:1903.08689); Deng et al. 2020 (arXiv:2004.11714); Wang & Du 2025, EqM (arXiv:2510.02300); Rodriguez et al. 2026, EMS (arXiv:2612.07853); Lightman et al. 2023 (arXiv:2305.20050); Polu & Sutskever 2020 (arXiv:2009.03393); DeepSeek-Prover-V1.5 (arXiv:2408.08152); AlphaProof (DOI 10.1038/s41586-025-09833-y); Skalse et al. 2022 (arXiv:2209.13085).

---

## Appendices A–F (pp. 33–37)

Appendix A.1's chain rule is **correct** (script E8, relative error 4.5e-10); its closing sentence is covered by E-20. A.2 is covered by E-36.

### E-53 · Appendix B, Algorithm 1, p. 34 — labels by chain position; the "negative" is the low-energy end
- **Original:** "1: Input: Generator $\pi_\theta$, verifier $\mathcal{V}$, steps $k$. 2: Sample initial reasoning $S^{(0)}\sim\pi_\theta$. 3: for $i=1$ to $k$ do 4: $F^{(i)}=\mathcal{V}(S^{(i)})$. 5: Compute energy $E_\theta(S^{(i)},F^{(i)})$. 6: Perturb: $S^{(i+1)}=S^{(i)}-\epsilon\nabla_S E_\theta(S^{(i)})$. 7: end for 8: Return positive $S^+=S^{(0)}$, negative $S^-=S^{(k)}$."
- **Category:** math error. **Severity:** invalidates a claim (that Algorithm 1 implements verifier-guided contrastive divergence).
- **Verification [verified; script E6]:**
  1. Labels come from position alone: $F^{(i)}$ (line 4) and the energy (line 5) are never used, and neither label is checked. The "positive" is an *unverified* proposer sample.
  2. Line 6 is gradient descent, so for small $\epsilon$, $E(S^{(i+1)})\approx E(S^{(i)})-\epsilon\|\nabla E\|^2$: the returned negative is the **lowest**-energy point of the chain. E6: energies 27.67 → 1.34 → −2.59 → −4.19 → −5.21 → −5.99. This contradicts §3.5 ("$S^-$ are high-energy sequences") and §6.4's ascent step.
  3. The induced update $\theta\leftarrow\theta-\eta(\nabla_\theta E(S^{(0)})-\nabla_\theta E(S^{(k)}))$ makes the unverified sample a local minimum and undoes whatever the descent found, including a valid derivation.
  4. Off-by-one: $S^{(1)}$ is used at $i=1$ (line 4) before line 6 defines it; the last perturbation is computed and discarded. $\nabla_S$ on discrete $S$ needs a relaxation and decoder that are not given, so $\mathcal{V}(S^{(i)})$ for $i\ge1$ is undefined.
  5. Nuance: in classical CD-$k$, labelling the chain end as the negative phase is correct, *provided* $S^{(0)}$ is drawn from data (here: verified derivations) and the chain is a $p_\theta$-invariant kernel (noise or Metropolis–Hastings). Neither holds here.
- **Correction (paste-ready):**
  ```
  Algorithm 1  Checked contrastive update (corrected)
  Input: verified pool Q, energy E_θ, checker V, relax/decode maps, steps K, step size ε, negatives m
  1: S+ ← sample from Q                                   ▷ checker-accepted
  2: z ← relax(S+)                                         ▷ or relax(corrupt(S+))
  3: for i = 1..K: z ← z − ε ∇_z E_θ(z) + sqrt(2ε)·ξ,  ξ ~ N(0, I)   ▷ Langevin, p_θ-invariant as ε→0
  4: S~ ← decode(z)
  5: MLE/CD:     g ← ∇_θ E_θ(S+) − ∇_θ E_θ(S~)             ▷ S~ is a model sample, valid or not
     Checked contrastive: draw S−_1..m with V(S−_j) = reject  (from corruptions and S~);
                 g ← ∇_θ ℓ_NCE(S+, S−_1..m)                ▷ discard any S~ with V = unknown
  6: θ ← θ − η g
  ```

### E-54 · Appendix B, Algorithm 2, p. 34 — knowledge-base expansion is unspecified where it matters
- **Original:** "2: Identify reusable motifs and sub-proofs. 3: for each candidate lemma $L$ do 4: if $\mathcal{V}(L)=1$ then 5: Add $L$ to lemma set $\mathcal{L}$. 6: else 7: Discard or adjust $L$."
- **Category:** missing definition. **Severity:** weakens.
- **Verification [verified]:** "Identify reusable motifs" has no algorithm (no anti-unification, compression criterion or frequency threshold). $\mathcal{V}(L)=1$ applies a step check to a statement; admission needs a checked proof (E-12). "Adjust $L$" is undefined. There is no deduplication, dependency record, utility test, cap or invalidation, and the lemma variable $L$ collides with the lemma set $\mathcal{L}$ and the language.
- **Correction:** "2: Mine candidate lemmas by anti-unifying sub-derivations that occur in at least $n_{\min}$ accepted traces. 4: if a proof of $L$ is accepted by $\mathcal{V}$ and by an independent replay, and $L$ is not subsumed by an existing lemma, then 5: add $(L,\text{proof},\text{dependencies},\text{checker version})$. 9: After each round, remove lemmas whose measured reuse on held-out problems is below $u_{\min}$; cap $|\mathcal{L}m|\le M$."

### E-55 · Appendix C, pp. 35–36 — "figures" are title pages of other papers
- **Original:** "Figure 1: Architecture of the hybrid math-text tokenizer used in the broader system"; "Figure 2: Recursive Logic System: symbolic expansion and verification flow"; "Figure 3: Energy-Based Transformer (EBT) theoretical illustration from referenced literature."
- **Category:** internal inconsistency (and citation error for Fig. 3). **Severity:** weakens.
- **Verification [verified, extracted text]:** Fig. 1 is the title page and abstract of the author's HMTT paper (July 16, 2025), not an architecture diagram. Fig. 2 is the title page of "A Critical Analysis of the Proposed Recursive Logic Subsystem…" (September 13, 2025), whose abstract calls RLS "a hypothetical research proposal". Fig. 3 is the arXiv first page of Gladstone et al., arXiv:2507.02092v1, which contradicts the reference list's attribution of EBT to Xie, Du, Wu, LeCun (E-09) and reproduces another group's page as a figure.
- **Correction:** replace with real diagrams (or delete Appendix C) and cite the HMTT and RLS documents as references; remove the reproduced EBT page and cite it.

### E-56 · Appendices D and E, p. 37 — empty appendix; inconsistent and future-tense reproducibility notes
- **Original:** "D Extended Benchmark Tables" (no content); "48–64 batch size" (App. E) vs "batch size 48" (§7.3); "We will release: training logs, SMKS evolution snapshots, symbolic verifier traces, configuration YAML files."
- **Category:** internal inconsistency. **Severity:** cosmetic.
- **Verification [verified]:** Appendix D has a heading only. The release list is in the future tense, consistent with E-40 (nothing has been run).
- **Correction:** delete Appendix D; in Appendix E replace the release list with what exists today (the RLS v2 checker, its Lean replay and tests; see "What the corrected paper can honestly claim today").

---

## Claims that must be withdrawn or reframed as hypotheses

### Withdraw (delete from the corrected paper)

| # | Claim (location) | Why | Entry |
|---|---|---|---|
| W1 | **Every number in §7**: Table 1, Table 2, Table 3, the §7.5 observations, the §7.8 ablations, "fully verified steps" for F = ma (§7.9), "new state-of-the-art" (§7.10) | No run exists; no provenance; text and tables disagree; EG undefined for baselines; Table 2 exceeds the benchmark's published best with no metric named | E-40, E-44, E-47, E-49, E-50 |
| W2 | **"Ananta-SLE completes 46/50 chains vs o3: 28/50, DeepSeek-R1: 31/50"** (§7.7) | Benchmark undefined and unreleased; success judged by the system's own checker; no protocol, variance or release | E-42, E-48 |
| W3 | **"immune to reward hacking"**, "inherently self-correcting" (§6.5); "harder to game" (§1); "we mitigate reward hacking and collapse" (§2.4) | False for the paper's own learnable penalty (script E5); SV is gameable (E9); contradicted by formal results and Lean-loop evidence | E-15, E-35 |
| W4 | **"exact, stepwise, mathematically correct gradients"** (§8.1) and every "verification gradient / formal logic gradients / symbolic force field" phrase (§1.1, §3.3, §4.2, §4.7, §5.5–5.7, §6.5–6.8) | The verifier is piecewise constant; its term has zero gradient for the energy network (script E5); contradicted by §8.4(1) | E-07 |
| W5 | The §3.5 estimator and §6.3 derivation as written; "derive a stable update rule" / "we analyze stability properties"; §6.8's convex regions and convergence condition; the §6.6/A.2 PDE and "symbolic-physics-like flow" | Wrong sign, non-sequitur, degenerate objective, wrong stationarity condition, backward heat equation (scripts E1–E3, E7) | E-02, E-21, E-33, E-36, E-38 |
| W6 | "expand its axiom base via autoformalization" (§2.3); "$\mathcal{V}$ is itself updated" (§3.6, §4.4) | Unsound: one inconsistent axiom makes every step valid | E-12, E-23 |
| W7 | "The network does not predict the next token"; "Energy-based reasoning replaces token-logit prediction" (§3.7, §4.1); "SLE … not statistical" (§6.7) | The proposer is autoregressive (§3.1); the energy defines a probability distribution (§6.2) | E-16, E-24 |
| W8 | "This objective is the primary reason the system outperforms…" (§6.9); "Empirically, the architecture surpasses…" and "Theoretical analysis reveals…" (§9); "the first concrete path" (App. F); "fundamentally new" (§4.7, §5.6); "o3/DeepMind Alpha models … rely on prompting or external judges" (§5.6) | No experiment; prior systems train against formal checkers | E-10, E-39, E-51 |
| W9 | "We introduced new ones (SciChain-50, Physics-DerivBench)" (§8.2(5)); "We will release: training logs …" (App. E) | Nothing introduced or released | E-42, E-56 |
| W10 | The EBT description and every reference marked wrong in E-52 | Wrong IDs, titles, authors | E-09, E-52 |

### Reframe as hypotheses (each with the test that would falsify it)

Scale follows the project's current rule: small models trained locally until a model above 50M parameters is justified; the design doc's SLEB v0 gate is ≤30M parameters [verified, design doc §12]. All comparisons at matched checker-call and FLOP budgets, ≥3 seeds, held-out problem families, 95% bootstrap intervals.

| # | Hypothesis (replaces) | Falsified if |
|---|---|---|
| H1 | An energy trained with the checked contrastive loss of E-21 ranks proposer candidates better than the proposer's own log-probability. (replaces Table 1's EG) | AUROC of $-E_\theta$ for accepted vs rejected derivations on held-out families is not above that of $\log\pi_\phi$, CI including 0. |
| H2 | Proposer + energy ranking + checker solves more problems than expert iteration + exact output filter at the same checker-call budget. (replaces "outperforms", §6.9, §7.5) | The solve-rate-vs-budget curves' difference has a CI including 0 at every budget. |
| H3 | Step-level checker labels give a lower-variance or more sample-efficient signal than outcome-only labels. (replaces "dense, low-variance", Abstract) | Solve rate at matched budget and per-update gradient variance are not better than outcome-only expert iteration. |
| H4 | Admitting replayed lemmas to the library shortens later proofs and lowers checker cost. (replaces §5.4 "compounding effect" and the SMKS ablation) | Removal ablations show no reduction in proof length or checker calls on held-out problems, or reuse of admitted lemmas is ≈ 0 (as in the LEGO-Prover audit). |
| H5 | The loop improves over rounds without collapse. (replaces RLS-SelfImprove-100 and SciChain-50) | Held-out solve rate stops improving or falls while diversity monitors (certificate size, share of trivial steps, family coverage) degrade. |
| H6 | Energy descent in a relaxed space, then decode and check (EBT/EMS-style), beats resampling the proposer at equal compute. (replaces §6.6–§6.7) | No gain over best-of-N resampling at matched FLOPs and checker calls. |
| H7 | Exact checker labels reduce specification gaming relative to a learned reward model. (replaces "immune to reward hacking") | Habit statistics (trivial-step share, length inflation) grow as much as with a learned-reward baseline. |

---

## What the corrected paper can honestly claim today

State of this repository on branch `codex/rls-exact-checker`, 2026-12-22 (uncommitted working tree):

1. **An exact checker exists for one domain** [verified]: `src/rls/` (version string `ananta.rls.v2` in `src/rls/checker.py`) decides real polynomial nonnegativity claims from sum-of-squares/Gram-matrix evidence and typed recursive proof trees with exact rational arithmetic. Results carry a three-valued verdict (PROVED / REFUTED / UNKNOWN), a status (e.g. CHECKED, INCOMPLETE) and a rule code (e.g. `sos.exact_identity`, `gram.exact_identity`, `target.negative_at_point`). Gram evidence is decided PSD by exact symmetric elimination or refuted by a rational vector (`src/rls/gram.py`). This is the corrected §5.2 (E-28, E-29) for one decidable fragment.
2. **Independent replay in Lean exists** [verified, code]: `src/rls/lean.py` translates RLS proof trees into Lean 4 + Mathlib proofs (one `have` per node) and audits that only `propext`, `Classical.choice` and `Quot.sound` are used. Its test file `tests/test_rls_lean.py` (4 tests) was started in this review but was still building or checking Lean proofs after about 25 minutes and was stopped; **this review therefore does not confirm that the Lean replay passes today**. The claim the paper can make is that the replay path is implemented; whether it currently succeeds must be re-run before it is stated.
3. **A conservative library store exists** [verified, code]: `src/rls/ontology.py` is an append-only, content-addressed store with typed statuses (THEOREM, CONJECTURE, AXIOM, OBSERVATION, HEURISTIC, …) and a use policy under which only THEOREM records are positive labels and actions. This is the corrected §5.3/§5.4 rule of E-12 and E-23.
4. **Tests pass** [verified, run 2026-12-22]: `tests/test_rls.py`, `test_rls_gram.py`, `test_rls_proof.py`, `test_rls_ontology.py`, `test_domains_sos.py`: 78 passed, 59 subtests passed (307 s).
5. **The SLE/SLEB is not implemented** [verified]: there is no `src/sleb/`, no energy network, no contrastive trainer, no self-learning loop, and no stored experimental result (`experiments/sos_pilot/` holds scripts only; `experiments/rls_hard/` is empty). HMTT exists as a separate tokenizer package with no code path to RLS (no HMTT module references `rls`).

**Therefore the corrected paper is a design paper with one verified artifact.** It can claim: a specification of the proposer–checker–energy–library loop with corrected mathematics (E-16, E-21, E-22, E-33); an exact, three-valued checker for polynomial nonnegativity with an implemented Lean replay path (pass status to be re-confirmed); a soundness policy for library growth; and a pre-registered evaluation protocol (H1–H7). It cannot claim any learning result, any comparison with GPT-4o, o3 or DeepSeek-R1, any result on miniF2F, ProofNet, MATH, GSM8K, LLM-SRBench, HypoGen or TruthHypo, or any scientific-discovery capability.

**Paste-ready corrected abstract:**

> We describe a design for neuro-symbolic reasoning in which an autoregressive proposer generates derivations, an exact symbolic checker labels each derivation as proved, refuted or unknown, a learned sequence-level energy is trained on these labels to rank candidates before checking, and a lemma library grows only by checked and independently replayed proofs. We give the training objective in its maximum-likelihood and checked-contrastive forms, correct the treatment of the checker as a source of labels rather than gradients, and state a soundness policy for library growth. We implement the checker for real polynomial nonnegativity via exact sum-of-squares and Gram-matrix certificates and recursive proof trees, with replay into Lean 4 and Mathlib and an axiom audit. The learned components are not yet implemented; we pre-register seven hypotheses and a matched-budget evaluation protocol against expert iteration with an exact output filter.

---

## Counts

56 entries (E-01 to E-56). Each entry is counted once, under its first-listed category and its most severe severity; 14 entries also carry a secondary category (shown in the entry). The reference audit (E-52) is one entry covering 13 faulty reference-list items.

| Category | Invalidates a claim | Weakens | Cosmetic | Total |
|---|---:|---:|---:|---:|
| Math error | 9 | 6 | 1 | 16 |
| Internal inconsistency | 4 | 4 | 4 | 12 |
| Unsupported claim | 5 | 6 | 0 | 11 |
| Missing definition | 0 | 9 | 1 | 10 |
| Citation error | 0 | 1 | 6 | 7 |
| **Total** | **18** | **26** | **12** | **56** |

Entries that invalidate a claim: E-02, E-07, E-12, E-15, E-16, E-21, E-22, E-33, E-35, E-36, E-38, E-39, E-40, E-44, E-47, E-48, E-49, E-53.

Compared with the digest, this review adds or sharpens: the divergent partition function (E-32), the non-computability of a total 0/1 entailment check (E-29), the single-sample update lowering invalid energies below valid ones (E-22, script E4), the scale-dependence of EG (E-43), Table 2 exceeding LLM-SRBench's published best (E-47), the F = ma constant-mass premise (E-50), the verifier-cost arithmetic (E-45), the "Neural → Logic" unchecked admission (E-31), the EBT language models being autoregressive by the EBT paper's own text (E-09), EvoCurr's real ID and nature (E-14), and the 2025–26 literature on hacking and collapse under exact checkers (E-15).

---

## Appendix X: independent numeric checks

Script: `<scratch>/sleb/check_sleb_errata.py` (reproduced below because the scratchpad is temporary). Run with the repository interpreter: `.venv/bin/python -I check_sleb_errata.py`. It is independent of the digest's script (different energy family, seed `20261222`, 30 candidates and 7 parameters instead of 12 and 5). I also extracted and re-ran the digest's condensed appendix script; it reproduced the digest's printed values exactly (3.1e-10, 0.95, 0.61, 0.95, 3.5e-10; chain energies 17.591 → 0.22; flow deviations 1.103e-01 vs 4.085e+101).

```python
"""Independent numeric checks for the SLEB errata (docs/research/errata/sleb.md).

Written from scratch (different seed, energy family and sizes from the digest script) so the
two checks are independent. Each block prints a labelled result that the errata quotes.
"""
import numpy as np

rng = np.random.default_rng(20261222)
rel = lambda a, b: float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def fd(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x); e.flat[i] = h
        g.flat[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


# ---------------------------------------------------------------- E1: section 6.3 gradient
N, D = 30, 7
PHI = rng.normal(size=(N, D))
PSI = rng.normal(size=(N, D))
VALID = rng.random(N) < 0.35
PEN = 2.5 * (~VALID)                     # alpha (1 - v): constant in theta (D11)


def E(th):
    a, b = PHI @ th, PSI @ th
    return np.log1p(np.exp(a)) + 0.2 * b ** 2 + np.sin(a * b) + PEN


def gE(th):
    a, b = PHI @ th, PSI @ th
    sa = 1 / (1 + np.exp(-a))
    return (sa + np.cos(a * b) * b)[:, None] * PHI + (0.4 * b + np.cos(a * b) * a)[:, None] * PSI


def gibbs(th):
    e = E(th); w = np.exp(-(e - e.min())); return w / w.sum()


L = lambda th: gibbs(th) @ E(th)
th = rng.normal(size=D) * 0.5
p, e, g = gibbs(th), E(th), gE(th)
assert rel(gE(th), np.array([fd(lambda t: E(t)[i], th) for i in range(N)])) < 1e-6
true = fd(L, th)
cov = (p * (e - p @ e)) @ g
cand = {
    "E_p[gE] - Cov_p(E,gE)   (corrected)": p @ g - cov,
    "E_p[gE] + Cov_p(E,gE)   (paper line 1)": p @ g + cov,
    "E_S+[gE] - E_S-[gE], S+=valid, S-=invalid (paper line 3)":
        (p * VALID) @ g / (p * VALID).sum() - (p * ~VALID) @ g / (p * ~VALID).sum(),
    "E_p[gE] only (drop score term)": p @ g,
}
print("== E1  grad of L(theta)=E_p[E]  (N=30, D=7) ==")
for k, v in cand.items():
    print(f"  {k:60s} rel err {rel(v, true):.2e}")
# the verifier enters only via Cov_p(P, gN): split E = N + P
P = PEN; Nn = e - P
covP = (p * (P - p @ P)) @ g
print(f"  verifier-only term |Cov_p(P, grad E)| / |true grad| = {np.linalg.norm(covP)/np.linalg.norm(true):.2f}"
      " (P = alpha(1-v) reaches theta only through this term)")

# ---------------------------------------------------------------- E2: degeneracy of L
print("== E2  L = H(p) - log Z ; unbounded with an additive offset ==")
H = -(p @ np.log(p)); logZ = np.log(np.exp(-e).sum())
print(f"  L = {p @ e:.6f} ; H(p) - log Z = {H - logZ:.6f}")
for b in (0, -5, -50):
    print(f"  offset b={b:4d}: L = {gibbs(th) @ (E(th) + b):9.4f}")
# scale collapse: multiply energy by c -> p concentrates on argmin, which can be INVALID
e2 = E(th) - PEN  # neural part only
i_min = int(np.argmin(e2 + PEN))
print(f"  argmin of E at this theta is valid? {bool(VALID[i_min])}")

# ---------------------------------------------------------------- E3: correct CD / NLL
q = VALID / VALID.sum()
J = lambda t: q @ E(t) + np.log(np.exp(-E(t)).sum())
print("== E3  NLL J = E_q[E] + log Z ; grad = E_q[gE] - E_p[gE] ==")
print(f"  rel err {rel(q @ gE(th) - gibbs(th) @ gE(th), fd(J, th)):.2e}")
# optimise J; at the optimum E_q[gE]=E_p[gE] but grad E(S+) != 0 (contradicts D40)
t = th.copy()
for it in range(4000):
    t -= 0.05 * (q @ gE(t) - gibbs(t) @ gE(t))
gq = gE(t)[VALID]
print(f"  after GD: |grad J| = {np.linalg.norm(q @ gE(t) - gibbs(t) @ gE(t)):.2e} ;"
      f" mean |grad_theta E(S+)| = {np.linalg.norm(gq, axis=1).mean():.3f}  (D40 says -> 0)")
print(f"  model mass on valid set: before {gibbs(th)[VALID].sum():.3f}  after {gibbs(t)[VALID].sum():.3f}")

# pairwise logistic and InfoNCE gradients (paste-ready forms)
i_pos, i_neg = int(np.flatnonzero(VALID)[0]), int(np.flatnonzero(~VALID)[0])
pair = lambda t: np.log1p(np.exp(E(t)[i_pos] - E(t)[i_neg]))
s = 1 / (1 + np.exp(-(e[i_pos] - e[i_neg])))
print(f"  pairwise logistic grad rel err {rel(s * (g[i_pos] - g[i_neg]), fd(pair, th)):.2e}")
negs = np.flatnonzero(~VALID)[:5]
idx = np.r_[i_pos, negs]
nce = lambda t: E(t)[i_pos] + np.log(np.exp(-E(t)[idx]).sum())
w = np.exp(-e[idx]); w /= w.sum()
print(f"  InfoNCE grad rel err {rel(g[i_pos] - w @ g[idx], fd(nce, th)):.2e}")

# ---------------------------------------------------------------- E4: single-sample update D17
print("== E4  D17: theta <- theta - eta grad E(S,F), S ~ pi_theta (proposer), no negative phase ==")
def run_d17(pen_on, steps=300, seed=1):
    r = np.random.default_rng(seed); t = th.copy()
    for _ in range(steps):
        i = r.integers(N)                      # S ~ pi (here a fixed uniform proposer, as in 3.6)
        t -= 0.02 * gE(t)[i]                   # grad of alpha(1-v) wrt theta is 0, pen_on irrelevant
    return t
t_on, t_off = run_d17(True), run_d17(False)
neural = lambda t: E(t) - PEN
print(f"  theta with verifier penalty == theta without: {np.allclose(t_on, t_off)}")
print(f"  mean NEURAL energy of INVALID candidates: {neural(th)[~VALID].mean():.3f} -> {neural(t_on)[~VALID].mean():.3f}")
print(f"  mean NEURAL energy of VALID   candidates: {neural(th)[VALID].mean():.3f} -> {neural(t_on)[VALID].mean():.3f}")
print(f"  valid-minus-invalid neural gap: {neural(th)[VALID].mean()-neural(th)[~VALID].mean():.3f} -> "
      f"{neural(t_on)[VALID].mean()-neural(t_on)[~VALID].mean():.3f}")

# ---------------------------------------------------------------- E5: verifier term gradients
print("== E5  lambda^T psi(W_v v + W_c rho + W_e eta(e)) ==")
d = 4
Wv, lam = rng.normal(size=d), rng.normal(size=d)
gen = rng.normal(size=6)  # generator parameters (g_theta) -- the feedback term never touches them
def feedback_energy(gen_params, lam_, v):
    ft = np.tanh(Wv * v)            # psi(phi(v)); v is a verifier constant
    return lam_ @ ft
print(f"  d/d(generator params) of lambda^T f~ : {np.abs(fd(lambda x: feedback_energy(x, lam, 0.0), gen)).max():.1e}")
# learnable lambda under D17 descent on an INVALID sample (v=0 -> f~ = psi(W_e eta(e)) != 0)
We_eta = rng.normal(size=d)
lam_t = lam.copy(); pen = []
for _ in range(500):
    ft = np.tanh(We_eta)            # feedback embedding of an invalid step
    lam_t -= 0.05 * ft              # gradient of lambda^T f~ wrt lambda is f~
    pen.append(lam_t @ ft)
print(f"  learnable penalty on an invalid step: {pen[0]:.2f} -> {pen[-1]:.2f} (unbounded below)")

# ---------------------------------------------------------------- E6: Appendix B Algorithm 1
print("== E6  Algorithm 1: S^(i+1) = S^(i) - eps grad_S E ; returns S+=S0, S-=Sk ==")
A = rng.normal(size=(8, 8)); Hm = A @ A.T / 8 + 0.2 * np.eye(8); c = rng.normal(size=8)
Er = lambda x: 0.5 * x @ Hm @ x + c @ x
x = rng.normal(size=8) * 3; ch = [Er(x)]
for _ in range(5):
    x = x - 0.3 * (Hm @ x + c); ch.append(Er(x))
print("  energies along chain:", np.round(ch, 3), " E(S-) < E(S+):", ch[-1] < ch[0])
# section 6.4 variant S- = S + eps grad E (ascent): energy goes UP, but that is not Langevin
x = rng.normal(size=8); print(f"  section 6.4 ascent step: E {Er(x):.3f} -> {Er(x + 0.3*(Hm@x+c)):.3f}")

# ---------------------------------------------------------------- E7: PDE sign (section 6.6, A.2)
print("== E7  dS/dt = -gamma*Lap S (paper) vs +gamma*Lap S ==")
T = 50
Lap = -2 * np.eye(T) + np.eye(T, k=1) + np.eye(T, k=-1); Lap[0, 0] = Lap[-1, -1] = -1
mu = np.linalg.eigvalsh(Lap)
print(f"  Neumann Laplacian eigenvalues in [{mu.min():.3f}, {mu.max():.1e}]")
S0 = rng.normal(size=T)
R = lambda s: 0.5 * np.sum(np.diff(s) ** 2)
print(f"  grad R == -Lap S : rel err {rel(fd(R, S0), -Lap @ S0):.1e}")
for sgn, name in ((+1, "corrected +gLapS"), (-1, "paper     -gLapS")):
    s = S0.copy()
    for _ in range(300): s = s + 0.1 * sgn * (Lap @ s)
    print(f"  {name}: max|s - mean| after t=30: {np.abs(s - s.mean()).max():.3e}")
print(f"  paper's growth rate of fastest mode: exp({-mu.min():.2f} * gamma * t)")

# ---------------------------------------------------------------- E8: A.1 chain rule (cosine l)
print("== E8  Appendix A.1 chain rule for R = sum l(h_t, h_{t-1}), l = 1 - cos ==")
X = rng.normal(size=(6, 5)); Wd = rng.normal(size=(4, 5))
def Rfun(Wf):
    Wm = Wf.reshape(4, 5); Hh = np.tanh(X @ Wm.T)
    return sum(1 - Hh[t] @ Hh[t-1] / np.linalg.norm(Hh[t]) / np.linalg.norm(Hh[t-1]) for t in range(1, 6))
def Rgrad(Wf):
    Wm = Wf.reshape(4, 5); Z = X @ Wm.T; Hh = np.tanh(Z); G = np.zeros_like(Wm)
    def dcos(a, b):  # d(1-cos(a,b))/da
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return -(b / (na * nb) - (a @ b) * a / (na ** 3 * nb))
    for t in range(1, 6):
        for (i, j) in ((t, t - 1), (t - 1, t)):
            gh = dcos(Hh[i], Hh[j]); G += np.outer(gh * (1 - Hh[i] ** 2), X[i])
    return G.ravel()
print(f"  rel err {rel(Rgrad(Wd.ravel()), fd(Rfun, Wd.ravel())):.1e}   (A.1 correct up to transposes)")
# collapse: R and D are minimised by constant hidden states
print("  R at parallel hidden states: 0 (cosine distance of identical vectors)")

# ---------------------------------------------------------------- E9: section 7 arithmetic
print("== E9  section 7 numbers ==")
t1 = {"GPT-4o": (.57, .47, .62, .61, .28, .13), "DeepSeek-R1": (.61, .52, .66, .63, .31, .18),
      "o3-mini": (.64, .55, .70, .67, .33, .19), "Llama-3.1-70B": (.49, .41, .51, .54, .22, .10),
      "Ananta": (.83, .79, .91, .82, .68, .47)}
print(f"  EG ratio Ananta/o3-mini = {.47/.19:.2f} ; AFA ratio Ananta/GPT-4o = {.68/.28:.2f}")
t3 = {"Full": (.83, .79, .91, .68, .47, .82), "NoVerifier": (.51, .43, .61, .27, .12, .55),
      "NoSMKS": (.58, .58, .72, .31, .19, .68), "NoContrast": (.62, .57, .73, .33, .14, .63)}
print("  7.8 'LCS 0.91->0.67 (no coherence)': rows with LCS .67 in Table 3:",
      [k for k, v in t3.items() if v[2] == .67] or "none; no coherence row")
print("  7.8 'EG 0.47->0.12 (no CD)': Table 3 NoContrast EG =", t3["NoContrast"][4],
      "; rows with EG .12:", [k for k, v in t3.items() if v[4] == .12])
print("  7.8 'SV 0.83->0.51 (no verifier)' matches Table 3:", t3["NoVerifier"][0] == .51,
      "; 'DC 0.79->0.58 (no SMKS)' matches:", t3["NoSMKS"][1] == .58)
print("  LLM-SRBench best published symbolic accuracy 31.5% (2504.10415 abstract) vs Table 2 Ananta 0.71/0.47")
# EG is not scale invariant
print("  EG under E -> c*E with c=10: 0.47 -> ", round(.47 * 10, 2), "(same model, same ranking)")
# SV gaming by trivially valid steps
v, n = 3, 10
print("  SV with 3/10 valid steps plus k trivially valid steps:",
      [round((v + k) / (n + k), 2) for k in (0, 10, 100, 1000)])

# ---------------------------------------------------------------- E10: verifier cost (sections 7.3, 8.2)
print("== E10 verifier wall-clock per update (serial), from the paper's own numbers ==")
for T_ in (20, 50, 200):
    for lat in (0.05, 0.15):
        calls = 48 * 6 * T_      # batch 48, Algorithm 1 calls V at i=0..5 -> k+1 = 6 traces per chain
        print(f"  T={T_:3d}, {lat*1000:.0f} ms/step: {calls} step checks = {calls*lat/60:6.1f} min per update")
```

Output (2026-12-22):

```
== E1  grad of L(theta)=E_p[E]  (N=30, D=7) ==
  E_p[gE] - Cov_p(E,gE)   (corrected)                          rel err 1.33e-10
  E_p[gE] + Cov_p(E,gE)   (paper line 1)                       rel err 1.09e+00
  E_S+[gE] - E_S-[gE], S+=valid, S-=invalid (paper line 3)     rel err 5.35e-01
  E_p[gE] only (drop score term)                               rel err 5.46e-01
  verifier-only term |Cov_p(P, grad E)| / |true grad| = 0.28 (P = alpha(1-v) reaches theta only through this term)
== E2  L = H(p) - log Z ; unbounded with an additive offset ==
  L = 1.176936 ; H(p) - log Z = 1.176936
  offset b=   0: L =    1.1769
  offset b=  -5: L =   -3.8231
  offset b= -50: L =  -48.8231
  argmin of E at this theta is valid? True
== E3  NLL J = E_q[E] + log Z ; grad = E_q[gE] - E_p[gE] ==
  rel err 3.18e-10
  after GD: |grad J| = 3.67e-09 ; mean |grad_theta E(S+)| = 1.864  (D40 says -> 0)
  model mass on valid set: before 0.819  after 0.886
  pairwise logistic grad rel err 2.23e-10
  InfoNCE grad rel err 7.04e-10
== E4  D17: theta <- theta - eta grad E(S,F), S ~ pi_theta (proposer), no negative phase ==
  theta with verifier penalty == theta without: True
  mean NEURAL energy of INVALID candidates: 1.242 -> 0.551
  mean NEURAL energy of VALID   candidates: 1.156 -> 0.715
  valid-minus-invalid neural gap: -0.087 -> 0.164
== E5  lambda^T psi(W_v v + W_c rho + W_e eta(e)) ==
  d/d(generator params) of lambda^T f~ : 0.0e+00
  learnable penalty on an invalid step: -1.40 -> -35.94 (unbounded below)
== E6  Algorithm 1: S^(i+1) = S^(i) - eps grad_S E ; returns S+=S0, S-=Sk ==
  energies along chain: [35.07  16.321  7.753  2.937 -0.074 -2.085]  E(S-) < E(S+): True
  section 6.4 ascent step: E 7.539 -> 15.604
== E7  dS/dt = -gamma*Lap S (paper) vs +gamma*Lap S ==
  Neumann Laplacian eigenvalues in [-3.996, 2.3e-16]
  grad R == -Lap S : rel err 7.7e-10
  corrected +gLapS: max|s - mean| after t=30: 2.614e-01
  paper     -gLapS: max|s - mean| after t=30: 2.135e+43
  paper's growth rate of fastest mode: exp(4.00 * gamma * t)
== E8  Appendix A.1 chain rule for R = sum l(h_t, h_{t-1}), l = 1 - cos ==
  rel err 5.1e-10   (A.1 correct up to transposes)
  R at parallel hidden states: 0 (cosine distance of identical vectors)
== E9  section 7 numbers ==
  EG ratio Ananta/o3-mini = 2.47 ; AFA ratio Ananta/GPT-4o = 2.43
  7.8 'LCS 0.91->0.67 (no coherence)': rows with LCS .67 in Table 3: none; no coherence row
  7.8 'EG 0.47->0.12 (no CD)': Table 3 NoContrast EG = 0.14 ; rows with EG .12: ['NoVerifier']
  7.8 'SV 0.83->0.51 (no verifier)' matches Table 3: True ; 'DC 0.79->0.58 (no SMKS)' matches: True
  LLM-SRBench best published symbolic accuracy 31.5% (2504.10415 abstract) vs Table 2 Ananta 0.71/0.47
  EG under E -> c*E with c=10: 0.47 ->  4.7 (same model, same ranking)
  SV with 3/10 valid steps plus k trivially valid steps: [0.3, 0.65, 0.94, 0.99]
== E10 verifier wall-clock per update (serial), from the paper's own numbers ==
  T= 20, 50 ms/step: 5760 step checks =    4.8 min per update
  T= 20, 150 ms/step: 5760 step checks =   14.4 min per update
  T= 50, 50 ms/step: 14400 step checks =   12.0 min per update
  T= 50, 150 ms/step: 14400 step checks =   36.0 min per update
  T=200, 50 ms/step: 57600 step checks =   48.0 min per update
  T=200, 150 ms/step: 57600 step checks =  144.0 min per update
```
