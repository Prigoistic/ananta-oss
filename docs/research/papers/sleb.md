# SLEB paper digest: "Ananta: An Energy-Based Self-Learning Engine for Neuro-Symbolic Scientific Reasoning"

This digest supports Ananta design work. Section d transcribes every equation verbatim from the PDF, checked against the rendered pages as well as the `pdftotext` output. Commentary from the digest appears separately in sections e–k and is labelled. References such as §6.3 point to the paper's sections. "Digest §h.1" means this document.

---

## a. Header

| Field | Value |
|---|---|
| Title as printed | "Ananta : An Energy-Based Self-Learning Engine for Neuro-Symbolic Scientific Reasoning" |
| Author line | Priyam Ghosh, Ananta Research, "github: Prigoistic/ananta-oss" |
| Date | January 19, 2026. PDF CreationDate: Mon Jan 19 19:14:40 2026 IST |
| Venue and status | No venue is stated. The paper calls itself "a conceptual and mathematical account" in the Abstract. It has not been peer reviewed. `ANANTA_RESEARCH.md` links an earlier build on ResearchGate, publication 397885858. That build's title matches the November 23, 2025 build described below. |
| Length | 37 US-letter pages, built with pdfTeX 1.40.27. The main text, §1–§9, runs from page 1 to page 31. References, §10, are on pages 31–32. Appendices A–F are on pages 33–37. |
| File read | `<local papers>/SLEB_Engine.pdf`: 759,849 bytes, SHA-256 `344b9c31…6f39` |

**Second copy.** `<local papers>/SLEB_Engine.pdf` has 759,848 bytes and SHA-256 `747037bc…f847`. It is a separate pdfTeX build, with CreationDate Sun Nov 23 16:38:58 2025 IST. The file sizes differ by one byte, but 749,119 byte positions differ because the rebuild shifts the content. The `pdftotext -layout` outputs differ in exactly two places:

| | Jan 19, 2026 build (Research work) | Nov 23, 2025 build (Downloads) |
|---|---|---|
| Title | "Ananta : An Energy-Based Self-Learning Engine for Neuro-Symbolic Scientific Reasoning" | "An Energy-Based Self-Learning Engine for Neuro-Symbolic Scientific Reasoning" |
| Date line | January 19, 2026 | November 23, 2025 |

I also compared every page pixel by pixel at 110 dpi. Only page 1 renders differently. Everything below applies to both copies.

---

## b. Thesis

The paper argues that scientific-reasoning models should be trained by minimizing a learned energy over whole derivations instead of maximizing token likelihood. The energy includes an embedding of step-level output from a symbolic verifier. The verifier's knowledge base grows from the model's own verified traces.

Three subsystems form a loop:

- **HMTT** tokenizes mathematical structure.
- **RLS** checks each step in three stages: parsing, rule applicability, and SMT/ATP entailment. It returns validity, the rules used and an error type. It also autoformalizes literature and promotes reusable sub-proofs to lemmas.
- **SLE**, an energy-based transformer, is trained with a rule "in the style of" contrastive divergence. The rule lowers the energy of verified positive derivations and raises the energy of perturbed negative ones.

The paper claims this gives a "dense, low-variance training signal" that is "immune to reward hacking", that it provides "exact, stepwise, mathematically correct gradients", and that it reaches state-of-the-art results, for example "46/50 chains vs o3: 28/50".

*Digest verdict.* The decomposition into proposer, typed verifier, learned energy, growing library and controller is a usable skeleton. The mathematics connecting verifier output to the parameters is wrong or undefined exactly where it matters (digest §h.1–§h.6). The paper gives no provenance for any result (digest §f).

---

## c. Section-by-section summary

**Abstract (p. 1).** The paper presents the SLE as "the final core module of the Ananta research stack". It integrates HMTT, an RLS performing "step-wise formal verification and autoformalization", and an SLE driven by an EBT. The abstract promises "formal definitions for the energy functional, the verification reward mapping, and the curriculum scheduling mechanism", says "we analyze stability properties of the combined update rule", and says it will "present an experimental plan". *The paper never defines a curriculum scheduling mechanism. It also never provides a stability analysis (digest §h.8).*

**§1 Introduction (pp. 1–3).**
- LLMs produce "superficially plausible but logically invalid steps". Chain-of-thought, post-hoc verifiers and RLHF do not provide "a unified, low-variance learning signal that emphasizes process correctness".
- The triad (HMTT, RLS, SLE) is introduced. "The central novelty of this work is the recursive loop."
- Three goals: process correctness, sample efficiency and self-formalization.
- Contributions: the triad; "an energy-based objective combined with verifier-derived structured loss" with "a stable update rule"; and "a concrete experimental plan, ablation strategy, and evaluation suite".
- The roadmap says "Section 4 describes the full system architecture and interfaces between HMTT, RLS, and SLE". *HMTT never appears in §4.* The roadmap also cites a nonexistent "Section 63".
- **§1.1** answers "Why not adversarial verification (GAN-like)?" RLS is "a structured, rule-based or provable symbolic engine (e.g., algebraic equivalence checkers, unit/dimensional analyzers, SMT solvers for bounded fragments)". Its feedback "is directly interpretable as a verification gradient". The section contains a broken reference, "Section ??".
- **§1.2** previews notation: τ ∈ 𝒯 for a task, a trace π = (s₀,…,s_T), E_θ(π) and 𝒱(π). It says "We will define these precisely in Section 6". The definitions are actually in §3.

**§2 Related Work (pp. 3–6).**
- **§2.1** covers EBMs (LeCun et al. 2006). It says EBT "[2024] replaces the autoregressive factorization … with a global energy over the entire sequence". It claims the combination of a neural energy with symbolic correctness is novel.
- **§2.2** says continuous autoregressive models "struggle with discrete symbolic constraints".
- **§2.3** says neuro-symbolic systems are "Unidirectional", "Non-recursive" and "Static". RLS is designed to do five things: verify steps, return error categories, promote steps to lemmas, "expand its axiom base via autoformalization", and feed results back into the energy.
- **§2.4** says self-improving LLMs suffer from reward hacking, non-stationarity, drift and collapse. Symbolic feedback 𝒱(π) "mitigate[s] reward hacking and collapse".
- **§2.5** states: "We integrate all four into a single, recursive, energy-minimizing, symbolically-grounded architecture."

**§3 Mathematical Preliminaries (pp. 6–9).**
- §3.1 defines traces S over a language ℒ and an autoregressive generator π_θ.
- §3.2 defines the verifier tuple (v_t, c_t, e_t) and 𝒱 = 𝒫∘𝒯∘𝒮.
- §3.3 defines the feedback tensor F, with f_t as a linear embedding.
- §3.4 defines the energy as symbolic penalty + β·neural inconsistency + γ·coherence.
- §3.5 gives the objective, the Gibbs distribution and a positive-minus-negative estimator.
- §3.6 gives the recursive loop and co-evolution map Ψ.
- §3.7 lists four novelty points.

**§4 SLE architecture (pp. 9–13).** There are five components: Generator Network, Symbolic Verifier Interface (SVI), Energy Aggregation Module (EAM), Symbolic Memory and Knowledge Store (SMKS), and Recursive Update Controller (RUC).
- §4.1: the generator is a scorer f_θ: ℒ^T → ℝ. It "does not predict the next token". It has local step energies e_t, which are summed.
- §4.2: the SVI computes f̃_t = ψ(f_t).
- §4.3: the EAM combines generator energy, f̃_t and coherence.
- §4.4: the SMKS has stated contents and an update rule.
- §4.5: the RUC has four tasks and a map Φ.
- §4.6: a flow figure (digest §e).
- §4.7: "fundamentally different" from transformers, diffusion models and GANs.

**§5 RLS (pp. 13–17).**
- §5.1: the KB is 𝒦 = (𝒜, 𝒯, ℒ). Each element is a (statement, proof, metadata) triple.
- §5.2: a three-stage verifier, a product of the three stages, and error codes.
- §5.3: the autoformalization engine. "Unlike existing systems (e.g., GPT-4, o3, DeepSeek-R1) that merely summarize, RLS formalizes."
- §5.4: KB growth from mined motifs that are verified by ATP.
- §5.5: "Bi-Directional Neural–Symbolic Gradient Flow".
- §5.6: novelty claims against DeepSeek-R1, o3 and the DeepMind Alpha models, classical neuro-symbolic AI, GANs and transformers.
- §5.7: RLS is the "conceptual 'brainstem'".

**§6 Unified objective (pp. 17–21).**
- §6.1: global energy.
- §6.2: Gibbs distribution and Z_θ.
- §6.3: gradient derivation, which is incorrect (digest §h.1).
- §6.4: "Contrastive Divergence for Symbolic Reasoning", with four negative sources.
- §6.5: the "verifier-constrained gradient field". Optimization is called "immune to reward hacking".
- §6.6: a "PDE interpretation".
- §6.7: comparisons with transformers, GANs, diffusion and continuous autoregressive LLMs.
- §6.8: stability, with three asserted benefits and a stated convergence condition.
- §6.9: "This objective is the primary reason the system outperforms" other paradigms.

**§7 Experiments (pp. 22–26).**
- §7.1: 6 categories and 12 named benchmarks. Three are labelled "(ours)": Physics-DerivBench, SciChain-50 and RLS-SelfImprove-100. MiniF2F-Ext is "a new extended version". MATH-LongChain is not a public benchmark I know of.
- §7.2: seven metrics.
- Table 1.
- §7.3: setup.
- §7.4: seven baselines.
- §7.5: observations.
- §7.6: Table 2 (LLM-SRBench).
- §7.7: the SciChain-50 claim.
- §7.8: four ablations.
- §7.9: qualitative examples (F = ma and a polymer hypothesis).
- §7.10: "This establishes a new state-of-the-art for scientifically grounded LLMs."

**§8 Discussion (pp. 26–30).**
- §8.1: conceptual advances.
- §8.2: five limitations: verifier latency of "50−150 ms per step" with T > 200 challenging; brittle formal systems; long-horizon stability; "Knowledge Explosion Risk"; lack of benchmarks.
- §8.3: broader impacts.
- §8.4: future directions: differentiable SMT/ATP solvers, continuous-time EBTs, multi-agent RLS, symbolic compression, and new benchmarks PhysicsChain-200, BioHypo-500 and EquationDiscovery-XL.
- §8.5: closing remarks.

**§9 Conclusion (pp. 30–31).** "Empirically, the architecture surpasses leading LLMs—including GPT-4o, DeepSeek-R1, and o3-mini across formal mathematics, symbolic regression, scientific reasoning, and hypothesis truthfulness."

**§10 References (pp. 31–32).** 17 entries, audited in digest §h.11. Seven of the arXiv IDs resolve to unrelated papers in physics, mathematics or energy engineering. Two more resolve to the wrong machine-learning paper: FLAN for GSM8K, and CoT for "Structured Reasoning".

**Appendix A (p. 33).** A.1 gives the energy gradient, including the chain rule for ∇R. A.2 gives the PDE.

**Appendix B (p. 34).** Algorithm 1, "Verifier-Guided Contrastive Divergence", and Algorithm 2, "Recursive Knowledge Base Expansion".

**Appendix C (pp. 35–36).** The three "figures" are thumbnails of other papers' title pages:
- Fig. 1 is the HMTT paper dated July 16, 2025. Its caption reads "Architecture of the hybrid math-text tokenizer used in the broader system".
- Fig. 2 is "A Critical Analysis of the Proposed Recursive Logic Subsystem…", dated September 13, 2025. Its abstract says it "examines a hypothetical research proposal for a 'Recursive Logic Subsystem (RLS)'". The caption reads "Recursive Logic System: symbolic expansion and verification flow".
- Fig. 3 is Gladstone et al., *Energy-Based Transformers are Scalable Learners and Thinkers*, arXiv:2507.02092v1. The caption reads "Energy-Based Transformer (EBT) theoretical illustration from referenced literature".

**Appendix D (p. 37).** The heading "Extended Benchmark Tables" has no content.

**Appendix E (p. 37).** Reproducibility notes, ending: "We will release: training logs, SMKS evolution snapshots, symbolic verifier traces, configuration YAML files."

**Appendix F (p. 37).** Closing remarks. The paper "charts the first concrete path toward a trustworthy AI scientist."

---

## d. Formal content, verbatim

The paper does not number its equations. Labels D1… are added by this digest. The LaTeX reproduces the paper's typesetting, including its inconsistencies.

### §1.2 Notation preview (p. 3)

- D1. "We denote a reasoning task instance as $\tau\in\mathcal{T}$." A derivation trace is "$\pi=(s_0,s_1,\ldots,s_T)$". The energy is "$E_\theta(\pi)$", and "$\mathcal{V}(\pi)$ denotes the structured verification feedback produced by RLS".

### §2 (pp. 5–6)

- D2 (§2.4): $$\mathcal{V}(\pi)=(\text{validity flags},\text{axiom references},\text{error types})$$
- D3 (§2.5): $$\text{Generator}\longleftrightarrow\text{Verifier}\longleftrightarrow\text{Energy Landscape}$$

### §3 Mathematical Preliminaries (pp. 6–9)

- D4 (§3.1): $$S=(s_1,s_2,\ldots,s_T),$$ "where each $s_t$ is a well-formed expression in a symbolic language $\mathcal{L}$ (e.g., first-order logic, algebraic syntax, typed lambda calculus, Lean-like proof term language)."
- D5 (§3.1): $$\pi_\theta(s_t\mid s_{<t})=p_\theta(s_t\mid s_{1:t-1}).$$
- D6 (§3.2): $$\mathcal{V}(s_t,s_{<t})=(v_t,c_t,e_t)$$ "$v_t\in\{0,1\}$ indicates whether the step is logically valid, $c_t$ is the set of axioms/theorems used, $e_t$ is a categorical error type if $v_t=0$ (premise violation, type mismatch, illegal rewrite, undefined symbol)."
- D7 (§3.2): $$\mathcal{V}=\mathcal{P}\circ\mathcal{T}\circ\mathcal{S}$$ "$\mathcal{S}$ performs structural parsing and type-checking, $\mathcal{T}$ checks theorem applicability, $\mathcal{P}$ evaluates semantic entailment (SMT/ATP check)."
- D8 (§3.3): $$F=(f_1,\ldots,f_T),\qquad f_t=\phi(v_t,c_t,e_t)$$ "where $\phi(\cdot)$ encodes the structured verification output into a differentiable embedding space $\mathbb{R}^d$."
- D9 (§3.3): $$f_t=W_v\,v_t+W_c\,\rho(c_t)+W_e\,\eta(e_t)$$ "$\rho(c_t)$ is a multi-hot vector over symbolic rules, $\eta(e_t)$ is a learnable error-type embedding, $W_v,W_c,W_e$ are trainable projection matrices."
- D10 (§3.4): $$E_\theta(S,F):\mathcal{L}^T\to\mathbb{R}$$
- D11 (§3.4, "A natural formulation is"): $$E_\theta(S,F)=\underbrace{\sum_{t=1}^{T}\alpha(1-v_t)}_{\text{symbolic penalty}}+\underbrace{\beta\sum_{t=1}^{T}D_\theta(s_t,s_{<t})}_{\text{neural inconsistency}}+\underbrace{\gamma R_\theta(S)}_{\text{global coherence}}.$$
- D12 (§3.4): $$D_\theta(s_t,s_{<t})=\|h_t-\tilde h_t\|^2$$ "where $h_t$ is the hidden state from forward generation and $\tilde h_t$ is the state reconstructed in a backward pass (EBM consistency)."
- D13 (§3.4): $$R_\theta(S)=\sum_{t=2}^{T}\ell(h_t,h_{t-1})$$ "with $\ell$ a smoothness regularizer (e.g., cosine distance)."
- D14 (§3.5): $$\theta^*=\arg\min_\theta\ \mathbb{E}_{S\sim\pi_\theta}[E_\theta(S,F)].$$
- D15 (§3.5): $$p_\theta(S)\propto\exp(-E_\theta(S,F)).$$
- D16 (§3.5): $$\nabla_\theta\mathbb{E}_S[E_\theta(S)]\approx\mathbb{E}_{S^+}[\nabla_\theta E_\theta(S^+)]-\mathbb{E}_{S^-}[\nabla_\theta E_\theta(S^-)]$$ "$S^+$ are low-energy sequences generated with verifier feedback, $S^-$ are high-energy sequences obtained via Langevin perturbation or contrastive sampling. This is a contrastive divergence–style update adapted for symbolic structures."
- D17 (§3.6): $$S^{(k)}\sim\pi_{\theta^{(k)}}\quad\text{(generate candidate reasoning)}$$ $$F^{(k)}=\mathcal{V}(S^{(k)})\quad\text{(symbolic verification)}$$ $$\theta^{(k+1)}=\theta^{(k)}-\eta\nabla_\theta E_\theta(S^{(k)},F^{(k)})\quad\text{(EBM update)}$$
- D18 (§3.6): "The recursion emerges when: $\mathcal{V}$ is itself updated via autoformalization using sequences from $\pi_\theta$." $$\mathcal{V}^{(k+1)}=\text{Verify-Expand}(\mathcal{V}^{(k)},S^{(k)},F^{(k)}).$$ $$(\theta,\mathcal{V})^{(k+1)}=\Psi((\theta,\mathcal{V})^{(k)}).$$

### §4 SLE architecture (pp. 9–13)

- D19 (§4.1): "The generator defines a score function" $$f_\theta:\mathcal{L}^T\to\mathbb{R}$$ "mapping a symbolic reasoning sequence to an unnormalized energy score. The network does not predict the next token." The internals are "Multi-head attention layers computing contextual representations, Cross-step consistency layers enforcing smoothness of intermediate reasoning, A symbolic embedding module capable of encoding mathematical operators, A step-scoring head computing local energies $e_t$."
- D20 (§4.1): $$e_t=g_\theta(h_t,s_t,s_{<t})\qquad E_\theta(S)=\sum_{t=1}^{T}e_t.$$
- D21 (§4.2): $$F=\{f_t\}_{t=1}^{T},\qquad \tilde f_t=\psi(f_t)\in\mathbb{R}^d.$$ The SVI's stated responsibilities are "Translating theorem identifiers into embeddings, Mapping error types to corrective vectors, Encoding semantic constraint violations, Projecting validity signals into the model's latent space."
- D22 (§4.3): $$E_\theta(S,F)=\sum_{t=1}^{T}\Big(g_\theta(h_t,s_t,s_{<t})+\lambda^\top\tilde f_t\Big)+\gamma R_\theta(S),\qquad R_\theta(S)=\sum_{t=2}^{T}\ell(h_t,h_{t-1})$$
- D23 (§4.4): $$\mathcal{V}^{(k+1)}\leftarrow\text{Update}(\mathcal{V}^{(k)},S^{(k)},F^{(k)}).$$
- D24 (§4.5): $$(\theta^{(k)},\mathcal{V}^{(k)})\to(\theta^{(k+1)},\mathcal{V}^{(k+1)}).$$ The four tasks are: "1. Candidate reasoning sample from $p_\theta(S)\propto\exp(-E_\theta(S))$, 2. Run symbolic verification, 3. Compute contrastive gradients, 4. Update generator parameters and symbolic knowledge." $$(\theta,\mathcal{V})^{(k+1)}=\Phi\big((\theta,\mathcal{V})^{(k)},S^{(k)},F^{(k)}\big).$$

### §5 RLS (pp. 13–17)

- D25 (§5.1): $$\mathcal{K}=(\mathcal{A},\mathcal{T},\mathcal{L}),$$ "$\mathcal{A}$ = axioms (domain foundations), $\mathcal{T}$ = theorems (provable statements), $\mathcal{L}$ = lemmas (intermediate derivations discovered by the system)." $$x=(\text{statement},\text{proof},\text{metadata}),$$ The metadata holds "references to upstream dependencies, usage counts, verification difficulty metrics, embedding representations for fast semantic retrieval."
- D26 (§5.2, Stage 1): $$\mathcal{S}(s_t)=\begin{cases}1&\text{if } s_t \text{ respects grammar rules of } \mathcal{L},\\0&\text{otherwise.}\end{cases}$$
- D27 (§5.2, Stage 2): "let premises$(s_t)$ denote required conditions." $$\mathcal{T}_{\text{app}}(s_t,\mathcal{K})=\begin{cases}1&\text{if }\exists x\in\mathcal{K}:\ \text{premises}(s_t)\subseteq\text{conclusion}(x),\\0&\text{otherwise.}\end{cases}$$
- D28 (§5.2, Stage 3): "Uses a symbolic solver such as Lean, Z3, or a custom ATP backend." $$\mathcal{P}(s_t,s_{<t})=\begin{cases}1&\text{if } s_t \text{ semantically follows from } s_{<t},\\0&\text{otherwise.}\end{cases}$$
- D29 (§5.2): $$v_t=\mathcal{S}(s_t)\cdot\mathcal{T}_{\text{app}}(s_t,\mathcal{K})\cdot\mathcal{P}(s_t,s_{<t}).\qquad e_t\in\{\text{syntax},\ \text{premise},\ \text{semantic},\ \text{unknown}\}.$$
- D30 (§5.3): $$\text{formalize}(x)\to\hat x=\text{statement in }\mathcal{L}.\qquad \mathcal{V}(\hat x)=\begin{cases}\text{add to KB}&v_t=1,\\\text{discard / revise}&v_t=0.\end{cases}$$ "Informal science → formal logic → verified knowledge."
- D31 (§5.4): $$S^{(k)},F^{(k)}\Rightarrow\text{new candidates for }\mathcal{L}^{(k+1)}.\qquad \mathcal{L}^{(k+1)}=\mathcal{L}^{(k)}\cup\{\text{new lemma}\}.$$ The mined sources are "frequently reused sub-proofs, invariant algebraic transformations, repeated equality rewrites, structural motifs in scientific derivations".
- D32 (§5.5): $$\tilde f_t=\psi(f_t),\qquad E_\theta=\sum_t e^{\text{neural}}_t+\lambda^\top\tilde f_t.$$ $$\mathcal{K}^{(k+1)}=\mathcal{K}^{(k)}\cup\Delta\mathcal{K}.\qquad (\theta,\mathcal{K})^{(k+1)}=\Psi((\theta,\mathcal{K})^{(k)}).$$

### §6 Unified objective (pp. 17–21)

- D33 (§6.1): $$E_\theta(S,F)=\underbrace{\sum_{t=1}^{T}g_\theta(h_t,s_t,s_{<t})}_{\text{neural local energy}}+\underbrace{\lambda^\top\tilde f_t}_{\text{symbolic penalty}}+\underbrace{\gamma R_\theta(S)}_{\text{coherence}}$$
- D34 (§6.2): $$p_\theta(S)=\frac{1}{Z_\theta}\exp(-E_\theta(S)),\qquad Z_\theta=\sum_{S\in\mathcal{L}^T}\exp(-E_\theta(S)).$$
- D35 (§6.3): $$\mathcal{L}(\theta)=\mathbb{E}_{S\sim p_\theta}[E_\theta(S)].$$ $$\nabla_\theta\mathcal{L}(\theta)=\mathbb{E}_{S\sim p_\theta}[\nabla_\theta E_\theta(S)]-\mathbb{E}_{S\sim p_\theta}[E_\theta(S)\nabla_\theta\log p_\theta(S)].$$ "Using the score function identity:" $$\nabla_\theta\log p_\theta(S)=-\nabla_\theta E_\theta(S)+\mathbb{E}_{S'}[\nabla_\theta E_\theta(S')],$$ "we obtain:" $$\nabla_\theta\mathcal{L}=\mathbb{E}_{S^+}[\nabla_\theta E_\theta(S^+)]-\mathbb{E}_{S^-}[\nabla_\theta E_\theta(S^-)].$$ "Learning reduces energy of good sequences ($S^+$) and increases energy of bad sequences ($S^-$)."
- D36 (§6.4): "Positive samples $S^+$: Generated by the model and validated as low-energy through:" $$v_t=1\iff\text{step is symbolically correct.}$$ "Negative samples $S^-$: Generated via: 1. random perturbation of steps, 2. theorem-mismatch injections, 3. SMT-induced contradictions, 4. Langevin updates:" $$S^-=S+\epsilon\nabla_S E_\theta(S).$$ $$E_\theta(S^+)<E_\theta(S^-).$$
- D37 (§6.5): $$\nabla_\theta E_\theta=\sum_{t=1}^{T}\nabla_\theta g_\theta(h_t,s_t)+\lambda^\top\nabla_\theta\tilde f_t+\gamma\nabla_\theta R_\theta(S).$$
- D38 (§6.6): $$\frac{dS}{dt}=-\nabla_S E_\theta(S).\qquad \frac{dS}{dt}=-\nabla_S g_\theta-\lambda^\top\nabla_S\tilde f-\gamma\nabla_S R_\theta.\qquad \frac{\partial S}{\partial t}=-\left(\nabla g+\Lambda\cdot J_f+\gamma\Delta S\right),$$ This "highlights: neural drift from $g$, symbolic force fields from $J_f$, reasoning smoothness diffusion from $\Delta S$."
- D39 (§6.7): "Transformers. Predict next token: $p_\theta(s_t|s_{<t})$ and optimize cross-entropy. SLE instead optimizes: $\min_\theta E_\theta(S)$." "GANs optimize: $\min_G\max_D V(G,D)$ with a discriminator." "Diffusion uses:" $$x_{t+1}=x_t+\epsilon f_\theta(x_t)+\sqrt{2\epsilon}\,z_t.$$ "Our system uses symbolic flows:" $$s_{t+1}=s_t-\epsilon\nabla_s E_\theta(s).$$ "No noise, no denoising, just correctness-based refinement."
- D40 (§6.8): "The system converges when:" $$\nabla_\theta E_\theta(S^+)\to 0,\qquad E_\theta(S^+)\ll E_\theta(S^-).$$

### §7.2 Metrics (p. 23)

- D41: $$SV=\frac{\#\text{valid steps}}{\#\text{total steps}}\qquad DC=\frac{\#\text{ground-truth steps reproduced}}{\#\text{ground-truth steps}}$$ "LCS. Based on verifier-checked semantic entailment." This is the only definition given for LCS. $$EG=\mathbb{E}[E_\theta(S^-)]-\mathbb{E}[E_\theta(S^+)]\qquad SLG(k)=SV(k)-SV(k-1)\qquad STR=1-\text{hallucination rate}$$ "AFA. Fraction of natural language statements correctly translated into formal logic."

### §8 (pp. 27–29)

- D42: The paper restates $p_\theta(S)\propto\exp(-E_\theta(S))$ and $\mathcal{K}^{(k+1)}=\mathcal{K}^{(k)}\cup\Delta\mathcal{K}$ (§8.1). It gives "50−150 ms per step" and "$T>200$" (§8.2(1)), restates $\frac{dS}{dt}=-\nabla_S E_\theta(S)$ (§8.2(3) and §8.4(2)), and writes $|\mathcal{K}|\to\infty$ (§8.2(4)).

### Appendix A (p. 33)

- D43 (A.1): $$E_\theta(S,F)=\sum_{t=1}^{T}\Big[g_\theta(h_t,s_t,s_{<t})+\lambda^\top\tilde f_t\Big]+\gamma R_\theta(S).$$ $$\nabla_\theta E_\theta=\sum_{t=1}^{T}\nabla_\theta g_\theta+\lambda^\top\nabla_\theta\tilde f_t+\gamma\nabla_\theta R_\theta.$$ $$\nabla_\theta R_\theta=\sum_{t=2}^{T}\left[\nabla_\theta h_t\cdot\partial_{h_t}\ell+\nabla_\theta h_{t-1}\cdot\partial_{h_{t-1}}\ell\right].$$ "This establishes the smoothness regularizer as a stabilizing influence in the energy gradient field."
- D44 (A.2): $$\frac{dS}{dt}=-\nabla_S E_\theta(S)=-\nabla_S g_\theta-\lambda^\top J_f-\gamma\nabla_S R_\theta,\qquad \frac{\partial S}{\partial t}=-(\nabla g+\Lambda\cdot J_f+\gamma\Delta S).$$ "This resembles a reaction–diffusion system, where: $\nabla g$ is neural drift, $\Lambda\cdot J_f$ is symbolic forcing, $\gamma\Delta S$ is a smoothing diffusion."

### Appendix B algorithms (p. 34), verbatim

```
Algorithm 1 Verifier-Guided Contrastive Divergence
 1: Input: Generator π_θ, verifier V, steps k.
 2: Sample initial reasoning S^(0) ∼ π_θ.
 3: for i = 1 to k do
 4:   F^(i) = V(S^(i)).
 5:   Compute energy E_θ(S^(i), F^(i)).
 6:   Perturb: S^(i+1) = S^(i) − ε ∇_S E_θ(S^(i)).
 7: end for
 8: Return positive S+ = S^(0), negative S− = S^(k).

Algorithm 2 Recursive Knowledge Base Expansion
 1: Input: KB K, reasoning trace S, feedback tensor F.
 2: Identify reusable motifs and sub-proofs.
 3: for each candidate lemma L do
 4:   if V(L) = 1 then
 5:     Add L to lemma set ℒ.
 6:   else
 7:     Discard or adjust L.
 8:   end if
 9: end for
10: Output updated K′.
```

In the PDF, V is calligraphic 𝒱 and K is calligraphic 𝒦.

### Notation table

| Symbol | Meaning in the paper | Where | Digest note |
|---|---|---|---|
| τ ∈ 𝒯 | task instance | §1.2 | 𝒯 also denotes theorem applicability (§3.2) and the theorem set (§5.1) |
| π = (s₀,…,s_T) | derivation trace | §1.2 | Clashes with the generator π_θ. Indexing starts at 0 here and at 1 in §3.1 |
| S = (s₁,…,s_T), s_t ∈ ℒ | reasoning sequence | §3.1, §5.2 | Fixed length T is implied by ℒ^T |
| ℒ | symbolic language | §3.1 | Also the lemma set (§5.1) and the objective (§6.3) |
| π_θ | autoregressive "LLM … parametric generator" | §3.1, §3.5, §3.6, Alg. 1 | Contradicts §4.1, where the generator "does not predict the next token" |
| p_θ | Gibbs distribution ∝ exp(−E_θ) | §3.5, §4.5, §6.2 | Also the AR conditional in §3.1 and §6.7 |
| 𝒱 | symbolic verifier | §3.2, §5.2 | Also "updated" as a knowledge store (§3.6, §4.4) and as an admission rule (§5.3) |
| v_t ∈ {0,1} | step validity | §3.2, §5.2 | Two-valued; "unknown" is an error code |
| c_t | axioms or theorems used | §3.2 | |
| e_t | error type | §3.2, §5.2 | Also the local energy e_t (§4.1) |
| 𝒮, 𝒯 / 𝒯_app, 𝒫 | structural, applicability and entailment checks | §3.2, §5.2 | Composed in §3.2, multiplied in §5.2 |
| F = (f₁,…,f_T), f_t = ϕ(·) | feedback tensor | §3.3 | f also names the score f_θ (§4.1) and the drift f_θ(x_t) (§6.7) |
| ρ(c_t) | multi-hot vector over rules | §3.3 | Rule vocabulary unspecified |
| η(e_t) / η | error-type embedding / learning rate | §3.3 / §3.6 | Clash |
| W_v, W_c, W_e | "trainable projection matrices" | §3.3 | Membership in θ unstated |
| f̃_t = ψ(f_t) ∈ ℝ^d | SVI projection | §4.2 | An embedding of an embedding |
| λ, Λ | weight on f̃_t; matrix in the PDE | §4.3, §6.6 | Whether λ is learned is unstated |
| α, β, γ | penalty, inconsistency and coherence weights | §3.4 | No values given. β and the D term vanish after §3.4 |
| D_θ = ‖h_t − h̃_t‖² | "neural inconsistency" | §3.4 | The "backward pass" for h̃_t is undefined |
| R_θ = Σ ℓ(h_t, h_{t−1}) | coherence | §3.4, §4.3, A.1 | Defined on hidden states, not on S |
| g_θ, e_t^neural, f_θ | local energy and score function | §4.1, §5.5 | |
| Z_θ | partition function over ℒ^T | §6.2 | |
| 𝓛(θ) | learning objective | §6.3 | |
| S⁺, S⁻ | positive and negative samples | §3.5, §6.3, §6.4, Alg. 1 | Four incompatible definitions (digest §h.2) |
| ϵ | perturbation step size | §6.4, §6.7, Alg. 1 | Sign of the step varies |
| k | outer iteration (§3.6); CD steps (Alg. 1; k = 5 in §7.3) | | Clash |
| Verify-Expand, Update, Ψ, Φ | update and co-evolution operators | §3.6, §4.4, §4.5, §5.5 | Never defined |
| 𝒦 = (𝒜, 𝒯, ℒ), x = (statement, proof, metadata) | knowledge base | §5.1 | x also names an NL statement (§5.3) |
| premises(·), conclusion(·) | requirements of a step; conclusion of a KB item | §5.2 | Undefined |
| J_f, Δ | "Jacobian" and Laplacian | §6.6, A.2 | Undefined; Δ also appears in Δ𝒦 |

Hyperparameters stated: CD steps k = 5; batch 48 (§7.3) or "48–64" (App. E); BF16; "2× NVIDIA H100 (80GB)"; verifier "set to 50–150ms per step"; checkpointing every 200 steps; "warmup 1k steps for energy stability". The paper gives no value for α, β, γ, λ, ϵ, η, d, T, model size, data, or number of training steps.

---

## e. Architecture and data flow as described

### Components and interfaces

| Interface | Payload as described | Defined? |
|---|---|---|
| HMTT → model | A tokenizer that "separates numeric, symbolic and textual tokens" (§1) | **No.** HMTT appears only in the Abstract, §1 and Appendix C. §4, despite the roadmap, does not mention it |
| Generator → RLS | S = (s₁,…,s_T), s_t ∈ ℒ (§3.1) | Only at the type level. ℒ is never fixed. Parsing model text into ℒ is not described |
| RLS → SVI | (v_t, c_t, e_t) per step (§3.2, §5.2) | Type level. The two error taxonomies disagree |
| SVI → EAM | f̃_t = ψ(f_t) ∈ ℝ^d (§4.2) | Yes |
| Generator → EAM | g_θ(h_t, s_t, s_<t) and hidden states h_t (§4.1, §4.3) | Type level |
| EAM → RUC | E_θ(S, F) (§4.3) | Five non-identical energy definitions (digest §h.12) |
| RUC → Generator | θ update from a "contrastive gradient" (§4.5, §6.3) | The formula is wrong (digest §h.1) |
| RUC/RLS → KB | lemmas (§5.4, Alg. 2), autoformalized facts (§5.3), templates (§4.4) | Admission is "verify then add". There is no faithfulness check, scoping, dependency handling or invalidation |
| KB → RLS | 𝒦 for 𝒯_app (§5.2) | Type level |
| KB → Generator | The metadata includes "embedding representations for fast semantic retrieval" (§5.1) | **No consumer is described** |
| Literature → KB | formalize(x) → x̂ → 𝒱(x̂) (§5.3) | Partly; see digest §h.7 |
| Inference path | — | **Not described.** The paper never says what runs at test time, whether the verifier is called, or whether energy is minimized |

### The loop as described (§3.6, §4.5, §5.4–5.5)

1. The RUC draws a candidate S^(k) ∼ π_θ (§3.6), or "from p_θ(S) ∝ exp(−E_θ(S))" (§4.5).
2. RLS checks each step through 𝒮 → 𝒯_app → 𝒫 and builds F^(k).
3. The SVI embeds the result as f̃_t. The EAM computes E_θ(S^(k), F^(k)).
4. The RUC forms S⁺ and S⁻ (§6.4 or Alg. 1) and updates θ, by the contrastive form D35 or the single-sample rule D17.
5. The KB grows: mined motifs are verified and added (Alg. 2), and autoformalized facts are added after "verification" (§5.3).
6. The step (θ, 𝒱 or 𝒦)^(k+1) = Ψ(…) or Φ(…) closes the loop.

```
  (no interface) HMTT ──?──► Generator π_θ / scorer f_θ ──S──► RLS 𝒱: 𝒮→𝒯_app→𝒫 ──(v_t,c_t,e_t)──► SVI ψ ──f̃_t──► EAM: E_θ(S,F)
                                    ▲                              ▲    │                                                 │
                                    │                              │    └──S,F──► motif mining → ATP → 𝒦 (Alg. 2)        │
                                    │                              └──────────── 𝒦 used only by 𝒯_app ◄─────────────────┤
                                    └──────────── RUC: S⁺/S⁻ contrast, θ update (§6.3, Alg. 1) ◄─────────────────────────┘
```

**The §4.6 figure itself (p. 12)** has five boxes. Generator ↔ SVI and SVI ↔ "Symbolic Memory / KB" are two-headed arrows. SVI → EAM and EAM → RUC are one-headed. **No edge runs from the RUC back to the Generator or to the KB**, so the "closed thermodynamic loop" in the text is not drawn closed. The arrows also run through the box labels.

---

## f. Experiments, benchmarks and results

### Every reported number

**Table 1 (p. 24), "Results across major benchmarks (higher is better)."**

| Model | SV | DC | LCS | STR | AFA | EG↑ |
|---|---|---|---|---|---|---|
| GPT-4o | 0.57 | 0.47 | 0.62 | 0.61 | 0.28 | 0.13 |
| DeepSeek-R1 | 0.61 | 0.52 | 0.66 | 0.63 | 0.31 | 0.18 |
| o3-mini | 0.64 | 0.55 | 0.70 | 0.67 | 0.33 | 0.19 |
| Llama-3.1-70B | 0.49 | 0.41 | 0.51 | 0.54 | 0.22 | 0.10 |
| Ananta-SLE (ours) | **0.83** | **0.79** | **0.91** | **0.82** | **0.68** | **0.47** |

§7.5 observations: "Ananta significantly outperforms all autoregressive baselines." "The Energy Gap is more than 2× larger than o3-mini" (0.47/0.19 = 2.47). "Autoformalization accuracy improves by 2× over GPT-4o" (0.68/0.28 = 2.43).

**Table 2 (p. 25), "Symbolic Regression Performance (LLM-SRBench)."** No metric is named.

| Model | LSR-Transform | LSR-Synth |
|---|---|---|
| GPT-4o | 0.38 | 0.21 |
| DeepSeek-R1 | 0.42 | 0.25 |
| BFS-Prover-V2 | 0.51 | 0.29 |
| Ananta-SLE | **0.71** | **0.47** |

**§7.7 Agentic Science Results (p. 25).** "On SciChain-50: Ananta-SLE completes 46/50 chains vs o3: 28/50, DeepSeek-R1: 31/50." The listed requirements are "reading a scientific abstract, autoformalizing statements into logic, performing symbolic derivations, generating hypotheses, verifying them with RLS."

**§7.8 Ablations (p. 25):** removing the verifier, SV = 0.83 → 0.51; removing symbolic memory growth, DC = 0.79 → 0.58; removing the coherence penalty, LCS = 0.91 → 0.67; removing contrastive divergence, EG = 0.47 → 0.12. "Each component is essential for optimal performance."

**Table 3 (p. 37), "Complete Ablation Table Across All Subsystems."**

| Ablation | SV | DC | LCS | AFA | EG | STR |
|---|---|---|---|---|---|---|
| Full Model | 0.83 | 0.79 | 0.91 | 0.68 | 0.47 | 0.82 |
| No Verifier | 0.51 | 0.43 | 0.61 | 0.27 | 0.12 | 0.55 |
| No SMKS Growth | 0.58 | 0.58 | 0.72 | 0.31 | 0.19 | 0.68 |
| No Energy Contrast | 0.62 | 0.57 | 0.73 | 0.33 | 0.14 | 0.63 |

**Setup and other numbers.**
- §7.3 lists three configurations: "Base (no recursion)", "RLS-enabled" and "Full recursive self-learning". Training is on 2× H100 80 GB in BF16 with batch 48, CD steps k = 5, and "symbolic verifier set to 50–150ms per step".
- Appendix E adds batch "48–64", checkpointing every 200 steps and a 1k-step warmup.
- §7.1 dataset sizes: "DeepMind MATH — 12k step-based competition problems"; MATH-LongChain with "20–50 step" chains; Physics-DerivBench, "derive 250 physics laws"; SciChain-50 with 50 chains; RLS-SelfImprove-100 with 100 tasks.
- §8.2: "50−150 ms per step" and "T > 200".
- §8.4 proposes PhysicsChain-200, BioHypo-500 and EquationDiscovery-XL.
- §7.9 qualitative examples: a derivation of "F = ma" from "momentum definition, limit of finite differences, Newton's axioms" "With fully verified steps and symbolic trace", and a hypothesis: "Increasing cross-link density in polymer X reduces thermal drift by weakening mode-3 coupling."

### How the numbers were obtained

**The paper gives no provenance for any number.** No model size or base model, training data, number of steps, prompts, decoding settings, verifier implementation, choice of language ℒ, seeds, sample sizes or uncertainty appears anywhere. The paper also never says how SV, LCS or AFA were computed for GPT-4o and the other baselines, which emit natural language that a Lean or Z3 checker cannot read without autoformalization.

The paper describes its own experimental section as a plan:
- Abstract: "present an experimental plan to benchmark on mathematical and physics derivation tasks".
- Contributions: "We provide a concrete experimental plan, ablation strategy, and evaluation suite".
- Roadmap: "Section 7 outlines a prioritized benchmarking protocol and an ablation suite designed to validate the core hypotheses".
- Appendix D is empty.
- Appendix E uses the future tense: "We will release: training logs, SMKS evolution snapshots, symbolic verifier traces, configuration YAML files".

Yet §7.5–§7.10, §8 ("While experimental results indicate clear advantages…", "Despite strong performance…") and §9 ("Empirically, the architecture surpasses…") present the numbers as achieved results.

**Repository context.**
- Across all branches, history contains no energy, verifier or contrastive-training code before the current untracked `src/rls/`. I checked both file names and content with `git log --all -S`. The only content hits are README prose and example sentences in the HMTT tokenizer.
- `EBSL-Engine/` and `RSL/` are empty directories dated 22 Nov 2025, the day before the first PDF build.
- The README rewrite in commit `c586bd7` (2026-06-29) says that EB-SLE and RLS are "Neither … implemented in the current codebase" and that "energy functionals, contrastive divergence sampling, verifier-guided gradients, SMT/ATP solver integration, lemma discovery—is not present in any source file."
- The Fig. 2 source paper calls RLS "a hypothetical research proposal".

**Classification.** Every number in Tables 1–3, §7.5–§7.8 and §7.7 should be treated as an unsupported placeholder, not as a measured result. `ANANTA_RESEARCH.md` already says: "Treat the original results tables as unreplicated."

**The headline "46/50" claim.** The author's older notes mention "46/50 proof chains vs o3's 28/50". The paper's only version of it is §7.7: "Ananta-SLE completes 46/50 chains vs o3: 28/50, DeepSeek-R1: 31/50." These are SciChain-50 "chains", not proof chains.
- SciChain-50 is the author's own benchmark. Its only description is a four-item bullet list in §7.1: "literature reading, autoformalization, lemma discovery, formal reasoning". §7.7 gives a slightly different five-item list.
- The paper provides no tasks, no definition of "completes", no baseline protocol, and no statement of whether baselines had access to RLS. Success includes "verifying them with RLS", which is the system's own verifier.
- The paper reports no variance and releases nothing. The comparison is with "o3", while Table 1 uses "o3-mini". The string "46/50" occurs nowhere else in the paper or in the repository's history.
- **Evidence given: none beyond the sentence itself.**

### Internal consistency checks on the numbers

- The two ratios in §7.5 match Table 1's arithmetic.
- §7.8's "LCS = 0.91 → 0.67" for removing the coherence penalty matches nothing. Table 3 has no "no coherence" row, and no Table 3 row has LCS 0.67.
- §7.8's "EG = 0.47 → 0.12" for removing contrastive divergence disagrees with Table 3's "No Energy Contrast" EG of **0.14**. The value 0.12 belongs to the "No Verifier" row.
- EG is defined with Ananta's own E_θ (D41). An energy gap for GPT-4o, R1, o3-mini or Llama is therefore undefined, yet Table 1 reports one. EG also changes with any rescaling of E, so it is not comparable across models.
- §7.4 lists seven baselines: GPT-4o, DeepSeek-R1, "o3-mini / o3", Gemini 2.0 Pro, Llama-3.1-70B, "Euler-Prover (DeepMind, 2024)" and "BFS-Prover-V2 (2024)". Table 1 omits Gemini, o3, Euler-Prover and BFS-Prover-V2.
- Table 2 evaluates BFS-Prover-V2, a Lean step-prover, on symbolic regression. BFS-Prover-V2 appears to be arXiv:2509.06493, from September 2025, not 2024. I could not identify a DeepMind system called "Euler-Prover".
- The standard metrics for the listed benchmarks are never reported: pass@k for MiniF2F and ProofNet, accuracy for MATH and GSM8K.
- The paper reports no results for Physics-DerivBench, RLS-SelfImprove-100 (no SLG is ever reported), MiniF2F-Ext, MATH-LongChain, HypoGen or TruthHypo individually, or the three §7.3 configurations.
- "DeepMind MATH" is mislabelled. The cited work is Hendrycks et al.'s MATH dataset, which has 12,500 problems. "MiniF2F — Olympiad-level problems in Lean/Mizar" is also doubtful: as far as I know, miniF2F targets Metamath, Lean, Isabelle and HOL Light, not Mizar.
- §7.9's derivation of F = ma "from … Newton's axioms" is circular, because F = ma is Newton's second law. The paper shows no trace. "Polymer X" is a placeholder.

---

## g. Claims versus evidence

| Claim (quote, §) | Evidence in the paper | Assessment |
|---|---|---|
| "dense, low-variance training signal" (Abstract, §1) | No variance analysis or estimator comparison | Unsupported |
| "we analyze stability properties of the combined update rule" (Abstract); "derive a stable update rule" (§1) | §6.8 lists asserted properties without derivation | Unsupported (digest §h.8) |
| The gradient D35 follows from 𝓛(θ) = 𝔼_p[E] (§6.3) | A three-line derivation | **False** (digest §h.1) |
| "directly interpretable as a verification gradient" (§1.1); "formal logic gradients" (§4.7); "exact, stepwise, mathematically correct gradients" (§8.1) | f̃ enters the energy additively | **False.** Only the feedback-embedding weights receive a gradient. §8.4 itself says "A major bottleneck is non-differentiability" (digest §h.3) |
| "immune to reward hacking" (§6.5); "harder to game" (§1); "mitigate reward hacking and collapse" (§2.4) | None | Unsupported. Trivial steps inflate SV, vacuous formalizations pass, and a learnable λ can lower the penalty (digest §h.4) |
| "verifier-induced convex regions", "piecewise-smooth energy surfaces" (§6.8) | None | Unsupported. A piecewise-constant penalty adds no curvature |
| Low-energy regions are "logically consistent reasoning" (§4.3) | None | Depends entirely on a training objective that is ill-posed as stated |
| KB growth makes "proofs become shorter, verification becomes faster" (§5.4) | None | Unsupported. Contradicted by §8.2(4) "Knowledge Explosion Risk" |
| "two-way, self-expanding verifier is a conceptual departure" (§2.3); o3 and the Alpha models "rely on prompting or external judges" (§5.6) | None | Overstated. Prior systems already train against formal verifiers or grow verified lemma libraries: AlphaProof, AlphaGeometry, DeepSeek-Prover-V1.5, GPT-f expert iteration, LEGO-Prover and DreamCoder |
| EBT uses "a global energy over the entire sequence" (§2.1) | The paper's own Fig. 3 reproduces the EBT abstract: EBTs "assign an energy (unnormalized probability) value to every input and candidate-prediction pair" | Mischaracterized |
| "Unlike existing systems (e.g., GPT-4, o3, DeepSeek-R1) that merely summarize, RLS formalizes." (§5.3) | None | Unsupported |
| Table 1 superiority (§7.5); Table 2 (§7.6) | Numbers only | No provenance (digest §f) |
| SciChain-50: 46/50 vs o3 28/50 and R1 31/50 (§7.7) | One sentence | No dataset, protocol or release |
| "Each component is essential" (§7.8, Table 3) | Ablation numbers | Text and table disagree; no provenance |
| F = ma derivation and polymer hypothesis (§7.9) | Prose only | No trace; the derivation is circular |
| "This objective is the primary reason the system outperforms" (§6.9); "new state-of-the-art" (§7.10); "Empirically … surpasses" (§9) | None | Unsupported causal and empirical claims |
| Training on "2× NVIDIA H100" (§7.3) | Bullet list | No run is described; the repository has no SLE code |
| Release of logs, snapshots, traces and YAML (App. E) | Future tense | Nothing has been released |

---

## h. Technical problems

### h.1 The §6.3 gradient (journal problem 1): **verified, the gradient does not follow**

Let the support 𝒳 be finite, as the paper's sum Z_θ = Σ_{S∈ℒ^T} assumes. Let $p_\theta(S)=e^{-E_\theta(S)}/Z_\theta$ and $\mathcal{L}(\theta)=\sum_S p_\theta(S)E_\theta(S)$.

1. By the product rule, the score-function term has a **plus** sign. The paper writes a minus sign.
$$\nabla_\theta\mathcal{L}=\mathbb{E}_{p}[\nabla_\theta E_\theta]+\mathbb{E}_{p}[E_\theta\,\nabla_\theta\log p_\theta].$$
2. The paper's identity is correct: $\nabla_\theta\log p_\theta(S)=-\nabla_\theta E_\theta(S)-\nabla_\theta\log Z_\theta=-\nabla_\theta E_\theta(S)+\mathbb{E}_p[\nabla_\theta E_\theta]$.
3. Substituting gives $\mathbb{E}_p[E\,\nabla\log p]=-\mathbb{E}_p[E\,\nabla E]+\mathbb{E}_p[E]\,\mathbb{E}_p[\nabla E]=-\operatorname{Cov}_p(E,\nabla E)$.
4. Therefore
$$\boxed{\nabla_\theta\,\mathbb{E}_{p_\theta}[E_\theta]=\mathbb{E}_{p_\theta}[\nabla_\theta E_\theta]-\operatorname{Cov}_{p_\theta}(E_\theta,\nabla_\theta E_\theta)}$$
This is the formula in `ANANTA_RESEARCH.md`. With the paper's own minus sign the result would be $\mathbb{E}_p[\nabla E]+\operatorname{Cov}_p(E,\nabla E)$. Both expressions are expectations under the single distribution $p_\theta$. **No S⁺ or S⁻ distribution can appear.** The final line of D35 does not follow from either.
5. The positive-minus-negative form is the gradient of a different objective: the negative log-likelihood of a target distribution $q$, such as checker-verified derivations.
$$J(\theta)=\mathbb{E}_{S\sim q}[E_\theta(S)]+\log Z_\theta=-\mathbb{E}_q[\log p_\theta(S)],\qquad \nabla_\theta J=\mathbb{E}_{S^+\sim q}[\nabla_\theta E_\theta(S^+)]-\mathbb{E}_{S^-\sim p_\theta}[\nabla_\theta E_\theta(S^-)].$$
Under this objective, S⁻ are **samples from the current model**, not "bad sequences". Stationarity is moment matching, $\mathbb{E}_q[\nabla E]=\mathbb{E}_{p_\theta}[\nabla E]$, not the condition $\nabla_\theta E_\theta(S^+)\to0$ stated in §6.8.
6. **The stated objective is degenerate.** Since $\log p_\theta=-E_\theta-\log Z_\theta$, we have $\mathcal{L}=H(p_\theta)-\log Z_\theta$. If E has any learnable additive offset b, then $\partial\mathcal{L}/\partial b=1$ everywhere and $\mathcal{L}\to-\infty$. The objective rewards low entropy and uniformly low energy, and it never references verified data.
7. **The verifier acts only through the dropped term.** Write $E_\theta=N_\theta+P$ with $P(S)=\alpha\sum_t(1-v_t)$, which is independent of θ (D11). Then
$$\nabla_\theta\mathcal{L}=\mathbb{E}_p[\nabla N]-\operatorname{Cov}_p(N,\nabla N)-\operatorname{Cov}_p(P,\nabla N).$$
The discrete verifier reaches θ **only through the score-function (covariance) term**. This is a REINFORCE-type term with baseline $\mathbb{E}_p[E]$. A descent step adds $+\eta\operatorname{Cov}_p(P,\nabla N)$. To first order this changes $\mathbb{E}_p[(P-\bar P)N]$ by $\eta\|\operatorname{Cov}_p(P,\nabla N)\|^2\ge0$, which raises the energy of invalid sequences relative to valid ones. The paper's final line throws this term away.
8. The same error appears in §3.5 (D16). The §3.6 update (D17), $\theta-\eta\nabla_\theta E_\theta(S^{(k)},F^{(k)})$, is single-sample energy descent with **no negative phase**. It lowers the energy of every sampled derivation, valid or invalid.

**Numerical confirmation.** The script is in the appendix. It uses 12 candidates, a nonlinear energy and a θ-independent penalty α(1 − v):

| Candidate formula | Relative error against finite differences |
|---|---|
| $\mathbb{E}_p[\nabla E]-\operatorname{Cov}_p(E,\nabla E)$ | 3.1e-10 |
| $\mathbb{E}_p[\nabla E]+\operatorname{Cov}_p(E,\nabla E)$ (paper's first line) | 0.95 |
| $\mathbb{E}_{S^+}[\nabla E]-\mathbb{E}_{S^-}[\nabla E]$ with S⁻ = rejected candidates | 0.61 |
| $\mathbb{E}_{S^+}[\nabla E]-\mathbb{E}_{p}[\nabla E]$ | 0.95 |
| $\mathbb{E}_q[\nabla E]-\mathbb{E}_p[\nabla E]$ against the gradient of $J$ | 3.5e-10 |

**Corrected objectives to use instead:**
- (i) NLL / contrastive divergence as in point 5, with S⁺ from a checker-verified pool and S⁻ as model samples. Do not call S⁻ "incorrect".
- (ii) A pairwise logistic loss over checked pairs, $\log(1+\exp(E_\theta(s^+)-E_\theta(s^-)))$, as in `ANANTA_RESEARCH.md`.
- (iii) InfoNCE with checked negatives, $-\log\frac{e^{-E(s^+)}}{e^{-E(s^+)}+\sum_j e^{-E(s_j^-)}}$.
- For the proposer: a policy gradient with checker reward, $\mathbb{E}_{\pi_\theta}[(r(S)-b)\nabla_\theta\log\pi_\theta(S)]$, or expert iteration (supervised fine-tuning on verified traces). This is the score-function channel the paper omits.

### h.2 Appendix B, Algorithm 1 (journal problem 2): **verified, with a nuance**

Reading the algorithm line by line:

- **Labels come from chain position alone.** Line 8 returns S⁺ = S^(0) and S⁻ = S^(k). Line 4 computes F^(i) = 𝒱(S^(i)), but nothing uses it to assign labels. The energy from line 5 is also unused, because line 6 differentiates $E_\theta(S^{(i)})$ without F. Lines 4–5 have no effect on the output. **Neither label is checked for correctness.**
- **The endpoint is the low-energy point.** Line 6 is gradient *descent*. For small ϵ, $E(S-\epsilon\nabla E)\approx E(S)-\epsilon\|\nabla E\|^2\le E(S)$, so S^(k) has the **lowest** energy in the chain. The script shows energies along the chain of 17.59 → 5.17 → 2.05 → 1.00 → 0.51 → 0.22. This contradicts §3.5 ("$S^-$ are high-energy sequences obtained via Langevin perturbation") and §6.3 ("increases energy of bad sequences").
- **The perturbation sign varies across the paper.** §6.4 uses $S^-=S+\epsilon\nabla_S E$, which is ascent. Algorithm 1 and §6.7 use descent. **Neither** includes the Langevin noise $\sqrt{2\epsilon}\,\xi$, so neither is Langevin dynamics. §6.7 says so explicitly: "No noise".
- **The update entrenches unverified samples.** The resulting step $\theta\leftarrow\theta-\eta(\nabla_\theta E(S^{(0)})-\nabla_\theta E(S^{(k)}))$ makes the generator's own **unverified** sample a local minimum. It undoes whatever the descent found, even when that is a valid derivation, and does so independently of the verifier.
- **The algorithm is ill-typed.** S^(1) is used at i = 1 before it is defined, an off-by-one error; the last perturbation is computed and discarded. $\nabla_S$ does not exist on a discrete $S\in\mathcal{L}^T$, and the paper gives no relaxation or decoder. Applying 𝒱(S^(i)) to a relaxed state for i ≥ 1 is therefore undefined.

**Nuance.** In classical CD-k, labelling the chain endpoint as the negative phase is standard. The negative phase consists of model samples, which need not be incorrect. Algorithm 1 would be legitimate CD only under two conditions: S^(0) is drawn from **verified data**, and the chain is a valid MCMC kernel for $p_\theta$, with noise or a Metropolis–Hastings correction. Neither holds, and the paper's own text reads S⁻ as "bad". The journal's statement is therefore correct.

**Corrected algorithm (sketch):**
```
Input: checked pool Q (verdict = PROVED), energy E_θ, checker V, relaxation z ↔ S, steps k, ε
1: S+ ← sample from Q                                      # verified positive
2: z ← relax(corrupt(S+))  or  z ← relax(S+)
3: for i = 1..k: z ← z − ε ∇_z E_θ(z) + sqrt(2ε)·ξ,  ξ ~ N(0, I)   # Langevin in the relaxed space
4: S~ ← canonicalize(decode(z));  r ← V(S~)
5: MLE/CD semantics: use S~ as a model sample in J(θ) whatever r is.
   Checked-contrastive semantics: if r = invalid → negative; if r = valid → positive or discard; if unknown → discard.
```

### h.3 A discrete verifier is treated as a source of gradients

The paper makes this assumption in many places:
- §1.1: "directly interpretable as a verification gradient".
- §3.3: "converts symbolic verification into gradient-relevant structure".
- §4.2: "transforms discrete symbolic verification into differentiable neural feedback" and "shape neural gradients directly".
- §4.7: "formal logic gradients".
- §5.5: "exchange gradients and structures".
- §5.6: "mathematical validity → energy gradients".
- §5.7: "learns from formal logical gradients".
- §6.5: D37 and "gradients encode: formally verified correctness constraints".
- §6.6 and A.2: "−λ^⊤∇_S f̃" and "symbolic force fields from J_f".
- §6.7: "gradients come from mathematical correctness".
- §6.8: "discrete but embedded into differentiable form".
- §8.1: "exact, stepwise, mathematically correct gradients".
- §8.4(1) contradicts all of these: "A major bottleneck is non-differentiability."

What actually happens:
- For a sampled S, (v_t, c_t, e_t) are constants. Then $\tilde f_t=\psi(W_v v_t+W_c\rho(c_t)+W_e\eta(e_t))$. The term $\nabla_\theta(\lambda^\top\tilde f_t)$ is nonzero only for λ, ψ, the W matrices and the η table, that is, the **feedback encoder itself**. Its derivative with respect to the transformer or g_θ parameters is **0**.
- In any continuous relaxation z of S, $\mathcal{V}(\text{decode}(z))$ is piecewise constant. So $\nabla_z\tilde f=0$ almost everywhere and is undefined on decision boundaries. The "symbolic force" $\Lambda\cdot J_f$ therefore vanishes almost everywhere.
- **Legitimate channels for verifier information:**
  - (a) Selecting which samples become positive or negative in a contrastive loss.
  - (b) Score-function or policy-gradient terms weighted by verifier outcomes (digest §h.1, point 7).
  - (c) Verifier outputs used as **inputs** (conditioning a repair proposal) or as **supervised targets** (auxiliary heads predicting e_t, residual support and so on).
  - (d) A learned differentiable **surrogate** of the verifier, followed by an exact re-check.

### h.4 Energy design problems

- **A learnable verifier term is an exploit.** Under the §3.6 update, $\partial(\lambda^\top\tilde f_t)/\partial\lambda=\tilde f_t$, so descent lowers $\lambda^\top\tilde f$ for every observed feedback type, including invalid ones. Under 𝓛, the λ direction is unbounded below whenever $\mathbb{E}_p[\tilde f]\ne0$. The fixed penalty α(1 − v_t) of D11, with α > 0 a constant, does not have this problem. From §4.3 onward the paper replaces it with the learnable λ^⊤f̃_t. "Immune to reward hacking" (§6.5) is false for the paper's own parameterization.
- **The energy depends on the verifier's output.** E_θ(S, F) requires F = 𝒱(S) before the energy can be evaluated. Ranking candidates by this energy is therefore never cheaper than verifying them, and the learned part contributes only through g_θ and R_θ. A search heuristic must be computable *before* verification. The verifier must remain the acceptance test.
- **The regularizers invite collapse.** D_θ = ‖h_t − h̃_t‖², with an undefined "backward pass", and R_θ = Σ cosine-distance(h_t, h_{t−1}) are both minimized by constant or parallel hidden states. Under 𝓛 or D17, which lower the energy everywhere, they push toward representational collapse unless an anti-collapse term (variance or covariance penalties) is added. R also penalizes legitimately large steps such as case splits or lemma applications. A.1's claim that this "establishes the smoothness regularizer as a stabilizing influence" is a non sequitur, though A.1's chain rule itself is correct.
- **Z_θ may diverge.** The sum runs over ℒ^T, and the expressions of a language are unbounded. Variable-length derivations are not handled.

### h.5 Generator, sampler and inference inconsistencies

- **π_θ and p_θ are confused.** §3.1 and Algorithm 1 sample from an autoregressive π_θ. §4.1 says the generator "does not predict the next token". §4.5 samples from the Gibbs p_θ. The paper never says whether these share parameters or how they relate.
- **Sampling is unspecified.** Sampling p_θ over the discrete ℒ^T requires MCMC or a proposal distribution. The only dynamics given are noise-free (§6.7). Those find modes, not samples.
- **The proposer is never trained.** If π_θ is the proposer, nothing trains it to emit verified derivations. There is no policy-gradient term for D14, no supervised fine-tuning on verified traces, and no residual-EBM coupling. A well-defined version of the paper's intent is a residual EBM, $p(S)\propto\pi_{LM}(S)\,e^{-E_\theta(S)}$, trained by noise-contrastive estimation against $\pi_{LM}$ samples, sampled by reranking, and with the proposer improved separately by expert iteration or policy gradient on checker rewards.
- **No inference procedure is described.**

### h.6 The PDE section (§6.6, A.2): sign error and ill-posedness

- S is discrete, so ∇_S requires a relaxation, which is never given. As shown in digest §h.3, J_f = 0 almost everywhere.
- R is defined on the hidden states h_t, not on S. Only one reading of R yields a Laplacian: $R=\tfrac12\sum_t\|s_t-s_{t-1}\|^2$ in a relaxed embedding. Under that reading, $\partial R/\partial s_t=-(s_{t+1}-2s_t+s_{t-1})=-(\Delta S)_t$, so the gradient flow contributes $-\gamma\nabla_S R=+\gamma\Delta S$, the forward heat equation.
- The paper writes **$-\gamma\Delta S$**, which is the **backward heat equation**. It is ill-posed: high-frequency modes grow like $e^{\gamma|\mu_k|t}$. In the script, the corrected flow contracts to a maximum deviation of 1.1e-1 after 400 steps. The paper's version reaches 4.1e+101.
- Corrected form: $\partial S/\partial t=-\nabla_S g_\theta+\gamma\Delta S$, with no symbolic forcing almost everywhere.
- Even with the correct sign, the equilibrium of the smoothing term along the step axis is the **constant sequence**, a derivation that never moves.
- t is overloaded: it means continuous time and also the step index (s_t, x_t).

### h.7 Problems with the verifier and KB definitions

- **The composition is ill-typed.** 𝒱 = 𝒫∘𝒯∘𝒮 (D7) cannot work, because 𝒮 returns {0, 1}. §5.2's product (D29) is the operative definition. What is meant is a pipeline that short-circuits and reports the first failure.
- **𝒯_app (D27) is inverted and ignores instantiation.** It should read: $\exists x\in\mathcal{K},\ \exists\sigma:\ \text{hyp}(x)\sigma\subseteq\Gamma_{<t}\ \wedge\ \text{concl}(x)\sigma\equiv s_t\ \wedge\ \text{side-conditions}(x)\sigma$ discharged, where $\Gamma_{<t}$ is the problem's hypotheses together with s_<t.
- **𝒫 (D28) should be three-valued and use the background theory.** It should read $\mathcal{A}\cup\mathcal{T}\cup\mathcal{L}\cup\Gamma_{<t}\models s_t$, decided as proved, refuted (with a countermodel) or unknown (timeout or resource limit). With v_t ∈ {0,1}, an "unknown" outcome is penalized as a false step. Requiring both 𝒯_app and 𝒫 rejects valid steps that follow from the background theory without syntactically matching a KB item.
- **The error taxonomies differ.** §3.2 lists "premise violation, type mismatch, illegal rewrite, undefined symbol". §5.2 lists {syntax, premise, semantic, unknown}.
- **Autoformalization admission (D30) is undefined, and dangerous as specified.**
  - D30 applies a *step* verifier to a standalone statement x̂, which has no s_<t. Verifying a claim requires a proof.
  - Faithfulness of x̂ to the natural-language source is never checked.
  - §2.3 goes further: RLS will "expand its axiom base via autoformalization". Model-authored axioms make the system unsound. A single inconsistent axiom makes every step provable, so v_t ≡ 1 and the training signal vanishes.
- **𝒱 is overloaded.** It is a checker, a mutable store (Verify-Expand and Update) and an admission function. For soundness, keep the checker fixed and versioned. Let only the library grow, and only by conservative extensions, that is, proved lemmas. Then growth changes cost, never truth.
- **Algorithm 2 and §5.4 leave the hard parts out.** The abstraction procedure (for example, anti-unification of repeated sub-proofs) is unspecified. "Discard or adjust L" is unspecified. There is no deduplication, dependency DAG, utility test or invalidation. Retrieval "embedding representations" have no consumer. The KB affects nothing except 𝒯_app.

### h.8 Stability and convergence

The Abstract and §1 promise an analysis. §6.8 asserts "piecewise-smooth energy surfaces", "verifier-induced convex regions" and "coherence stabilizers" without derivation. A transformer energy is non-convex, and a piecewise-constant penalty adds no curvature. The convergence condition D40 is not the stationarity condition of either objective (digest §h.1, point 5). The paper offers no step-size condition, Lyapunov function or fixed-point analysis. The co-evolution (θ, 𝒦)^(k+1) = Ψ(…) is non-stationary, and its feedback, where the model learns the newly added lemmas, is not analysed. §8.2(3) concedes the dynamics "may converge slowly or diverge".

### h.9 Experimental section

See digest §f. There is no provenance. The text says "plan" while the numbers are presented as "results". The ablation text and table disagree. EG is undefined for baselines and depends on scale. The baseline lists are inconsistent. Standard benchmark metrics are missing. Benchmarks are mislabelled. The "(ours)" datasets are undescribed. Appendix D is empty.

Metric definitions also need repair:
- SV can be gamed by inserting trivially valid steps.
- DC penalizes valid alternative derivations.
- LCS, STR's "hallucination rate" and AFA's "correctly translated" are undefined.

### h.10 Related work and novelty

- EBT is mischaracterized (digest §g).
- The claimed absence of prior systems with formal verifiers in the training loop, or with growing verified libraries, is wrong. Examples: AlphaProof (2024), AlphaGeometry (2024), DeepSeek-Prover-V1.5 (RL from proof-assistant feedback, 2024), GPT-f expert iteration (2020–22), LEGO-Prover's growing lemma library (2023) and DreamCoder's library learning (2021). The novelty that survives is the specific combination of a learned energy, a typed verifier and a growing library.
- §1 attributes chain-of-thought prompting to "[Bubeck et al., 2023]", which has no reference entry. The correct source is Wei et al. 2022, which *is* in the list. It attributes "verifier-based post-hoc checking" to ProofNet, an autoformalization benchmark.
- SynPO, OPRO and DeepSeek-R1 are mentioned without references.

### h.11 Reference-list audit

I checked these arXiv IDs against arxiv.org abstract pages on 2026-12-22.

| As cited in the paper | arXiv ID given | What that ID actually is | Correct source |
|---|---|---|---|
| Xie, Du, Wu, LeCun, "Energy-Based Transformers" (2024) | 2403.01032 | "Abatement of Ionizing Radiation for Superconducting Quantum Devices" | Gladstone et al., *Energy-Based Transformers are Scalable Learners and Thinkers*, arXiv:2507.02092 (2 Jul 2025), the paper shown in the paper's own Fig. 3 |
| Azerbayev, Piotrowski, Tworkowski, … "ProofNet: A benchmark for autoformalization…" | 2302.12433 | *ProofNet: Autoformalizing and Formally Proving Undergraduate-Level Mathematics* (Azerbayev, Piotrowski, Schoelkopf, Ayers, …) | ID correct; title and most authors wrong |
| Zheng, P., Li, M., … "miniF2F: A cross-system formal-to-formal verification benchmark" | 2109.05543 | "On the optimization of the first weighted eigenvalue" | Zheng, Han, Polu, *MiniF2F: a cross-system benchmark for formal Olympiad-level mathematics*, arXiv:2109.00110 |
| Jiang et al., "Verifier-enhanced neural theorem proving" (2022) | 2205.10324 | "Estimating electricity saving-potential in small offices using adaptive thermal comfort" | Not identified |
| Li, Chen, Zhang, "SEC: Self-Evolving Curriculum…" (2025) | 2505.14970 | *Self-Evolving Curriculum for LLM Reasoning* (Chen, Lu, Kim, Zhang, …) | ID correct; authors wrong |
| Li et al., "EvoCurr…" (2024) | 2402.10237 | "Radiative-Conductive Heat Transfer Dynamics in Dissipative Dispersive Anisotropic Media" | Not identified |
| Luo et al., "SEAL: Self-Adapting LLMs with Minimal Supervision" (2024) | 2404.09827 | "Triple Higgs couplings at LHC" | Probably Zweiger et al., *Self-Adapting Language Models*, arXiv:2506.10943 (2025) |
| Yu et al., "Crescent…" (2024) | 2406.10183 | "A SART-Based Iterative Inversion Methodology to Infer the Solar Rotation Rate…" | Not identified |
| Cobbe et al., "GSM8K…" (2021) | 2109.01652 | *Finetuned Language Models Are Zero-Shot Learners* (FLAN) | Cobbe et al., *Training Verifiers to Solve Math Word Problems*, arXiv:2110.14168 |
| Liu et al., "LLM-SRBench…" (2025) | 2502.04618 | "Robust Quantum Control for Bragg Pulse Design in Atom Interferometry" | Shojaee et al., *LLM-SRBench: A New Benchmark for Scientific Equation Discovery with LLMs*, arXiv:2504.10415 |
| Luo, Hope, Horvitz, …, "HypoGen…" (2025) | 2504.12976 | *Sparks of Science: Hypothesis Generation Using Structured Paper Data* (O'Neill et al.) | ID plausibly the intended work; title and authors wrong |
| Wang, Cheng, Peng, Gao, Poon, "TruthHypo…" (2025) | 2505.14599 | *Toward Reliable Scientific Hypothesis Generation: Evaluating Truthfulness and Hallucination in LLMs* (Xiong et al.) | ID correct; title and authors wrong |
| Li, Choi, Choi, Sutton, "Structured Reasoning with LLMs" (2022) | 2201.11903 | Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in LLMs* | Not identified; the ID duplicates the CoT entry |
| Ouyang et al. 2022 | 2203.02155 | correct | — |
| Wei et al. 2022 (NeurIPS), Hendrycks et al. 2021 (MATH), LeCun et al. 2006 | — | match | — |

### h.12 Notation, inconsistent definitions, presentation

- **Five energy definitions.**
  - D11: α(1−v) + βD + γR.
  - D20: Σ e_t only.
  - D22/D43: Σ(g + λ^⊤f̃) + γR.
  - D33: λ^⊤f̃_t lies *outside* the sum, leaving t dangling.
  - D32: Σ e^neural + λ^⊤f̃, again with t dangling and no R.
  - D37 drops the s_<t argument of g_θ.
- **Symbol collisions:** ℒ is the language, the lemma set and the objective. 𝒯 is the task set, the applicability check and the theorem set. π is a trace and the generator. e_t is an error type and a local energy. η is an embedding and a learning rate. f is the feedback, the score and the drift. k is an iteration and a number of CD steps. Ψ and Φ both name the co-evolution map. Traces are indexed from s₀ in §1.2 and from s₁ in §3.1.
- **Broken or wrong references:** "Section 63" (§1), "Section ??" (§1.1), and "define these precisely in Section 6" (§1.2; the definitions are in §3). The roadmap's promise of HMTT interfaces in §4 is not met. There is a stray quote in "brainstem”" (§5.7).
- **Figures:** Appendix C contains title-page thumbnails with captions that describe architecture diagrams. The §4.6 loop is not drawn closed.
- **Other inconsistencies:**
  - Batch size: 48 (§7.3) versus 48–64 (App. E).
  - §8.1 "exact … gradients" versus §8.4 "non-differentiability".
  - §5.4 "verification becomes faster" versus §8.2(4) "may become computationally intractable".
  - §2.3 "expand its axiom base" versus §8.2(2) warning of "inconsistent lemmas, redundant axioms".
- **Promised but absent:** the "curriculum scheduling mechanism" (Abstract) is not defined anywhere.

---

## i. Implementable mechanisms

Paths follow `ANANTA_RESEARCH.md` and the existing `src/rls/`. "Exists" means present in this working tree.

| # | Mechanism (paper reference) | Target module | Concrete form | Missing before it is well defined |
|---|---|---|---|---|
| 1 | Typed step outcome (v_t, c_t, e_t) (§3.2, §5.2) | `src/rls/checker.py` (exists: `verdict` ∈ {PROVED, REFUTED, UNKNOWN}, `status` ∈ {CHECKED, INVALID, INCOMPLETE, MALFORMED, RESOURCE_LIMIT}, `rule` codes) | Add a `rules_used` field (c_t) and a versioned, frozen error taxonomy | Paper: three-valued semantics, the provenance of c_t, and a policy for unknown or timeout outcomes. v1 already has most of this for whole certificates |
| 2 | Staged verifier 𝒮 → 𝒯_app → 𝒫 with first-failure error (§5.2) | `src/rls/checker.py` now; `src/rls/steps.py` for multi-step derivations | v1 already stages the checks: schema validation (𝒮), weight sign (𝒯_app-like admissibility) and exact identity (𝒫). Next, rewrite chains where each step cites a rule or lemma ID | A step language ℒ, the corrected applicability relation (§h.7), and a background theory for 𝒫 |
| 3 | KB 𝒦 = (𝒜, 𝒯, ℒ) of (statement, proof, metadata) records (§5.1) | `src/rls/library.py` | Append-only records; normalized-statement key; dependency DAG; usage and difficulty counters; replay on admission; freeze for evaluation | Admission policy (replay-checked lemmas only, never model-authored axioms), scope and assumption tracking, invalidation when the checker version changes |
| 4 | Lemma mining from traces (§5.4, Alg. 2) | `src/rls/mining.py` | Anti-unify repeated sub-certificates and rewrite motifs, generalize, prove, admit | An abstraction algorithm, a utility criterion (held-out reuse or compression), and a removal ablation per lemma |
| 5 | Feedback encoder ϕ/ψ (§3.3, §4.2) | `src/sleb/feedback.py` | Embed checker diagnostics (rule, residual support, failing probe) as **inputs** to repair or proposal and as **auxiliary targets** | Rule and error vocabularies. Do not add it as a trainable energy term (§h.4). No information after the decision may leak into the input |
| 6 | Energy scorer with local and global decomposition (§4.1, D20) | `src/sleb/state.py`, `src/sleb/energy.py` | Scalar E over (problem, partial state); typed records for monomials, coefficients and factors; permutation-invariant pooling; per-edit local energies | State encoding, loss (row 8), calibration. E must be computable **before** verification |
| 7 | Checked negative generators (§6.4, items 1–3) | `src/sleb/negatives.py` | Coefficient perturbation, weight sign flip (`sos.negative_weight`), dropped or duplicated square, wrong factor, cross-problem swap ("theorem mismatch"), counterexamples via `check_counterexample` | The paper never requires the negatives to be checked. Also needed: a difficulty schedule, deduplication against positives, leakage control |
| 8 | Contrastive objective, corrected §6.3 | `src/training/train_sleb.py` | Pairwise logistic, InfoNCE, or NLL/CD with a verified pool q and model negatives | Definition of q, negative sampler, temperature, energy-magnitude regularizer, anti-collapse term |
| 9 | Energy-descent refinement (Alg. 1 corrected; §6.6) | `src/sleb/refine.py`, `tests/test_sleb.py` | Relax discrete choices into logits; run k noisy descent steps; decode, canonicalize, check; label by verdict | Relaxation and decoder; finite-difference gradient tests; budgets; comparison against discrete search at matched cost |
| 10 | Energy-guided search (§4.5, task 1) | `src/sleb/search.py` | Best-first or beam search over edits; exploration budget; visited set; backtracking; immediate check of completions | A proposal distribution and budget accounting. The paper says only "sample from p_θ" |
| 11 | Recursive Update Controller (§3.6, §4.5) | `src/sleb/loop.py` with `src/training/train_sleb.py` | Generate → check → replay buffer → update θ → mine and admit lemmas → repeat; seeds; checkpoint and resume; logs | Train/eval separation, schedules, which parameters update, stopping and drift monitoring, frozen library at evaluation |
| 12 | Proposer improvement from the verifier (implied, never specified) | `src/sleb/policy.py` | Expert iteration (fine-tuning on verified traces) or policy gradient with checker reward: the score-function channel from §h.1 | The paper has no mechanism at all |
| 13 | Metrics (§7.2) | `src/evaluation/metrics.py` | SV with a filter for nontrivial steps, DC tolerant of alternative derivations, SLG, ranking accuracy or AUROC in place of EG, complete-proof rate within budget, false-accept count | Definitions of LCS, STR and AFA |
| 14 | Ablation harness (§7.3, §7.8, Table 3) | `experiments/sleb_ablation/` | Base, +RLS and +recursion configurations; no verifier, no KB growth, no contrast, no coherence; matched compute; multiple seeds; held-out families | Baselines and protocols |
| 15 | Autoformalization intake (§5.3), a later phase | `src/rls/autoformalize.py`, `formal/AnantaFormal` (Lean) | Statement translation with faithfulness checks (back-translation, agreement on test instances, human audit). Admit as problem-scoped hypotheses only | Everything about faithfulness. Never admit global axioms |
| 16 | Coherence and consistency regularizers (D12, D13) | optional terms in `src/sleb/energy.py` | Use only as an ablation, together with an anti-collapse term | Definition of h̃_t and any justification |
| 17 | HMTT ↔ RLS contract (absent from the paper) | `HMTT/`, `src/rls/serialize.py` | Canonical text form of RLS objects (exponent vectors, exact rationals) tokenized atomically, with parsing as the 𝒮 stage. *Suggestion from this digest:* admitted library lemmas become atomic tokens or actions | Entirely missing from the paper |

---

## j. Cited works worth following up

From the paper's reference list, with corrected metadata:
- **Gladstone et al. 2025, *Energy-Based Transformers are Scalable Learners and Thinkers*, arXiv:2507.02092** (cited wrongly as Xie et al. 2024). It is the direct template for "prediction by energy minimization over a candidate", and the basis for the gradient-refinement experiment proposed in `ANANTA_RESEARCH.md`. Read its training procedure before writing `refine.py`.
- **LeCun et al. 2006, *A Tutorial on Energy-Based Learning*.** It catalogues energy loss functions (contrastive, margin, NLL) and explains why some collapse. It speaks directly to digest §h.1 and §h.4.
- **Azerbayev et al. 2023, *ProofNet*, arXiv:2302.12433**, and **Zheng, Han, Polu 2021, *MiniF2F*, arXiv:2109.00110.** These are the standard formal benchmarks and autoformalization evaluations if Ananta moves to Lean.
- **Chen et al. 2025, *Self-Evolving Curriculum for LLM Reasoning*, arXiv:2505.14970.** Problem scheduling for the RUC: a concrete version of the "curriculum scheduling mechanism" the Abstract promises.
- **Zweiger et al. 2025, *Self-Adapting Language Models*, arXiv:2506.10943.** Self-generated training data plus RL. Relevant to self-learning loop design and collapse risk.
- **Cobbe et al. 2021, *Training Verifiers to Solve Math Word Problems*, arXiv:2110.14168.** Outcome verifiers and reranking. This is the natural baseline for "energy as verifier".
- **Shojaee et al. 2025, *LLM-SRBench*, arXiv:2504.10415**; **Xiong et al. 2025, TruthHypo paper, arXiv:2505.14599**; **O'Neill et al. 2025, *Sparks of Science*, arXiv:2504.12976.** Only relevant if equation discovery or hypothesis generation becomes a target. That would be a later phase.
- Wei et al. 2022 (CoT), Ouyang et al. 2022 (RLHF) and Hendrycks et al. 2021 (MATH) are context only. Four cited works cannot be identified (§h.11).

Not cited, but needed to make the paper's mechanisms well defined. These are suggestions from this digest:
- Hinton 2002, contrastive divergence.
- Gutmann and Hyvärinen 2010, noise-contrastive estimation.
- Du and Mordatch 2019, Langevin-trained EBMs with replay buffers.
- Deng et al. 2020, *Residual Energy-Based Models for Text Generation*: an autoregressive proposer plus a global energy, which is the clean version of §3.1 and §4.1.
- Lightman et al. 2023, *Let's Verify Step by Step*: step-level supervision.
- Polu and Sutskever 2020, and Polu et al. 2022: expert iteration against Lean.
- DeepSeek-Prover-V1.5 (2024): RL from proof-assistant feedback.
- AlphaProof and AlphaGeometry (2024).
- LEGO-Prover (2023): a growing lemma library, together with the reuse audit cited in `ANANTA_RESEARCH.md`.
- DreamCoder (2021): library learning by abstraction.
- STaR (2022).
- DeepSeekMath (2024): GRPO.
- VICReg (2022): anti-collapse regularization.

---

## k. What an end-to-end design should take from this paper

**Keep:**
- The loop structure: propose → check → learn from **checked** outcomes → grow a **verified** library → repeat, run by a controller with explicit budgets (§3.6, §4.5).
- The typed outcome (v, c, e) and staged verification (§3.2, §5.2), with a three-valued verdict.
- The negative sources of §6.4, implemented as checker-labelled corruptions.
- The local/global energy decomposition (§4.1), used as a pre-verification ranking heuristic.
- (statement, proof, metadata) library records with dependency metadata (§5.1).
- Lemma mining from traces (§5.4), with removal ablations.
- The §8.2 limitations as a risk register.

**Discard:**
- The §6.3 gradient and the §3.6 update.
- Algorithm 1's label assignment.
- Every "verifier gradient" claim.
- The §6.6 PDE.
- A trainable λ^⊤f̃ inside an energy that is used at inference.
- The D and R regularizers unless paired with an anti-collapse term.
- Autoformalization into axioms.
- The EG metric.
- Every number in §7.

**Add.** The user's goal is for verification to "refine the model's internal representations", and the paper does not deliver this. Four concrete routes do:
1. Contrastive or likelihood training of the energy on checker labels.
2. Expert iteration or policy gradient for the proposer using checker rewards. This is the score-function term that §6.3 dropped.
3. Auxiliary heads that predict checker diagnostics.
4. Verified lemmas that become new atomic actions or tokens shared with HMTT.

Every claim of improvement must be tested against equal-cost baselines on held-out structure, as specified in `ANANTA_RESEARCH.md`.

---

## Appendix: numerical check script and output

I ran this with the repository's `.venv` Python and NumPy 2.5.5, using `python -I`.

```python
"""Numerical checks of the SLEB paper's gradient claims (section 6.3, Appendix B, section 6.6).
Finite support, so p_theta(S) = exp(-E_theta(S)) / Z_theta is exact."""
import numpy as np

rng = np.random.default_rng(0)
N, D = 12, 5                       # 12 candidate sequences, 5 parameters
PHI = rng.normal(size=(N, D))      # fixed features of each candidate
VALID = rng.random(N) < 0.4        # verifier verdict per candidate (discrete)
PENALTY = 3.0 * (~VALID)           # alpha * (1 - v): independent of theta

def energy(theta, bias=0.0):
    z = PHI @ theta
    return 2 * np.tanh(z) + 0.3 * z**2 + PENALTY + bias

def grad_energy(theta):
    z = PHI @ theta
    return ((2 * (1 - np.tanh(z) ** 2)) + 0.6 * z)[:, None] * PHI   # (N, D)

def gibbs(theta, bias=0.0):
    e = energy(theta, bias); w = np.exp(-(e - e.min())); return w / w.sum()

def expected_energy(theta, bias=0.0):          # the paper's L(theta) = E_{p_theta}[E_theta]
    return gibbs(theta, bias) @ energy(theta, bias)

def nll(theta, q):                             # E_q[E_theta] + log Z_theta
    e = energy(theta); return q @ e + np.log(np.exp(-e).sum())

def finite_difference(f, theta, h=1e-6):
    out = np.zeros_like(theta)
    for i in range(len(theta)):
        step = np.zeros_like(theta); step[i] = h
        out[i] = (f(theta + step) - f(theta - step)) / (2 * h)
    return out

theta = rng.normal(size=D)
p, e, g = gibbs(theta), energy(theta), grad_energy(theta)
mean_grad = p @ g
cov = (p * (e - p @ e)) @ g                    # Cov_p(E, grad E)
fd = finite_difference(expected_energy, theta)
correct = mean_grad - cov                      # E_p[grad E] - Cov_p(E, grad E)
paper_line_1 = mean_grad + cov                 # paper's first line: minus sign on E_p[E grad log p]
pos = p * VALID / (p * VALID).sum()            # S+ ~ p restricted to verified candidates
neg_invalid = p * ~VALID / (p * ~VALID).sum()  # S- ~ p restricted to rejected candidates
pos_minus_neg_a = pos @ g - neg_invalid @ g
pos_minus_neg_b = pos @ g - p @ g
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
print("E_p[gE] - Cov(E, gE) rel err", f"{rel(correct, fd):.1e}")
print("E_p[gE] + Cov(E, gE) rel err", f"{rel(paper_line_1, fd):.2f}")
print("E+[gE] - E-[gE] (S- bad) rel err", f"{rel(pos_minus_neg_a, fd):.2f}")
print("E+[gE] - E_p[gE] rel err", f"{rel(pos_minus_neg_b, fd):.2f}")

q = VALID / VALID.sum()                        # fixed target distribution over verified candidates
fd_nll = finite_difference(lambda t: nll(t, q), theta)
print("E_q[gE] - E_p[gE] vs grad of NLL rel err", f"{rel(q @ g - p @ g, fd_nll):.1e}")
for b in (0.0, -10.0, -100.0):
    print(f"b={b:7.1f}  L = {expected_energy(theta, b):9.3f}  (dL/db = 1 everywhere)")

# Appendix B: Algorithm 1 chain on a relaxed state; energy falls along the chain
A = rng.normal(size=(6, 6)); H = A @ A.T + 0.5 * np.eye(6); c = rng.normal(size=6)
E_relaxed = lambda x: 0.5 * x @ H @ x + c @ x
chain = [rng.normal(size=6)]
for i in range(5):
    chain.append(chain[-1] - 0.05 * (H @ chain[-1] + c))
print("energies along Algorithm 1 chain:", np.round([E_relaxed(z) for z in chain], 3))

# Section 6.6: R = 1/2 sum ||s_t - s_{t-1}||^2 gives grad R = -Laplacian S; compare flow signs
T = 40; S = rng.normal(size=(T, 1))
def lap(s):
    l = np.zeros_like(s); l[1:-1] = s[2:] - 2 * s[1:-1] + s[:-2]
    l[0] = s[1] - s[0]; l[-1] = s[-2] - s[-1]; return l
def run(sign, steps=400, dt=0.2):
    s = S.copy()
    for _ in range(steps): s = s + dt * sign * lap(s)
    return np.abs(s - s.mean()).max()
print("corrected dS/dt = +gamma Lap S:", f"{run(+1):.3e}", " paper's dS/dt = -gamma Lap S:", f"{run(-1):.3e}")
```

Output of the full version of this script, run on 2026-12-22. The listing above is condensed, and the full version also printed the gradient vectors:

```
== Section 6.3: gradient of L(theta) = E_p[E_theta] ==
finite difference          [-0.128074  0.670695  0.499006  0.442363  0.329347]
E_p[gE] - Cov(E, gE)        [-0.128074  0.670695  0.499006  0.442363  0.329347]  rel err 3.1e-10
E_p[gE] + Cov(E, gE)        [ 0.263471  0.058852  0.682529 -0.020631 -0.062353]  rel err 0.95
E+[gE] - E-[gE] (S- bad)    [-0.091041  0.378408  0.812489  0.647551  0.72028 ]  rel err 0.61
E+[gE] - E_p[gE]            [-0.003732  0.015513  0.033309  0.026547  0.029529]  rel err 0.95

== The positive-minus-negative form belongs to E_q[E] + log Z ==
finite difference of NLL    [ 0.41035  -0.190623  1.039827 -0.379451 -0.271689]
E_q[gE] - E_p[gE]           [ 0.41035  -0.190623  1.039827 -0.379451 -0.271689]  rel err 3.5e-10

== L is unbounded below with an energy offset b ==
b=    0.0  L =    -0.834  (dL/db = 1 everywhere)
b=  -10.0  L =   -10.834  (dL/db = 1 everywhere)
b= -100.0  L =  -100.834  (dL/db = 1 everywhere)

== Appendix B: descent endpoint is labelled negative ==
energies along Algorithm 1 chain: [17.591  5.174  2.048  1.     0.513  0.22 ]
E(S+ = S0) > E(S- = Sk): True -> contradicts 'S- are high-energy' (sec 3.5)

== Section 6.6: sign of the smoothness term ==
max |grad R + Laplacian S| = 4.3e-09 (so -gamma grad R = +gamma Laplacian S)
max deviation after flow, corrected dS/dt = +gamma Lap S: 1.103e-01
max deviation after flow, paper's     dS/dt = -gamma Lap S: 4.085e+101
```
