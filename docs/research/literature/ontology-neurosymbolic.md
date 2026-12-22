# Ontologies and symbolic feedback inside the reasoning loop: literature survey for Ananta

| | |
| --- | --- |
| Question | Can formal symbolic knowledge (an ontology of typed, scoped rules and statements with epistemic status), rule-based verification and recursive self-learning sit *inside* a model's reasoning loop and shape its internal representations, rather than acting only as a validation filter on outputs? |
| Scope | (1) Ontologies and knowledge graphs as action spaces or constraints for LLM reasoning. (2) Neurosymbolic training where symbolic feedback shapes representations. (3) Formal mathematics knowledge graphs and lemma libraries. (4) Typed-feedback repair loops. (5) Evidence on in-loop symbolic signals versus output filtering at matched compute. |
| Window | 2024 to 22 December 2026, with older foundations where they still set the bar. |
| Inputs | `docs/research/papers/rls.md` (RLS digest, §i mechanisms M1–M12) and `docs/research/papers/sleb.md` (SLEB digest, §h.3 on why a discrete verifier gives no gradient, §k). Companion survey: `docs/research/literature/self-learning.md`. |
| Tags | **[verified]**: the claim was checked against the arXiv abstract page (or the publisher page) during this review. **[inferred]**: my reading or synthesis, or a detail from memory not re-checked in the abstract. Numbers are the authors' reported results. Nothing was replicated. |
| Status | Complete as of 2026-12-22. Sections 0–7 written. arXiv metadata for every cited ID was fetched from the arXiv export API or abs page on that date. |

## 0. Where the lead's idea sits

The lead's proposal has three parts that the literature usually treats separately:

- **(A) Ontology as the action space.** Typed, scoped rules with executable preconditions define which moves the model may make (RLS digest M3). The ontology is consulted *while* reasoning, not after.
- **(B) Typed verifier output as model input and training target.** Diagnostics (rule ID, obligation ID, counter-witness) condition the next step and supervise learning (RLS digest M1, M7; SLEB digest §h.3 channels (a)–(d)).
- **(C) Representation refinement.** Symbolic verification changes what the network computes internally, not only which outputs survive.

The SLEB digest (§h.3) already establishes the constraint every design here must respect: a discrete checker gives no gradient. Verifier information can reach the weights only through (a) choosing positives and negatives, (b) score-function / policy-gradient weights, (c) verifier outputs as inputs or supervised targets, or (d) a differentiable surrogate followed by an exact re-check. Every paper below can be placed in one of those channels, and doing so is the quickest way to see what each one actually changes.

## 1. Ontologies and knowledge graphs as action spaces or constraints

### 1.1 The dominant pattern is still "propose, then gate"

Most 2024–2026 agent work uses the ontology as a gate on actions. The model is not changed.

- **LLM-Modulo** (Kambhampati et al., 2402.01817, Feb 2024) argues LLMs cannot plan or self-verify and should be paired with external model-based critics in a generate–test loop. [verified] This is the explicit "output filter" position the lead wants to go beyond.
- **ShieldAgent** (Chen, Kang, Li, 2503.22738, Mar 2025) extracts verifiable rules from policy documents into "action-based probabilistic rule circuits" and checks a protected agent's trajectory against them. [verified] A guardrail; weights of the protected agent are untouched. [inferred]
- **AgentSpec** (Wang, Poskitt, Sun, 2503.18666, Mar 2025) is a DSL of triggers, predicates and enforcement actions for runtime constraint enforcement on LLM agents. [verified] Again a runtime shield.
- **POLAR** (Kang et al., 2610.08082, Oct 2026) scores each tool call's reversibility through a two-layer ontology and prunes calls below a threshold before execution. On τ²-bench across six agents it raises airline reward by 0.11–0.18 for four of six agents, but only 8 of 18 model–domain cells improve and stronger agents often regress. [verified] A useful negative: a hard ontology gate costs task utility when it is not aligned with the task.

### 1.2 Ontology compiled into the action interface (closer to A)

- **Ontology-to-tools compilation** (Zhou et al., 2602.03439, Feb 2026) compiles ontological specifications in The World Avatar into the tool interfaces that agents *must* use to create or modify KG instances, enforcing constraints "during generation rather than through post-hoc validation". [verified] The abstract reports no quantitative evaluation and no training. [verified]
- **KnowAgent** (Zhu et al., 2403.03101, Mar 2024) uses an action knowledge base to constrain the action path during planning, and adds a "knowledgeable self-learning" stage. [verified] This is the earliest clear case of an action ontology feeding both decoding and fine-tuning. [inferred]
- **Graph-constrained reasoning, GCR** (Luo et al., 2410.13080, Oct 2024) builds a KG-Trie of reasoning paths and constrains decoding to valid KG paths. [verified] The KG literally *is* the action space at token level. It does not refine representations; it masks.
- **MetaAct** (Zhao et al., 2611.20655, Nov 2026) synthesises "Grounded Executable Action Rules" from execution feedback. Each rule is a typed specification compiled into a deterministic guard and validated offline by trajectory replay. Violations on ScienceWorld fall from 70% to 0% and on WebShop from 40% to 1%, with score gains of +10.1 and +8.0. [verified] The rules evolve; the abstract mentions no weight update. [verified] This is the closest prior art to the lead's "scoped rules with executable preconditions" *plus* recursive growth, but on the action-guard side only.
- **OntoAct** (Lee et al., 2610.21983, Oct 2026, rev. Dec 2026) turns experiences into axioms over entity types, relations and conditions; the LLM proposes hypotheses and actions, a symbolic verifier checks supporting conditions and flags missing evidence. [verified] Abstract gives no numbers and no weight-update path. [verified] Its hypothesis/evidence bookkeeping resembles RLS digest M9.
- **OntoPlan** (Nam et al., 2610.07649, Oct 2026) aligns objects, spaces, relations and states in a shared symbolic vocabulary, formalises goals and constraints, and emits executable plans that respect action preconditions: 0.89 average task success on 150 tasks against 0.27 for the strongest baseline, with about 5.6× fewer tokens than the most efficient baseline. [verified]
- **Ontology-governed epistemic authorization** (Shan, Zhang, Liu, 2611.39555, Nov 2026) has agents emit typed proposals in which `Unknown` and `Conflicting` are first-class values; a gate authorises an action only if every completion of the unresolved fields leads to the same action. Executing the explicit policy over typed state, instead of asking an LLM to apply it, raises exact action recovery from 24.2% to 100%. [verified] This is the strongest evidence found that *epistemic status as a typed field* matters, and it supports the RLS digest's insistence on a first-class UNKNOWN.
- **OntoGAME** (Yan et al., 2612.21501, Dec 2026) uses a shared ontology to correct visual attributes and to index past plans and outcomes for reuse. [verified] Ontology as memory index, not as a training signal.

### 1.3 Knowledge graphs as training signal (closer to C)

- **Knowledge Graphs are Implicit Reward Models** (Kansal and Jha, 2601.15160, Jan 2026; v3 Mar 2026) derives rewards from KG paths in an SFT+RL pipeline for medical multi-hop reasoning. Training on 1–3 hop paths with a 14B model generalises zero-shot to 4–5 hop queries, and the authors claim it beats GPT-5.2 and Gemini 3 Pro on the hardest tasks. [verified] The reward encourages composing intermediate "axioms" rather than only final answers. [verified] The abstract reports no inference-time-KG baseline at matched compute. [verified] This is channel (b): the KG shapes weights through RL reward.
- **Logically consistent LMs** (Calanzone, Teso, Vergari, 2409.13724, ICLR 2025) fine-tune with a semantic-loss-style objective against an external set of facts and rules, improving self-consistency and beating solver-delegation baselines in low-data regimes. [verified] This is a genuine representation-level use of a rule base (channel d without the re-check). See §2.
- **Hierarchy Transformers** (He, Yuan, Chen, Horrocks, 2401.11374, NeurIPS 2024) re-train LM encoders so the embedding space sits in a Poincaré ball, with clustering and centripetal losses derived from WordNet and SNOMED CT subsumption; they transfer to Schema.org, FoodOn and DOID. [verified] This is the cleanest "align representation geometry with ontology structure" result, though for encoders and subsumption only.
- **OG-RAG** (Sharma, Kumar, Li, 2412.15235, Dec 2024) grounds retrieval in a domain ontology via a hypergraph of ontology-grounded fact clusters. [verified] Retrieval only.

### 1.4 What this section establishes

1. Using an ontology to define or gate the action space is well established (GCR, KnowAgent, ontology-to-tools, MetaAct). Claiming it as new would be wrong. [inferred]
2. Using a KG or rule base to change *weights* exists in two forms: RL reward from KG paths (2601.15160) and semantic-loss fine-tuning (2409.13724). Neither uses epistemic statuses, scoped rules or typed counterexamples. [inferred]
3. No paper found combines (A) an ontology that defines the action space with (B) typed diagnostics as training targets and (C) a measured representation change, in one loop with matched-compute controls. [inferred; absence claims are limited by search coverage]


## 2. Neurosymbolic training where symbolic feedback shapes representations

### 2.1 Semantic loss and its successors (channel d: a differentiable surrogate of the constraint)

- **Semantic loss** (Xu et al., 1711.11157) penalises the probability mass a network puts on assignments that violate a propositional constraint, computed exactly via knowledge compilation. [verified title; mechanism from memory, inferred] **Semantic Probabilistic Layers** (Ahmed et al., 2206.00426) go further and restrict the output distribution's support to constraint-satisfying solutions while remaining trainable by maximum likelihood. [verified]
- **Pseudo-semantic loss** (Ahmed, Chang, Van den Broeck, 2312.03905) extends this to autoregressive models: the exact constraint likelihood is #P-hard, so it is optimised under a pseudolikelihood approximation centred on a model sample. [verified] This is the technical bridge from classical semantic loss to LLMs.
- **Logically consistent LMs** (2409.13724, ICLR 2025): the semantic-loss family applied to LLM fine-tuning against facts and rules (see §1.3). Tested on small models; the search summary names Macaw-large and LLaMA 2 7B. [verified mechanism; model names inferred]
- **ModelLog** (Richardson et al., 2609.13520, Sep 2026) specifies evaluation targets as symbolic constraints over token-level predictions, and notes the resulting scores can be read as losses "whose gradients reflect logical strength, informativeness, and variable-level sensitivity". [verified] It is framed as evaluation, not as a training recipe. [verified]
- **Casper** (Konathala, Andolfi, Giunchiglia, 2611.33527, Nov 2026) is a differentiable layer that projects predictions onto the constraint-feasible region in closed form, guaranteeing validity at scale (MNIST arithmetic to 1024 digits, Sudoku, 30×30 Warcraft). [verified] A hard-guarantee layer, i.e. a *differentiable filter*.
- **Logic Tensor Networks** (Badreddine et al., 2012.13635) make first-order "Real Logic" differentiable via fuzzy semantics. [verified] **ULLER** (van Krieken et al., 2405.00532) proposes one first-order language with classical, fuzzy and probabilistic semantics to unify NeSy frameworks. [verified] No 2025–26 LTN result on LLM reasoning was found. [inferred]

### 2.2 DeepProbLog and Scallop successors

- Lineage: **DeepProbLog** (1805.10872) → **Scallop** (Li, Huang, Naik, 2304.04812; Datalog with recursion, aggregation, negation, differentiable via provenance semirings) [verified] → **Dolphin** (Naik et al., 2410.03348; symbolic execution on CPU, vectorised probabilistic computation on GPU, 1.71×–62× faster than baselines, converges where Scallop, ISED and IndeCateR+ time out on complex benchmarks) [verified] → **Lobster** (Biberstein et al., 2503.21937; Datalog compiled to GPU via an intermediate language APM, discrete, probabilistic and differentiable modes) [verified]. **KLay** (Maene et al., 2410.11415) parallelises arithmetic circuits on GPUs. [verified]
- The whole line is about making *exact* differentiable reasoning scale. Its benchmarks are perception-plus-reasoning tasks (MNIST sums, pathfinding, video), not LLM reasoning over large rule bases. [inferred from abstracts] A targeted search found no work that fine-tunes an LLM through Scallop/DeepProbLog-style exact inference. [inferred; absence claim]
- For Ananta: these frameworks fit when the symbolic program is fixed and small and the neural part produces *probabilities over its inputs*. The RLS checker is the reverse: the neural part produces a *certificate* that an exact checker accepts or rejects. Differentiable logic programming is the wrong tool for that interface; SLEB digest channels (a)–(c) are the right ones. [inferred]

### 2.3 The central failure mode: reasoning shortcuts

This literature is the most important for the lead's claim that symbolic verification "refines internal representations".

- **Reasoning shortcuts** (Marconato et al., 2305.19951): NeSy models can satisfy the symbolic knowledge by exploiting unintended concept semantics. [verified] **rsbench** (Bortolotti et al., 2406.10368) benchmarks the effect and finds that predictors "can solve the downstream reasoning task without associating the correct concepts". [verified] **BEARS** (2402.12240) links shortcuts to concept overconfidence and says the only trustworthy mitigation is costly dense concept supervision. [verified]
- **Constraint-based analysis of shortcuts** (Takemura, Inoue, Nishino, 2604.23377, Apr 2026) formalises shortcut-freeness as unique determination of the concept mapping by the constraints, gives a sound and complete ASP check, and a greedy repair that *augments the constraint set*, converging in at most k iterations for k alternative valid mappings. [verified] This is directly relevant: a typed counterexample that separates two valid mappings is exactly what such a repair adds.
- **Independence assumption** (van Krieken et al., 2404.08458): common NeSy losses bias conditionally independent networks toward overconfidence and are non-convex with disconnected minima. [verified]
- **Implication.** Satisfying a symbolic constraint at the output says nothing about whether internal concepts are right. Any claim that verification "refined representations" has to be measured at the representation (probe or intervention) level and on held-out structure, not by task accuracy alone. [inferred]

### 2.4 Verifier diagnostics as auxiliary prediction targets (channel c)

This is the most direct prior art for RLS digest M1's "auxiliary head that predicts the checker's rule ID or residual sign".

- **Formal Theorem Proving with Lean World Models** (Milikic et al., 2612.34760, 21 Dec 2026, stated ICLR 2027) trains Qwen3 4B/8B provers to predict Lean's goal states and error messages alongside proof steps, then GRPO. After GRPO the 8B world-model prover reaches 75.54% mean pass@32 on miniF2F and 16.35% on ProofNet against 70.36% and 13.93% for a standard prover through the same stages, and flags attempts Lean would reject with 98.5% precision (miniF2F). [verified] The comparison changes the whole target format, not only an auxiliary loss, and the abstract does not say compute was matched. [verified] This is the single most relevant paper for the lead's idea and appeared one day before this survey.
- **Teaching LLMs Program Semantics via Symbolic Execution Traces** (Bayer et al., 2605.06184, May 2026): continued pretraining of Qwen3-8B on ~3,000 Soteria symbolic-execution bug traces improves C violation detection by over 17 points, and trace training and chain-of-thought are "superadditive: neither alone provides meaningful" gains. [verified] Evidence that verifier artifacts used as *training data* change what the model can do with its reasoning.
- **CWM** (FAIR CodeGen, 2510.02387): a 32B model mid-trained on observation–action trajectories from Python execution and agentic environments to build a code world model. [verified] **SemCoder** (Ding et al., 2406.01006) trains on execution-semantics reasoning. [verified]
- **Probe log-loss as an auxiliary objective** (Yuchi, Du, Eisner, 2602.07812, Feb 2026): hidden states linearly encode numeral magnitudes and their ranking (>90% probe accuracy) while verbal ranking is 50–70%; adding the probe's log-loss during fine-tuning gives +3.22% verbalized accuracy. [verified] A small but clean demonstration that supervising an internal representation with a symbolic quantity changes behaviour.
- **Hidden-Align** (Wang et al., 2606.03234, Jun 2026): an auxiliary loss aligning last-layer hidden states of *verified-correct* rollouts at the anchor token during RLVR, +3.8/+6.2/+5.4 points average pass@1 over DAPO on Qwen3-1.7B/4B/14B across eight math benchmarks, zero inference overhead. [verified] Channel (a)+(c): the verifier chooses which states to align. It uses only a correctness bit, not typed diagnostics.
- DeepSeek-Prover-V1.5 (2408.08152) used Lean feedback for RL ("RLPAF") and MCTS; the search summary credits it with tactic-state comments as an auxiliary training target. [verified for RLPAF; tactic-state detail inferred]

### 2.5 Aligning representation geometry with symbolic structure

- **Hierarchy Transformers** (2401.11374): subsumption hierarchies imposed on encoder geometry via hyperbolic losses. [verified]
- **Shared logical subspace** (Fang, Thai, Lei, 2604.19716, Apr 2026): CCA on paired residual activations from natural-language and symbolic reasoning chains finds a shared subspace; training-free steering along it gives up to +11 points on four logic benchmarks with out-of-domain generalisation. [verified]
- **Implicit discrete state representations** (Chen et al., 2407.11421): models form internal symbolic states for multi-addend sums, and these states are lossy. [verified]
- **Neurosymbolic vector encoding of hidden states** (Dhanraj, Eliasmith, 2502.01657): encode hidden states into neurosymbolic vectors, compute there, decode and merge; 15.4× more problems solved than CoT or LoRA SFT on a suite of numerical tasks. [verified]
- **Caution: probes are weak instruments.** Subhnil et al. (2610.22046, Oct 2026) find that no tested hidden-state probe locates the failing reasoning step better than a rule using only trace length, and that two probe designs over the same states give opposite orderings of failure types. [verified] So "the representation changed" must be shown by intervention or held-out transfer, not by a single probe.

### 2.6 What this section establishes

1. Typed verifier output used as a *prediction target* is now demonstrated for Lean (2612.34760) and symbolic execution (2605.06184), with gains of roughly 2–5 points (Lean) and 17 points (violation detection). Neither isolates the auxiliary objective at matched compute. [verified numbers; gap inferred]
2. Supervising internal states with symbolic quantities works at small scale (2602.07812, 2606.03234, 2401.11374). [verified]
3. Reasoning shortcuts mean constraint satisfaction can coexist with wrong internal concepts; the fix is more discriminating constraints (2604.23377) or concept supervision (2402.12240). Typed counterexamples are a natural source of discriminating constraints. [inferred]
4. Exact differentiable logic (Scallop line) has scaled on GPUs but has not been connected to LLM proof or certificate generation. [inferred]

## 3. Formal mathematics knowledge graphs and lemma libraries

### 3.1 The two named papers

**TheoremGraph: Bridging Formal and Informal Mathematics.** Kurgan, Wang, Leonen, Szeto, Alexander, Remizov and 3 more (9 authors). arXiv [2606.25363](https://arxiv.org/abs/2606.25363), v1 24 Jun 2026. [verified: ID, title, authors, date, abstract]
- A statement-level dependency graph across informal and formal mathematics. Informal side: 11.7M theorem-like environments parsed from math arXiv, 18.3M *candidate* dependencies, each labelled with the extractor that proposed it "so downstream users can trade coverage for precision". [verified]
- Formal side: **LeanGraph**, an elaborator-level Lean 4 extractor giving 388,105 declaration nodes and 11.3M typed edges across 25 Lean projects. [verified]
- Cross-links via embeddings of generated natural-language "slogans": an LLM judge accepts 47,952 matches above a 0.8 cosine floor; acceptance rises from 48% across the floor to 87% in the ≥0.9 tier. [verified]
- Formal concept retrieval: name-and-signature representation plus graph expansion reaches Recall@10 0.775 vs 0.780 for LeanSearch v2's reranked pipeline, without an LM reranker. [verified]
- Released as dataset, extractors, HTTP API and MCP interface. [verified]
- **Relevance.** TheoremGraph is the clearest 2026 example of *provenance-labelled edges*: an informal edge carries which extractor produced it, a formal edge is elaborator-certified. That is a two-level epistemic status (candidate vs checked) on edges, the same distinction RLS digest M2 makes with CONJECTURE/HEURISTIC vs THEOREM. It does not record refutations or scope, and it is a retrieval resource, not a training signal. [inferred]

**The Equational Theories Project.** Bolan, Breitner, Brox, Carlini, Carneiro, van Doorn and 28 more (34 authors). arXiv [2512.07087](https://arxiv.org/abs/2512.07087), v1 8 Dec 2025. [verified: ID, title, first authors, date, abstract]
- Determined all 22,028,942 edges of the implication graph among the 4,694 simplest equational laws on magmas, by human and automated proofs validated in Lean; found new magma constructions and studied the finite-magma restriction. [verified]
- Full-text details are in the companion survey (`self-learning.md` §5): only 10,657 true implications needed direct proofs, the rest by transitivity and duality; magmas of size ≤4 refute 96.3% of false implications; LLMs were of "fairly limited" use; a Prover9 quantifier-scope error once produced false proofs; Lean checks a generating set and closure is computed outside Lean. [verified there from full text, not re-read here]
- **Relevance.** The ETP is the best existing example of the ontology the lead wants, at small scale: every edge has a *status* (implication proved, or anti-implication refuted by an explicit finite magma), the refutations are *typed counterexamples* that can be re-checked, closure rules (transitivity, duality) are *scoped inference rules*, and two independent pipelines (ATP output and Lean replay) caught a checker-input bug. It was built for mathematics, not as a training loop. [inferred]

### 3.2 Dependency graphs as retrieval structure

- **The Network Structure of Mathlib** (Li, Peng, Severini, 2604.24797, Apr 2026): 308,129 declarations, 8.4M edges, 7,563 modules; human namespace taxonomies diverge from logical structure (50.9% cross-namespace coupling), developers use a median 1.6% of imported scope, and centrality tracks language infrastructure rather than mathematical relevance. [verified] Lesson: a raw dependency graph is not a semantic ontology; edges synthesised by the compiler dominate.
- **Textual + structural premise selection** (Petrovčič et al., 2510.23637): R-GCN over a heterogeneous Mathlib dependency graph, >25% over ReProver on retrieval metrics. [verified]
- **LeanGraphSearch** (Xu et al., 2610.22339, Oct 2026): relevance propagated along forward dependencies, up to +12% recall over the strongest baseline. [verified]
- **DAPS** (Chen et al., 2610.41536, Oct 2026): dependency-aware premise selection trained on typed, multi-level Mathlib dependencies plus 3,805 curated informal+formal nodes mined from 53 Lean Blueprint projects; targets newly contributed, rarely used lemmas. [verified]
- **Graph2Tac** (Blaauwbroek et al., 2401.02949): a GNN that builds representations for *new* definitions online from the definitional graph; 1.5× more theorems over an offline baseline, and a k-NN online solver 1.72×. [verified] This is the most direct precedent for "the library's graph structure shapes the model's representation of a new entry".
- **Rango** (Thompson et al., 2412.14063): adaptive retrieval of proofs and lemmas for Coq. [verified]

### 3.3 Growing libraries and lemma conjecturing

- **LeanAgent** (Kumarappan et al., 2410.06209): lifelong learning across 23 Lean repositories with a curriculum and a dynamic database; proves 155 previously unproved theorems, reports stability and backward transfer. [verified]
- **Lemmanaid** (Alhessi et al., 2504.04942): neuro-symbolic lemma conjecturing (LLM proposes templates, symbolic engine fills them); 50% (HOL) / 29% (AFP) of gold lemmas with a 6.7B backend, outperforming neural-only and symbolic-only. [verified]
- **LLM Library Learning Fails** (Berlot-Attwell, Rudzicz, Si, 2504.03048): no direct reuse of LEGO-Prover's learned lemmas, evidence against soft reuse, and gains vanish once compute is accounted for. [verified] The library-utility bar in RLS digest M6 exists because of this paper.

### 3.4 What this section establishes

1. Large formal dependency graphs exist (TheoremGraph/LeanGraph, Mathlib network, DAPS). They help retrieval (+12% to +25%). None stores *epistemic status, scope, or refutations* as first-class fields except the ETP, which is a closed, finite domain. [verified numbers; status claim inferred]
2. The best positive evidence for library structure shaping representations is Graph2Tac (online definition embeddings). The best negative evidence is the LEGO-Prover audit. [verified]
3. A graph edge is not evidence. TheoremGraph's extractor labels and the Mathlib network analysis both show that most edges are candidates or infrastructure. An ontology that lets graph edges discharge obligations would be unsound (RLS digest M2: "A graph edge alone cannot discharge them"). [inferred]

## 4. Typed-feedback repair loops

### 4.1 Inference-time repair with verifier output (channel c, input side only)

- **Logic-LM** (Pan et al., 2305.12295): translate to a symbolic formulation, run a solver, and self-refine using solver error messages; +39.2% over standard prompting and +18.4% over CoT on average across five logic datasets. [verified] The template for "solver error as model input".
- **APOLLO** (Ospanov, Farnia, Yousefzadeh, 2505.05758): agents fix syntax errors, use Lean to localise mistakes, isolate failing sub-lemmas, call automated solvers and re-invoke the LLM per remaining goal; 84.9% on miniF2F among sub-8B models with sampling budget under 100, and Goedel-Prover-SFT from 25,600 samples to a few hundred. [verified]
- **Delta Prover** (Zhou et al., 2507.15225): reflective decomposition plus iterative proof repair with a Lean DSL; 95.9% on miniF2F-test without model specialisation and "a significantly stronger test-time scaling law" than Best-of-N. [verified]
- **VERITAS** (Acharya et al., 2606.19399, Jun 2026): feeds Lean error messages with positions, verified partial proofs and remaining goals back into search; 86.9% (Claude Haiku 5.5) and 82.8% (GPT-6 Luna) on miniF2F-test against 71.7% and 61.1% for Best-of-5, and more solves than three re-implemented feedback baselines at a third to a half of their search cost. [verified] The Best-of-5 baseline is not compute-matched to the full search. [inferred]
- **Fix, Not Just Resample** (Deng et al., 2610.26942, Oct 2026): per-step compiler-guided repair in Lean 4 beats sampling-only at every candidate budget K ∈ {1,3,5,8}, up to +32% relative (82 more theorems of 1,990), with most gain from the first repair and mainly on shallow tactic failures, not structural type errors. Repair "trades extra runtime for reachable proofs". [verified] Matched in *samples*, not in compute. [verified]
- **LORIS** (Li et al., 2605.17914, May 2026): checks the LLM's own step-by-step justification as first-order implications; an invalid implication pinpoints the flaw and becomes targeted feedback; 445/460 C loop-invariant programs (93.1%). [verified]
- **ConVer** (Pirzada et al., 2605.27051, May 2026): LLM-synthesised contracts refined in a CEGAR–CEGIS loop by ESBMC counterexamples via ICE learning; 82–96% on 45 Frama-C programs, 93–95% of converged programs in a single iteration. [verified]
- **SymDiag** (Cui et al., 2608.08786, Aug 2026): reframes verification as diagnosis with counterexamples, inconsistency witnesses and missing-premise indicators, and separates `TranslationError` from `ReasoningError`. [verified] This error taxonomy is close to the RLS digest's distinction between MALFORMED/INVALID and REFUTED.
- **CAIR** (Zhang et al., 2612.05356, Dec 2026): represents a draft as a claim DAG, routes a verification budget by expected error reduction per token, uses targeted counterexample probes, and regenerates only the failed claim's dependent subgraph; 76.4% macro accuracy with Qwen2.5-14B, +0.5 over Graph of Verification with 14% fewer tokens. [verified] A dependency-scoped repair, which is what an ontology with `depends_on` edges enables.

### 4.2 Does the *type* of feedback matter? The 2026 granularity results

The question the lead's design depends on: is a typed counterexample better than a bare error or a pass/fail bit, at equal cost?

- **Counterexamples as Feedback for Agent Self-Correction** (Badrinarayan, Parthasarathy, 2609.02892, Jul 2026): NL-to-regex, 30 tasks, four-turn budget. Diagnostic counterexample feedback solves 90%, against 17% zero-shot, 27% generic self-correction and **23% error-only** feedback. [verified] Small (30 tasks), but the only verified result with an explicit error-only arm.
- **VERIMED** (Hall, Eiers, 2605.13817, May 2026): concrete SMT counterexamples raise verified accuracy from 55.4% to 98.5% on a hemodialysis QA benchmark; "the usefulness of symbolic feedback depends on its granularity". [verified] The search summary adds self-repair 58.5% and requirement-only feedback 80.0%. [inferred: not in the abstract]
- **Evaluating Symbolic Feedback Granularity for LLM-Based Program Repair** (APR '26 workshop, ACM DOI 10.1145/3843776.3844675): five modalities from binary status to raw symbolic traces; counterexamples best; full traces add no gain over an actionable counterexample; a token-matched padding control explains only part of the gap. [inferred: search summary only; the ACM page returned 403]
- **Repair, Retry, and the Cost of Hindsight** (Li, Li, 2610.22698, Oct 2026): on hard miniF2F problems with Qwen3.6-27B and DeepSeek-Prover-V2-7B, showing a failed proof *reduces* success; adding the matching compiler error recovers the loss on Qwen; wrong-diagnostic controls are used; and 64-attempt sequential repair with correct diagnostics at equal token budget does not beat instruction-only resampling — "no tested one-step feedback condition establishes an advantage over instruction-only resampling". [verified]
- **Is Self-Repair a Silver Bullet?** (Olausson et al., 2306.09896): once repair cost is counted, gains are "often modest", vary by subset, and are sometimes absent; the bottleneck is feedback quality, and stronger feedback helps. [verified] **LLMs Cannot Self-Correct Reasoning Yet** (Huang et al., 2310.01798) and the **Kamoi et al. survey** (2406.01297) reach the same conclusion for *intrinsic* feedback. [verified]

**Reading.** Typed feedback helps at inference time when the feedback is *actionable and exact* — a counterexample that pins down the failure (regex witnesses, SMT models). Feedback that only says *where* something broke (a Lean error string) does not beat matched resampling for strong provers (2610.22698), and its gains concentrate on shallow errors (2610.26942). This sorts the RLS diagnostics into two kinds: `target.negative_at_point` and `partial.negative_residual` carry exact witnesses and belong to the first kind; `sos.identity_mismatch` without a residual is closer to a Lean error string. [inferred]

### 4.3 Training on repair data (channel c, target side)

- **APRIL** (Wang et al., 2602.02990, Feb 2026): 260,000 tuples of (erroneous proof, compiler feedback) → (corrected proof, natural-language diagnosis); a fine-tuned 4B model beats the strongest open-source baseline at single-shot repair. [verified] The search summary reports single-shot repair rising from 15.5% to 34.6% for Goedel-Prover-V2-8B after fine-tuning. [inferred]
- **Goedel-Prover-V2** (Lin et al., 2508.03613): expert iteration and RL with scaffolded data synthesis and verifier-guided self-correction; 32B reaches 88.1% pass@32 on miniF2F standard and 90.4% in self-correction mode; 8B at 84.6% beats DeepSeek-Prover-V2-671B at the same metric. [verified]
- **Leanabell-Prover-V2** (Ji et al., 2507.08649): RL over multi-turn verifier interactions with feedback-token masking; +3.2% and +2.0% pass@128 on miniF2F over two 7B bases. [verified]
- **Lean World Models** (2612.34760, §2.4): the strongest version, where the model learns to *predict* the feedback rather than only consume it. [verified]
- **Seed-Prover** (Chen et al., 2507.23726) refines lemma-style whole proofs with Lean feedback and self-summarisation; 78.1% of formalised past IMO problems, saturates miniF2F, over 50% on PutnamBench; 5 of 6 IMO 2025 problems. [verified for numbers; the "lemma-style" mechanism detail is inferred from the truncated abstract]

### 4.4 What this section establishes

1. Typed, *exact* counterexamples beat error-only feedback at small, matched budgets in three 2026 studies (regex, SMT requirements, program repair). [verified for two; one inferred]
2. For Lean provers, error-message repair does not beat matched resampling in the one study that matched tokens (2610.22698). [verified]
3. Training on repair or feedback-prediction data helps (APRIL, Goedel-V2, Lean World Models), but no paper separates "trained on typed feedback" from "trained on more verified data" at matched compute. [inferred]

## 5. Evidence: in-loop symbolic signals versus output filtering at matched compute

Three distinct comparisons get conflated. With an *exact* checker, "output filtering" means: sample, check, keep what passes (best-of-N or rejection sampling). The question is whether putting the same symbolic knowledge earlier — into decoding, into an iterative loop, or into the weights — beats spending the same compute on more samples plus the filter.

### 5.1 Inside decoding (masking) versus after decoding

- **Grammar-Aligned Decoding** (Park et al., 2405.21047): greedy constrained decoding distorts the distribution — outputs are grammatical but with likelihoods "not proportional" to the LLM's — and ASAp fixes this using prior samples. [verified]
- **Let Me Speak Freely?** (Tam et al., 2408.02442): stricter format constraints generally degrade reasoning. [verified] **Constrained Decoding: Harmful or Beneficial?** (Nguyen et al., 2610.35328, Oct 2026) re-examines this with causal ablations over 11 open models: apparent degradation "largely stems from non-equivalent prompting and output formats rather than from decoder-level masking"; validity constraints help, and reasoning constraints help when they enforce beneficial trajectories. [verified]
- **CRANE** (Banerjee et al., 2502.09061): strict grammar constraints can hinder reasoning; augmenting the grammar to permit free reasoning then constraining the answer gives up to +10 points on GSM-symbolic and FOLIO. [verified] **DCCD** (Reddy et al., 2603.03305): an unconstrained draft then draft-conditioned constrained decoding, up to +24 points (15.2% → 39.0% on GSM8K, 1B model); the cost of masking is framed as a KL "projection tax". [verified]
- **Structure snowballing** (Zhou, 2604.06066): forcing structured reflection via constrained decoding on Qwen3-8B did not improve self-correction and created formatting traps. [verified]
- **Reading.** A hard mask from an ontology is a projection, and projections cost probability mass where the model's distribution disagrees with the constraint. The benefit appears when the constraint removes invalid *answers* (validity) and the cost when it restricts *reasoning* the model has not learned to do inside the constraint. This is an argument for training the model toward the action space, not only masking it. [inferred]

### 5.2 Iterative feedback loops versus resampling with a filter

| Study | Feedback | Budget control | Result |
| --- | --- | --- | --- |
| Olausson et al. 2306.09896 | tests + self/other feedback | cost-matched | gains "often modest", sometimes none [verified] |
| Li & Li 2610.22698 | Lean error + failed proof | equal tokens, 64 attempts | no advantage over instruction-only resampling [verified] |
| Deng et al. 2610.26942 | Lean error → repair model | equal candidates K, not runtime | +up to 32% relative; adds runtime [verified] |
| VERITAS 2606.19399 | Lean errors, partial proofs, goals | vs feedback baselines by cost; Best-of-5 not matched | 86.9% vs 71.7% (BoN-5); ⅓–½ cost of feedback baselines [verified] |
| Delta Prover 2507.15225 | Lean reflection + repair | scaling curves vs BoN | "significantly stronger test-time scaling law" [verified] |
| A-CEGIS 2609.02892 | regex counterexamples | four-turn budget | 90% vs 23% error-only [verified] |
| ROC-n-reroll 2507.12399 | imperfect verifier | fixed compute | rejection sampling beats BoN; same limit at infinite compute; low-compute results do not predict high-compute [verified] |

**Reading.** At matched compute, iterative repair beats resampling when the feedback is an exact, actionable witness and the task is decomposable (regex, SMT, Lean subgoals with decomposition). Plain error-string repair on whole Lean proofs does not. ROC-n-reroll's second result also warns that low-budget comparisons cannot be extrapolated, which matches the companion survey's rule to report solve rate against checker calls out to large budgets. [inferred]

### 5.3 Symbolic signal in the weights versus at inference

- **Snell et al.** (2408.03314): compute-optimal test-time scaling beats best-of-N by over 4× efficiency and, FLOPs-matched, can beat a 14× larger model on problems where the base model has non-trivial success. [verified] This is the bar any training-time claim must clear: test-time compute with a good verifier is cheap and strong.
- **Process advantage verifiers** (Setlur et al., 2410.08146): progress-measuring process rewards give >8% accuracy and 1.5–5× compute efficiency in search over outcome reward models, and 5–6× sample efficiency in online RL. [verified] Dense, well-designed step signals beat outcome-only signals, both in search and in training. These are learned verifiers, not symbolic ones.
- **Matched-budget expert iteration vs step-level GRPO** (Braun, 2612.08936, Dec 2026): at equal generated search tokens, expert iteration on verified proofs and the best step-level GRPO reward solved nearly the same number of problems; GRPO led by 3.5 points at half budget; "each step-level reward we tested favoured a different unwanted habit"; single runs. [verified] Shaping the model with richer step signals did not beat imitating checked successes at full budget.
- **Lean World Models** (2612.34760): predicting feedback inside the model gives +5.2 points miniF2F pass@32 after GRPO, but compute matching is not stated. [verified]
- **Hidden-Align** (2606.03234): a representation-level loss on verified rollouts adds 3.8–6.2 points over DAPO "with zero overhead in both training and inference". [verified] The closest thing to a matched-compute demonstration that verifier-selected *representation* shaping beats the same RL without it — but its verifier gives one bit, not typed diagnostics.
- **Semantic-loss LLM fine-tuning** (2409.13724) beats external-solver pipelines in low-data regimes. [verified] The comparison is against a solver at inference, close in spirit to the question, but on factual consistency rather than proof search.

### 5.4 Verdict on the evidence

1. **No study found compares, at matched total compute, a model trained with typed symbolic diagnostics (or ontology-structured actions) against the same base model using the same checker only as an output filter with the saved compute spent on sampling.** [inferred; absence claim bounded by search coverage]
2. Indirect evidence is mixed: dense or representation-level verifier signals help in some settings (PAV, Hidden-Align, Lean World Models), but the only matched-token prover study found richer step rewards no better than expert iteration (2612.08936), and the only matched-token repair study found Lean diagnostics no better than resampling (2610.22698). [verified]
3. The strongest positive signal is for *exact counterexamples* as feedback, which is what RLS v1 already produces. [verified + inferred]

## 6. What is genuinely novel in the lead's idea, and how to test it

Everything in this section is synthesis. [inferred throughout, with citations pointing at the evidence]

### 6.1 Not novel (do not claim)

| Idea | Prior work |
| --- | --- |
| Ontology or KG defines or gates the action space | GCR 2410.13080, KnowAgent 2403.03101, ontology-to-tools 2602.03439, OntoPlan 2610.07649, MetaAct 2611.20655 |
| Rules learned or grown from execution feedback | MetaAct 2611.20655, OntoAct 2610.21983 |
| Verifier feedback inside the reasoning loop | Logic-LM 2305.12295, APOLLO 2505.05758, Delta Prover 2507.15225, VERITAS 2606.19399 |
| Verifier outcomes shaping weights | DeepSeek-Prover-V1.5 2408.08152, Goedel-Prover-V2 2508.03613, KG rewards 2601.15160, semantic loss 2409.13724 |
| Predicting verifier diagnostics as a training target | Lean World Models 2612.34760, APRIL 2602.02990, symbolic-execution traces 2605.06184 |
| Verified-state representation alignment | Hidden-Align 2606.03234 |
| Growing verified lemma library | LeanAgent 2410.06209, LEGO-Prover (and its audit 2504.03048) |
| Typed `Unknown` and status-aware action authorization | 2611.39555 |
| Statement graph with candidate vs checked edges | TheoremGraph 2606.25363; ETP 2512.07087 |

"Symbolic verification refines internal representations" is therefore *not* new as a slogan. Lean World Models (published the day before this survey) and Hidden-Align already do versions of it.

### 6.2 What survives as novel

1. **One object for action space, label space and knowledge base.** The scoped rule is the proposer's action, its precondition is the mask, its generated obligations are the checker's work items, its diagnostic codes are the auxiliary head's classes, and its epistemic status decides what may become a training label. Prior systems have one or two of these roles; none found has a single typed schema that does all of them.
2. **Status-aware learning.** Only THEOREM and REFUTED records (two-checker agreement) produce labels; CONJECTURE and HEURISTIC may only shape priors or search; UNKNOWN and RESOURCE_LIMIT are masked. Existing RL-from-verifier pipelines have a pass/fail reward and no notion of epistemic status in the training data; 2611.39555 does this for action authorization, not for learning.
3. **Counterexamples as discriminating training signal against reasoning shortcuts.** The NeSy shortcut literature repairs shortcuts by adding constraints (2604.23377) or concept supervision (2402.12240). Using the checker's exact counterexamples to build contrastive pairs that separate *near-miss* certificates in representation space — and measuring shortcut-freeness on the proposer — has not been found.
4. **Exact, cheap checker in a domain with exact witnesses.** SOS certificates and rational counterexamples give the "actionable exact witness" feedback that §4.2 found effective, at negligible check cost — unlike Lean error strings. This is an advantage of the domain, not a method contribution, but it makes the test sharper.

### 6.3 The strongest falsifiable claim

> **Claim.** At equal total compute (training FLOPs + generated tokens + checker calls), a proposer trained with (i) scoped-rule actions, (ii) an auxiliary head predicting typed checker diagnostics, and (iii) status-aware labels solves more held-out-family goals, at every checker-call budget from 1 to 1,024, than the same base trained by expert iteration on pass/fail outcomes and deployed with the same exact checker as an output filter — and the gain disappears when the diagnostics are replaced by wrong-but-well-formed diagnostics.

It is falsified if: the filter baseline matches or beats it at any budget in the range with the paired 95% interval including zero; or the wrong-diagnostic control keeps most of the gain (meaning the benefit is extra training, not typed content); or the gain is confined to in-distribution families.

A secondary, representation-level claim, falsified the same way: hidden states of the trained proposer predict the checker's rule ID *before* the call (linear probe on held-out families) better than the baseline's, and ablating that probe subspace removes most of the solve-rate gain. §2.5's probe caution (2610.22046) is why ablation, not probe accuracy, is the test.

### 6.4 The experiment

**Domain.** RLS v1 fragment: ∀x∈ℝⁿ p(x) ≥ 0 over ℚ, with the `proof.py` rule set (`sq`, `const`, `scale`, `add`, `mul`, `lemma`, `cancel`) as the action space. Held-out *families* (new variable counts, degrees, factor structures), not held-out instances. Library frozen at evaluation, test-target dependencies excluded transitively (companion survey §9.9).

**Arms** (same base model, same data budget, three seeds each):

| Arm | Training signal | Inference |
| --- | --- | --- |
| F0 | none | sample + exact filter |
| F1 | expert iteration on pass/fail | sample + exact filter |
| R1 | F1 | repair loop with typed diagnostics as input |
| T1 | F1 + auxiliary head predicting diagnostic class / residual sign / failing obligation | sample + filter |
| T2 | T1 + scoped-rule action space with precondition masks + status-aware labels | sample + filter |
| T2+R | T2 | repair loop |
| C-wrong | T2 with diagnostics from a different problem (well-formed) | sample + filter |
| C-shuffle | T2 with rule IDs permuted consistently | sample + filter |

**Compute accounting.** Training FLOPs converted into equivalent inference samples at the measured cost per sample; the filter arms receive that many extra samples. Report solve rate vs checker calls on a log axis from 1 to 1,024 (ROC-n-reroll 2507.12399: low-budget results do not extrapolate).

**Statistics.** Per-problem paired bootstrap across arms; three seeds minimum; report intervals, not best seeds (companion survey §7).

**Mechanism checks.** (a) Probe for diagnostic class before the call, on held-out families. (b) Subspace ablation of that probe direction in T2 at inference. (c) Shortcut test: pairs of certificates that differ only in one weight sign or one square term; does the representation separate them? (d) False-accept canaries and two-checker disagreement rate must stay at zero (RLS digest M10, M11).

**Decision rule.** Pursue representation-level integration only if T1 or T2 beats F1+filter at matched compute with C-wrong failing to reproduce the gain. If R1 matches T2, the symbolic signal belongs at inference only and the "refine representations" claim should be dropped.

### 6.5 Recommended ontology schema

Use a typed, content-addressed record store (JSON/dataclasses in `src/ananta/rls/ontology.py`), not OWL as the primary form. The checker is exact algebra, not description-logic subsumption, and the precedents that worked (ETP's implication graph, LeanGraph's typed edges) are typed graphs with external checkers. Export to RDF later if an external consumer needs it. [inferred]

```text
Statement   id = sha256(canonical form, assumptions, language version)
            language: "rls.poly_nonneg.v1" | later "lean4"
            body, free_vars, assumptions[]          # assumptions are Statements
Rule        id, version
            input_type, params_schema               # the action's argument types
            preconditions[]: executable predicates  # e.g. weight >= 0; multiplier > 0 and exact quotient
            transformation: function id
            generates: ObligationTemplate[]         # e.g. scale(w) ⇒ obligation w ≥ 0
            scope: {grammar, bounds, domain_assumptions}
            soundness_ref: Lean lemma id | reviewed-argument id
            status                                  # KERNEL_AXIOM only by human review
Action      (rule_id, rule_version, bindings)       # the proposer's output unit
Obligation  id, parent_goal, generated_by (rule, path), statement
Evidence    kind: certificate | proof_tree | counterexample | partial
            payload, checker_runs[]
CheckerRun  checker: "rls.exact.v1" | "lean.replay" ; version ; verdict
            verdict ∈ {PROVED, REFUTED, UNKNOWN}
            status  ∈ {CHECKED, INVALID, INCOMPLETE, MALFORMED, RESOURCE_LIMIT}
Diagnostic  rule_code (closed, versioned enum, e.g. sos.negative_weight,
            partial.negative_residual, target.negative_at_point, proof.bad_substitution)
            obligation_id, tree_path
            witness: residual polynomial | rational point with value | none
            actionable: bool                         # true iff witness re-checks
Record      statement_id, status, scope, provenance, evidence_ids[], depends_on[]
            status ∈ {KERNEL_AXIOM, THEOREM, CONJECTURE, REFUTED, OBSERVATION, HEURISTIC}
            stale: bool                              # set when a premise/rule/checker version changes
Relation    depends_on | instantiates | generalizes | refutes | scoped_by
            backed_by: evidence id | none            # unbacked edges are advisory only
```

**Use policy by status** (the part that makes the ontology part of learning rather than a filter):

| Status | Discharges obligations | Training label | Action available | Prior / ranking |
| --- | --- | --- | --- | --- |
| KERNEL_AXIOM | yes | — | yes (as rule) | — |
| THEOREM (both checkers agree, not stale) | yes | positive | yes (as `lemma` action) | yes |
| REFUTED (re-checked counterexample) | no | negative, with witness | no | yes (avoid) |
| CONJECTURE | no | none | no | yes |
| OBSERVATION | no | none | no | yes |
| HEURISTIC | no | none | no | search only |
| UNKNOWN / RESOURCE_LIMIT (run level) | no | masked | — | — |

Three rules keep it sound: only checked records discharge obligations; a relation without backing evidence never discharges anything; and any disagreement between the two checkers halts admission and training (RLS digest M10).

## 7. Gaps and unverified items

- The APR '26 feedback-granularity paper (ACM DOI 10.1145/3843776.3844675) could not be opened (HTTP 403); its claims here come from a search summary. [inferred]
- Full texts were not read for this survey; mechanism details beyond the abstracts are marked [inferred]. Lean World Models (2612.34760) and Repair, Retry (2610.22698) should be read in full before the experiment is designed, because they are the closest prior art and the closest negative result.
- Absence claims ("no study found…") rest on standard and extended web searches plus arXiv metadata checks on 2026-12-22. They are the most likely statements here to be wrong.
- No work was replicated. All numbers are authors' reports.
