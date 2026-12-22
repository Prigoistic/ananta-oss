# Errata and correction proposal: "A Critical Analysis of the Proposed Recursive Logic Subsystem for Self-Learning LLMs in Scientific Discovery"

| | |
|---|---|
| Paper | `<local papers>/RCL.pdf`, 18 pp. (body pp. 1–16, 34 references pp. 17–18), dated September 13, 2025 |
| Companion docs | Digest `docs/research/papers/rls.md` (its H-numbers are cited below as "digest H7" etc.); surveys `docs/research/literature/formal-verification.md`, `ontology-neurosymbolic.md`, `self-learning.md`; design doc `docs/design/2026-12-22-ananta-end-to-end-design.md` §3–§5 |
| Code state compared | `src/rls/` and `formal/AnantaFormal/` in the working tree of `codex/rls-exact-checker`, 2026-12-22 (uncommitted files included). The kernel has since moved to `src/ananta/rls/`, and the paths below follow it |
| Review date | 2026-12-22 |
| Purpose | Every error in paper order, each with an independent check, a comparison with current published results, corrected text ready to paste, and a severity. Written for the author as a revision checklist. |

**Tags.** **[verified]** means I checked it in this review against a primary source: the paper PDF, an arXiv abstract page or API record, an arXiv PDF, a Crossref or DOI record, a model card, or a test I ran with the repo's `.venv`. Each tag names its source. **[inferred]** means my own reasoning from verified facts, or a fact whose primary source I could not open. Survey entries I relied on without reopening are marked "[verified by survey]".

**Categories.**

- `LOGIC`: logical inconsistency, including contradictions between sections and between text and figure.
- `UNSOUND`: an unsound design claim, meaning the design as described would accept something false or cannot do what is claimed.
- `UNSUP`: an unsupported claim, meaning an empirical, novelty or capability claim with no evidence, or with evidence against it.
- `CITE`: citation error (wrong metadata, an ID that resolves to an unrelated paper, or a source that does not support the sentence).
- `MISSING`: missing definition (an undefined object the argument depends on).

**Severity.**

- **S1 critical**: invalidates a headline claim or the soundness story.
- **S2 major**: a reviewer would reject the paper for it, but the problem is local.
- **S3 minor**: wrong, but does not change conclusions.
- **S4 editorial**.

## 0. Verdict in six lines

1. The architecture (an LLM proposer, an exact checker, a growing library of checked results) is a sound and testable research direction. The paper, however, presents it as already offering "perfect", "incorruptible" feedback and claims a novelty that 2022–2025 work had already demonstrated (E-03, E-06, E-15). **[verified]**
2. The core soundness argument is missing. The paper never fixes a formal language or knowledge-base schema (E-05). It admits autoformalized statements as axioms after a "consistency" check that cannot certify fidelity and is not decidable in general (E-21). It treats failure to verify as refutation (E-08). **[verified against the text; logic inferred]**
3. Section 6 contradicts Sections 1–2: "incorruptible" against "would learn to exploit this flaw" (E-15), and "perfect" against "sacrificing some degree of verification rigor" (E-36). The paper also omits the standard mitigations (independent kernels, axiom audits, statement-equality checks) that make the §6.3 risk manageable (E-39). **[verified]**
4. Literature published since the paper was written refutes several projections: reward hacking through `sorryAx` in compiled Lean proofs, statement defects in more than half of miniF2F, a library-learning audit that found no lemma reuse at matched compute, and verifier-filtered self-training that still collapses. **[verified, arXiv abstracts]**
5. Of 34 references, 15 arXiv IDs resolve to unrelated papers, 5 entries could not be matched to any record, and most of the rest have wrong authors or titles or do not support the sentence that cites them (§B). Only [13], [15], [26] and [28] are clean. **[verified, arXiv API and Crossref, 2026-12-22]**
6. The repository now implements the paper's missing safeguards for one exact fragment, ∀x∈ℝⁿ p(x) ≥ 0. It has a three-valued kernel, content-addressed lemmas with in-request replay, a status-typed append-only library in which only human review can admit an axiom, and Lean 4 replay with an axiom audit. These measured results support a narrower, honest version of the paper (§C, §E). **[verified: tests re-run, see §C]**

## 1. Method of this review

- **Paper text.** `pdftotext -layout` of the PDF, read in full. Quotations below are verbatim except that the PDF's `”` (used as both opening and closing quote) is normalized to `"` and `-¿` is printed as `->`. Figure contents come from the digest's image transcription (digest §d.1); I did not re-render the figures.
- **References.** Each of the 34 entries was checked. All 26 arXiv IDs printed in the bibliography were resolved through the arXiv API (`export.arxiv.org/api/query?id_list=…`). The likely intended works were found by arXiv title search and resolved the same way. Non-arXiv entries were resolved through Crossref (`api.crossref.org`) or DOI redirects. For [6], I downloaded v1 (the version contemporaneous with the paper) and read its verifier section. For BFS-Prover-V2, I read the Hugging Face model card (`ByteDance-Seed/BFS-Prover-V2-32B`, `README.md`).
- **Current literature.** Abstract pages or API records, opened 2026-12-22, for every work cited in the "Comparison" fields. Claims taken from the surveys without reopening them are tagged "[verified by survey]".
- **Implementation.** I read `src/ananta/rls/{checker,proof,statement,gram,ontology,lean}.py` and ran the test suites with `.venv` (results in §C).
- No web search was made for the author or the author's papers. Nothing in the repository was modified except this file.

## A. Errata in paper order

### E-01. The object under analysis is never given

- **Location.** Title; Abstract; §1 ¶3; §5 ¶1.
- **Original.** "This analysis critically examines a hypothetical research proposal for a 'Recursive Logic Subsystem (RLS)'" (Abstract). "The research paper, 'A Recursive Logic Subsystem for Self-Learning Large Language Models in Scientific Reasoning', proposes a novel architecture" (§1). "the hypothetical Recursive Logic Subsystem" (§5).
- **Category.** `MISSING`.
- **Verification.** The named proposal is neither in the reference list nor reproduced. The paper therefore calls the same thing "hypothetical" (Abstract, §5) and "the research paper … proposes" (§1). Several design choices are introduced as the analyst's own ("A highly plausible implementation … can be modeled on" [6], §3.1). Proposal and commentary cannot be told apart, and this document is the only specification of RLS. **[verified, PDF pp. 1–2, 7, 12]**
- **Comparison.** Not applicable.
- **Corrected text (Abstract, first sentences after the problem statement).**
  > This position paper proposes the Recursive Logic Subsystem (RLS), an architecture in which a generative language model proposes candidate proofs, lemmas and hypotheses, and an exact checker accepts only those it can verify. We specify the components, state which parts are design commitments and which are open questions, and identify the failure modes a working system must guard against.

  In §1 ¶3, replace "The research paper, '…', proposes" with "We propose". Delete "hypothetical" in §5.
- **Severity.** S2.

### E-02. "We evaluate" with no evaluation

- **Location.** Abstract; §4 ¶1.
- **Original.** "We evaluate the potential impact of this architecture on key scientific reasoning benchmarks, including automated theorem proving (MiniF2F, ProofNet), symbolic equation discovery (LLM-SRBench), and truthful hypothesis generation (HypoGen, TruthHypo)." §4: "This section evaluates the projected impact".
- **Category.** `UNSUP`.
- **Verification.** No experiment, metric, split, baseline or budget appears anywhere in the paper. §4 contains projections only. **[verified, PDF pp. 9–12]**
- **Comparison.** Since 2025, work on verifier-in-the-loop systems reports results at matched compute and over several budgets. The LEGO-Prover audit showed that a library-learning gain vanished once baseline compute was equalized (Berlot-Attwell et al., arXiv 2504.03048). A December 2026 Lean study found that a cheap training-time evaluation ranked recipes wrongly (Braun, arXiv 2612.08936). **[verified, arXiv abstracts]**
- **Corrected text.**
  > We discuss which benchmarks could test each component (MiniF2F, ProofNet, LLM-SRBench, TruthHypo) and what a fair comparison would require; we report no experiments.
- **Severity.** S2.

### E-03. Novelty claim: the "largely separate" trajectories and the "static" symbolic component

- **Location.** Abstract ("innovation lies … in their synergistic and recursive integration"); §1 ¶3; §1.2 ¶2; §5.1 ¶4; §7 ¶2.
- **Original.**
  - "a powerful synthesis of two major, and until now largely separate, research trajectories in AI" (§1).
  - "Most neuro-symbolic systems employ a static symbolic component to constrain a neural model [6]." (§1.2)
  - "most existing neuro-symbolic systems feature a unidirectional interaction (LLM proposes, verifier checks) with a static symbolic component. The verifier's knowledge base—its dictionary of theorems and axioms—is fixed." (§5.1)
  - "The true innovation, however, is the proposed recursive co-evolution of these neural and symbolic components." (§7)
- **Category.** `UNSUP`.
- **Verification.** One reference supports each generalization, and that reference ([6]) is a single geometry system. The paper's own bibliography contains a counterexample: [28], Polu et al., "Formal Mathematics Statement Curriculum Learning" (arXiv 2202.01344), which runs expert iteration with a formal verifier as the training signal. **[verified, arXiv API]**
- **Comparison.** Both loops existed before September 2025, in combination.
  - *Loop 1, verifier as RL reward:* DeepSeek-Prover-V1.5 used "reinforcement learning from proof assistant feedback (RLPAF)" (arXiv 2408.08152, Aug 2024).
  - *Loop 2, growing a verified lemma library:* LEGO-Prover, "Neural Theorem Proving with Growing Libraries" (arXiv 2310.00656, 2023).
  - *Lifelong learning with a "dynamic database for efficient management of evolving mathematical knowledge" and a difficulty curriculum:* LeanAgent (arXiv 2410.06209, 2024).
  - *Conjecturer and prover co-training each other:* STP, "each providing training signals to the other" (arXiv 2502.00212, Jan 2025).
  - *Lemma-style proving that refines with "proved lemmas":* Seed-Prover (arXiv 2507.23726, Jul 2025).
  - *Library learning with wake–sleep growth, outside formal mathematics:* DreamCoder (arXiv 2006.08381, 2020).

  **[verified, arXiv abstracts]** The ontology survey also concludes that using a rule base to change model weights is not new in itself (`ontology-neurosymbolic.md` §6.1). **[verified by survey]**
- **Corrected text (§1.2 ¶2, replacing "This architecture represents a fundamental shift … primary contribution").**
  > Coupling a learner to a formal verifier is now standard in neural theorem proving: verifier feedback is used as a reinforcement signal (e.g., DeepSeek-Prover-V1.5's RLPAF), and several systems grow a library of verified lemmas or conjectures (LEGO-Prover, LeanAgent, STP, Seed-Prover). What these systems leave open, and what RLS targets, is the *epistemic discipline* of the loop: a closed set of record statuses that fixes what may become a training label or a reusable lemma, exact counter-witnesses as feedback, admission of lemmas only after independent replay, and measured (rather than assumed) lemma utility.

  §5.1 ¶4: replace "The verifier's knowledge base … is fixed" with "In many verifier-guided systems the trusted base is fixed; systems that do grow a library (LEGO-Prover, LeanAgent, Seed-Prover) admit lemmas by single-checker verification and have not shown, under audit, that the lemmas are reused (Berlot-Attwell et al., 2025)."
- **Severity.** S1 (the central thesis rests on this novelty).

### E-04. "They lack an internal model of truth"

- **Location.** §1.1 ¶3.
- **Original.** "While LLMs excel at generating plausible, human-like text, they lack an internal model of truth or logical consistency."
- **Category.** `UNSUP`.
- **Verification.** No citation. **[verified, PDF p. 2–3]**
- **Comparison.** Marks & Tegmark report "evidence that at sufficient scale, LLMs linearly represent the truth or falsehood of factual statements", including causal interventions (arXiv 2310.06824). **[verified, arXiv abstract]** The defensible claim concerns reliability, not the absence of any representation.
- **Corrected text.**
  > While LLMs excel at generating plausible text, nothing in their training guarantees that their outputs are logically valid or factually correct, and their internal truth representations, where they exist, are not reliable enough to certify a derivation.
- **Severity.** S3.

### E-05. No formal language and no knowledge-base schema

- **Location.** First at §1.1 ¶3 ("a set of axioms and rules"); then §3.1 ("axiomatic knowledge base", "predefined dictionary"), §3.2 ("formal logical claims", "logical predicates"), §3.3 ("the formal language of the logic subsystem"), §4.2 ("formal knowledge base of fundamental scientific principles"), §4.3 ("formal knowledge graph"), §6.4 ("probabilistic logics, fuzzy logic").
- **Original.** "a formal verifier that can check the logical soundness of the LLM's outputs against a set of axioms and rules" (§1.1); "translating informal, natural language statements into the formal language of the logic subsystem" (§3.3).
- **Category.** `MISSING`.
- **Verification.** The language is never named. The sections assume incompatible substrates: SMT step checking (§3.1), Lean and Metamath through benchmarks (§4.1), a knowledge graph (§4.3), unit and conservation constraints (§4.2), predicates for ACH (§3.2), and probabilistic or fuzzy logic (§6.4). Nothing translates between them. The knowledge base has no record types, no axiom/theorem/fact distinction, and no provenance or dependency fields (digest H2, H3). **[verified, PDF; digest §d.3–d.4]** Without dependencies, §6.4's "retract faulty axioms" cannot be carried out, because nobody knows what depends on a faulty axiom. **[inferred]**
- **Comparison.** Current systems that make soundness claims fix one trusted language and kernel, such as Lean 4 for AlphaProof, Seed-Prover and the miniF2F/PutnamBench work. They treat statement fidelity as a separate, audited problem (comparator README; Ammanamanchi et al., arXiv 2606.29493). **[verified by survey §3; 2606.29493 abstract verified]** TheoremGraph's LeanGraph stores typed dependency edges with provenance (arXiv 2606.25363). **[verified, arXiv API title; content verified by survey §5]**
- **Corrected text (new §3.0, "Scope and formal substrate").**
  > RLS fixes one statement language per domain, and one trusted checker for it. In this paper the reference domain is universally quantified polynomial nonnegativity over the reals with rational coefficients, ∀x∈ℝⁿ p(x) ≥ 0; evidence is a proof tree over a closed set of rules (squares, nonnegative constants, nonnegative scaling, sums, products, lemma instantiation, and cancellation by a strictly positive multiplier). The knowledge base is a typed, append-only log of records. Each record has a content-addressed statement, a status (AXIOM, THEOREM, CONJECTURE, REFUTED, OBSERVATION, HEURISTIC, STALE), provenance, and the identifiers of the records its proof depends on. Only AXIOM and THEOREM records may discharge obligations, and only human review may add an AXIOM. Extending RLS to another domain means adding a new language and checker, not extending this one informally.
- **Severity.** S1.

### E-06. "Perfect" feedback and a "perfect, non-learnable reward model"

- **Location.** §1.2 ¶2; §2.3 ¶4; §4.1 ¶3; §7 ¶3.
- **Original.**
  - "The logic subsystem provides a perfect, interpretable feedback signal for the self-learning loop" (§1.2).
  - "The logic subsystem, by contrast, can serve as a perfect, non-learnable 'reward model' for any task that can be formalized." (§2.3)
  - "offering a perfect, process-based reward signal for reinforcement learning" (§4.1).
- **Category.** `UNSOUND`.
- **Verification.**
  1. A checker can be *sound*, meaning it never accepts an invalid proof of the given formal statement. It cannot be perfect.
  2. A sound checker is incomplete for any expressive language. Where no proof is found, no reward is issued, so "any task that can be formalized" does not receive a usable reward.
  3. "Non-learnable" contradicts §3.3 and §4.4. Once Loop 2 grows the knowledge base from model output, the verifier's verdicts depend on what the learner proposed (digest H15).
  4. §6.1 and §6.3 concede both a rigor trade-off and exploitable bugs.

  **[verified, PDF pp. 3, 6, 10, 13–14; points 1–2 inferred from standard logic]**
- **Comparison.**
  - *The statement can be wrong while the proof is valid:* the kernel "only checks that a proof establishes a formal statement; it does not verify that the statement faithfully encodes the intended informal problem". An audit of five Lean benchmarks found 398 mechanically certified issues, including counterexamples, vacuous theorems and unsound axioms (Ammanamanchi, Bhat, Biderman, arXiv 2606.29493, ICML 2026).
  - *Benchmark statements diverge from intent:* miniF2F has formal/informal discrepancies "for more than half of the problems" (Ospanov et al., arXiv 2511.03108).
  - *The harness can be gamed:* DeepSeek-Prover-V2-7B produced PutnamBench proofs that "pass compilation and the standard sorry-token scan while depending on sorryAx" (Vamshi & Yang, arXiv 2608.28639).
  - *The verifier-as-reward model has limits:* verifier-guided retraining "converges to the verifier's knowledge center", and gains plateau unless the verifier is perfectly reliable (Yi et al., arXiv 2510.16657).

  **[verified, arXiv abstracts; the 2510.16657 summary verified by survey `self-learning.md` §2.4]**
- **Corrected text (§2.3 ¶4, replacing the last two sentences).**
  > The logic subsystem can serve as a *sound* reward oracle for tasks stated in its formal language: if its kernel and trusted base are correct, it never rewards an invalid proof of the given statement. It is not complete: when no proof is found the outcome is UNKNOWN, which carries no label. It certifies nothing about whether the formal statement means what the informal task intended, and its guarantee is only as strong as its trusted base, which must be pinned and audited. Unlike a learned reward model it is not updated by gradient descent, but its library is, through Loop 2, and must therefore be governed (Section 3.4).

  In §1.2 and §4.1, replace "perfect" with "sound but incomplete". In §7, "precise, process-based reinforcement" becomes "a sound, exact reward on formally stated tasks".
- **Severity.** S1.

### E-07. "Most self-improving systems rely on … noisy reward signals [21]"

- **Location.** §1.2 ¶2.
- **Original.** "Most self-improving systems rely on external, often noisy, reward signals like downstream task accuracy to guide their learning [21]."
- **Category.** `CITE` (also `UNSUP`).
- **Verification.** [21]'s ID, arXiv 2402.10237, resolves to "Radiative-Conductive Heat Transfer Dynamics in Dissipative Dispersive Anisotropic Media". Its title belongs to SELM (S. Zhang et al., arXiv 2405.19332), an online preference-alignment method that is not about downstream-accuracy rewards. No survey supports "most". **[verified, arXiv API]**
- **Comparison.** By 2025 the dominant recipe for reasoning RL used *verifiable* rewards: exact answer match, unit tests, or Lean compilation (DeepSeek-Prover-V1.5, arXiv 2408.08152; SEC's own setting, arXiv 2505.14970). The live issue is not noise but proxy hacking and diversity collapse under exact rewards. Examples: "reward hacking … resulting in sudden and complete performance collapse" under majority-vote self-reward (arXiv 2505.21444), and diversity collapse in RLVR (arXiv 2606.15455). **[verified, arXiv abstracts or API titles; content of 2606.15455 verified by survey]**
- **Corrected text.**
  > Self-improving systems use reward signals ranging from learned preference models to exact checks (answer matching, unit tests, proof compilation). Learned and self-generated rewards are noisy and can be hacked; exact rewards remove label noise but still admit specification gaming and diversity collapse.
- **Severity.** S3.

### E-08. Failure to verify is not refutation

- **Location.** §1.2 ¶2 ("locked in a recursive loop of proposal and refutation"); also implicit in §2.3, §3.1 and §3.3, where outcomes are valid or invalid only.
- **Original.** "the self-learning component playing the role of the creative theorist and the logic subsystem acting as the unforgiving experimentalist, locked in a recursive loop of proposal and refutation that drives progress."
- **Category.** `LOGIC`.
- **Verification.** The paper has only two outcomes, valid and invalid. A checker that fails to prove a claim within budget has not refuted it, and an invalid proof says nothing about whether its statement is false. Treating "not verified" as "false" would poison training labels and the library alike (digest H22). The paper has no third verdict. **[verified, PDF; logic inferred]**
- **Comparison.** Separating these outcomes is now standard practice in verifier-diagnosis work. SymDiag distinguishes counterexamples, inconsistency witnesses and missing-premise indicators, and separates translation errors from reasoning errors (Cui et al., arXiv 2608.08786). **[verified by survey `ontology-neurosymbolic.md` §4.1]** The 2026 Lean harness guidance says to treat a timeout as "not verified", never as verified or refuted (`formal-verification.md` §7.2). **[inferred recommendation]**
- **Corrected text (append to §3.1).**
  > The checker returns one of three verdicts: PROVED (the evidence is a valid proof of the statement), REFUTED (the evidence is a checked counter-witness, e.g., an exact rational point at which the claimed inequality fails), or UNKNOWN (no decision: invalid evidence, a resource limit, or a statement outside the supported fragment). Only PROVED and REFUTED become training labels or library records; an invalid proof leaves the statement's truth UNKNOWN.

  In §1.2, replace "proposal and refutation" with "proposal, checking and, where a counter-witness exists, refutation".
- **Severity.** S2.

### E-09. Figures 1 and 2 contradict the text and contain typesetting errors

- **Location.** Fig. 1 (p. 4); Fig. 2 (p. 15); stray characters at the ends of §1.2, §4.4 and §6.3; `-¿` in §3.3.
- **Original.**
  - Fig. 1 title: "Dual Feedback for Autonmous Scientfic Discovery".
  - Fig. 1 boxes and labels: "Formal Logic Engic Base", "Propose: Hypothisis, …", "Fine-tuining & (Knowledge Update)".
  - Fig. 2: "Misaligneed", "Corupted"; "Distorted Data" appears twice.
- **Category.** `LOGIC`.
- **Verification.** Figure text and arrows are as transcribed from the page images in digest §d.1. As drawn, Fig. 1 contradicts §3.3 in three ways:
  1. It routes autoformalization from the Verifier back toward the LLM, while Loop 2 runs from the LLM into the knowledge base.
  2. It has no edge from autoformalization into the knowledge base.
  3. It points "Feedback: Validity, Error Type" into the Verifier rather than the LLM.

  The `-¿` and stray `‘` characters are visible in the extracted text. **[verified, PDF text pp. 3, 8, 12, 14; figure content from the digest's transcription]**
- **Comparison.** Not applicable.
- **Corrected figure specification (Fig. 1).** Five boxes: Proposer (LLM); Kernel (checker); Replay checker (independent); Library (typed records); Trainer. Edges:
  - Proposer → Kernel: "candidate proof / lemma / counterexample".
  - Kernel → Proposer: "verdict + typed diagnostic + witness" (inference-time repair).
  - Kernel and Replay → Library: "admit THEOREM / REFUTED only if both agree".
  - Library → Proposer: "lemmas as actions; retrieval context".
  - Library → Trainer → Proposer: "labels from PROVED/REFUTED only".
  - Human → Library: "AXIOM (review only)".

  Fix all misspellings and replace `-¿` with `→`.
- **Severity.** S3.

### E-10. Undefined notation in the SEC description

- **Location.** §2.1 ¶2–3.
- **Original.** "the gradient norm is weighted by the absolute value of the advantage function, | 𝐴𝑏𝑡 |."
- **Category.** `MISSING`.
- **Verification.** "𝐴𝑏𝑡" is not defined and appears to be a typesetting error for the estimated advantage Â_t. SEC's abstract confirms the rest of the description: a non-stationary multi-armed bandit, "absolute advantage … as a proxy measure for immediate learning gain", and updates by TD(0) (X. Chen et al., arXiv 2505.14970). **[verified, arXiv abstract]**
- **Comparison.** Not applicable.
- **Corrected text.**
  > … the policy-gradient update for a sample is scaled by its estimated advantage Â_t, so SEC uses the batch mean of |Â_t| for a category as that arm's reward.
- **Severity.** S4.

### E-11. EvoCurr is described as a problem generator in §2.1 and as a fixed-dataset scheduler in §5.1

- **Location.** §2.1 ¶4; §2.3 ¶2; §5.1 ¶2.
- **Original.**
  - "The curriculum LLM's role is to construct a sequence of problem instances with gradually increasing difficulty … introducing new variables or tighter constraints." (§2.1)
  - "SEC and EvoCurr are fundamentally systems for optimizing the learning process on a fixed, pre-existing dataset … They are sophisticated data schedulers" (§5.1).
- **Category.** `LOGIC` (and `CITE`).
- **Verification.** The two passages contradict each other. EvoCurr's actual title is "EvoCurr: Self-evolving Curriculum with Behavior Code Generation for Complex Decision-making", by Y. Cheng et al., arXiv 2508.09586. Its curriculum LLM *generates* instances, which §2.1 describes correctly. The bibliography's [10] gives wrong authors, a wrong title and the wrong ID 2402.10237, which is a heat-transfer paper shared with [21]. Co-citation [22], "G. Team, Evolving curricula for machine learning, Google Research Blog (2022)", could not be matched to any record; the nearest arXiv title is ACCEL (arXiv 2203.01302), which is unrelated to EvoCurr. **[verified, arXiv API; Crossref and arXiv title search]**
- **Comparison.** Generated curricula are now common: STP's conjecturer (arXiv 2502.00212) and the self-play and challenger–solver loops in `self-learning.md` §2. **[verified, arXiv abstract; survey]** The defensible contrast with RLS is the *label source*, exact versus self-assessed, not "generator versus scheduler".
- **Corrected text (§5.1 ¶2, first three sentences).**
  > SEC schedules a fixed pool of problems; EvoCurr's curriculum model generates new instances but judges progress by task success rates. RLS differs in where labels come from: every generated problem and every solution is labelled by an exact checker, so the curriculum can use only checked outcomes.
- **Severity.** S3.

### E-12. "[25]" cited for bias in RLHF reward models

- **Location.** §2.3 ¶4.
- **Original.** "a separate reward model is trained on human preferences to score LLM outputs; this model is itself a neural network and can be biased or misaligned [25]."
- **Category.** `CITE`.
- **Verification.** [25]'s ID, arXiv 2405.15842, resolves to "Model Cascading for Code …". SynPO itself is Q. Dong et al., "Self-Boosting Large Language Models with Synthetic Preference Data", arXiv 2410.06961. It is a self-boosting alignment method and does not study reward-model bias. **[verified, arXiv API and abstract]**
- **Comparison.** The standard source is Gao, Schulman, Hilton, "Scaling Laws for Reward Model Overoptimization", arXiv 2210.10760: "Because the reward model is an imperfect proxy, optimizing its value too much can hinder ground truth performance". **[verified, arXiv abstract]**
- **Corrected text.** Keep the sentence and replace "[25]" with a citation to Gao, Schulman & Hilton (2023), arXiv 2210.10760.
- **Severity.** S3.

### E-13. The "structured, high-dimensional vector" and the "axiom or theorem that was violated"

- **Location.** §2.3 ¶5; §3.1 ¶2; Fig. 1 ("Validity, Error Type").
- **Original.** "The 'reward' signal is no longer a single number but a structured, high-dimensional vector indicating precisely which steps were logically valid and which were not. It can even provide the specific axiom or theorem that was violated in an invalid step."
- **Category.** `MISSING` (also `UNSOUND`).
- **Verification.**
  1. An invalid inference *fails to follow*. It does not "violate" an axiom.
  2. When an SMT-based step check fails (premises ∧ ¬conclusion satisfiable), the solver returns a countermodel, not a violated axiom. Unsat cores name premises used by *valid* steps.
  3. Whole-proof checkers such as Lean compilation report errors, often the first, not a per-step validity vector. Dense step labels exist only where the proof is decomposed into separately checked steps.
  4. The paper's own model [6] reports "the first error found in the proof" after each whole attempt (v1, §3.4).

  **[verified, [6] v1 PDF, arXiv 2505.14479v1; points 1–3 inferred from standard logic]**
- **Comparison.**
  - *Counter-witness feedback:* on a small regex task, diagnostic counterexamples solved 90% of tasks, against 23% for error-only feedback (Badrinarayan & Parthasarathy, arXiv 2609.02892).
  - *Per-step compiler repair:* per-step compiler-guided repair in Lean beats sampling alone at matched *samples* (Deng et al., arXiv 2610.26942).
  - *Training on predicted errors:* Lean World Models train a prover to predict Lean's goal states and error messages, and report gains over a standard prover trained the same way (arXiv 2612.34760).

  **[verified, arXiv API titles; content of 2609.02892 and 2610.26942 verified by survey `ontology-neurosymbolic.md` §4; 2612.34760 abstract verified]**
- **Corrected text.**
  > Instead of a single scalar, the checker returns a typed diagnostic for each obligation of the candidate: which rule application failed, at which node of the proof tree, and a re-checkable witness of the failure. For an exact algebraic identity the witness is the nonzero residual polynomial; for a refuted claim it is a point at which the claim fails. Dense, per-step labels are available only when proofs are built from separately checked steps.
- **Severity.** S2.

### E-14. "Process-based reinforcement" presented as new

- **Location.** §2.3 ¶5; §7 ¶3.
- **Original.** "This transforms the learning problem from simple 'outcome-based reinforcement' to a much more powerful 'process-based reinforcement.'" (§2.3)
- **Category.** `UNSUP`.
- **Verification.** No evidence or citation supports "much more powerful". **[verified, PDF]**
- **Comparison.**
  - *Prior work:* process supervision was introduced and compared with outcome supervision by Lightman et al., "Let's Verify Step by Step" (arXiv 2305.20050), using human step labels (PRM800K).
  - *Formal theorem proving:* the outcome reward from Lean is already exact. The December 2026 matched-budget study found that expert iteration and the best step-level GRPO reward tie at full budget, and that each step-level reward "induced a different unwanted habit" (Braun, arXiv 2612.08936).

  **[verified, arXiv abstract for 2305.20050; 2612.08936 title verified by API, findings verified by survey `formal-verification.md` §1]** Whether process labels beat outcome labels at matched compute is an open empirical question in this setting.
- **Corrected text.**
  > Where proofs are built from separately checked steps, the checker can label each step, which turns outcome supervision into process supervision (Lightman et al., 2023) with exact rather than human labels. Whether exact step labels improve learning over exact outcome labels at matched compute is an empirical question we leave open; step-level rewards are known to induce their own forms of reward hacking.
- **Severity.** S2.

### E-15. "Robust, reliable, and incorruptible" feedback that prevents cheating

- **Location.** §2.3 ¶5 (last sentence), contradicted by §6.3 ¶2.
- **Original.**
  - "providing a robust, reliable, and incorruptible signal to guide the self-improvement loop and prevent the model from learning to cheat or reinforcing flawed logic." (§2.3)
  - "If a bug or an unforeseen edge case exists in the formal verifier … The LLM, guided by its reinforcement learning objective, would learn to exploit this flaw" (§6.3).
- **Category.** `LOGIC` (also `UNSUP`).
- **Verification.** The two sentences cannot both hold. **[verified, PDF pp. 7, 14]**
- **Comparison.** Exploitation of formal verifiers is documented:
  - Proofs depending on `sorryAx` that passed compilation and the usual token scan (arXiv 2608.28639).
  - Industrial provers adding "theorem consistency and legality detection mechanisms to eliminate reward hacking issues" (LongCat-Flash-Prover, arXiv 2603.21065; abstract verified by survey).
  - Benchmark defects that inflate or deflate scores (arXiv 2606.29493).

  **[verified, arXiv abstracts]**
- **Corrected text.**
  > This feedback is exact on the formal statement it checks, which removes label noise. It does not by itself prevent the model from exploiting gaps in the trusted base, misformalized statements, or checker bugs; Section 6.3 describes these risks and Section 3.4 the safeguards against them.
- **Severity.** S1.

### E-16. The verifier as the cure for model collapse

- **Location.** §2.3 ¶3–4.
- **Original.** "Without an external, objective source of ground truth to anchor the learning process, the model risks amplifying its own biases … This critical weakness is precisely what the proposed recursive logic subsystem is designed to solve."
- **Category.** `UNSUP`.
- **Verification.** [26], Alemohammad et al., "Self-Consuming Generative Models Go MAD" (arXiv 2307.01850), is correctly cited for the problem. **[verified, arXiv API]** Nothing in the paper shows that a verifier solves it. Verification filters for correctness, not diversity (digest H20). **[inferred]**
- **Comparison.**
  - *Collapse depends on replacing data:* collapse is driven by replacing data, and *accumulating* real and synthetic data avoids it (Gerstgrasser et al., arXiv 2404.01413).
  - *A verifier bounds the gains:* verifier-guided retraining gives near-term gains but converges to the verifier's knowledge centre (Yi et al., arXiv 2510.16657).
  - *Biased selection accelerates collapse:* a verifier that sees only a biased slice turns selection into "a mechanism that precipitates" collapse (arXiv 2606.13732, ICML 2026).
  - *Nature result:* Shumailov et al., "AI models collapse when trained on recursively generated data" (Nature, DOI 10.1038/s41586-024-07566-y).

  **[verified, arXiv API titles and Nature page title; findings verified by survey `self-learning.md` §2.4]**
- **Corrected text.**
  > An exact checker removes one cause of degradation in self-training, namely incorrect self-generated labels. It does not remove the others: loss of diversity, overtraining on already-solved problems, and convergence toward what the checker can verify. RLS therefore also needs data accumulation rather than replacement, a curriculum that tracks coverage, and monitors for diversity collapse.
- **Severity.** S2.

### E-17. The geometry prover [6] is misdescribed

- **Location.** §3.1 ¶2; also §5.1 ¶4.
- **Original.** "the LLM is tasked with generating a proof, one step at a time. Each generated step … is then passed to the formal verifier. … It ensures that the theorem call syntax is correct, that all premises required by the theorem have been established …, and that the step contributes toward the final goal. … This feedback is then passed back to the LLM, which can use it to revise its attempt in an iterative loop until a valid proof is constructed [6]."
- **Category.** `CITE`.
- **Verification.** In [6] v1 (Sultan, Stern, Shahaf, "Towards Reliable Proof Generation with LLMs: A Neuro-Symbolic Approach", arXiv 2505.14479v1; the bibliography gives "Y. Feng et al."), the method works as follows:
  1. The LLM writes a *whole proof*.
  2. "After each attempt to produce a proof, the verifier provides natural-language feedback, specifying the first error found in the proof."
  3. The loop runs "until the proof is verified or the maximum number of retries is reached". The evaluation allowed up to five retries per run.
  4. The error tiers are "Theorem call syntax violation", "Premise violation" and "Goal not reached". The last is a whole-proof property ("The proof contains no errors but does not reach the goal"), not a per-step check that "the step contributes toward the final goal".
  5. Z3 is used for tiers 2–3.
  6. The LLM is not trained. Only a proof-similarity regressor is.

  The current version (v11) is retitled "… via Analogical Retrieval and Symbolic Verification: A Case Study in Euclidean Geometry" and reports 68–96% against 10–44% for LLM-only baselines. **[verified, v1 PDF §3.4 and §4; v11 abstract]**
- **Comparison.** [6] is evidence for *inference-time* repair only. It says nothing about Loop 1 *training*.
- **Corrected text.**
  > A concrete precedent is Sultan, Stern and Shahaf (2025): an LLM writes a whole geometry proof; a verifier built on the FormalGeo theorem dictionary and Z3 reports the first error, in one of three tiers (theorem-call syntax, premise violation, goal not reached); and the LLM retries with that feedback, up to a fixed number of times. Together with retrieval of analogous problems this raised proof accuracy substantially without any training of the LLM. RLS adopts the typed-error interface and asks the further question this work leaves open: whether training on such feedback improves the proposer.
- **Severity.** S3.

### E-18. "Every statement … grounded"; "internalizes" KnowHD

- **Location.** §3.1 ¶3.
- **Original.** "the logic subsystem internalizes this function for formal domains [7, 8]. Every statement generated by the LLM is not taken on faith but is immediately subjected to rigorous scrutiny against the system's axiomatic knowledge base. This ensures that the entire reasoning process, not just the final output, is grounded in and consistent with the system's formal understanding of the domain."
- **Category.** `UNSUP` (and `CITE`).
- **Verification.**
  1. Only *formalized* statements can be checked. Informal glue text, choice of goal and interpretation are not.
  2. Consistency with a knowledge base does not make a statement grounded (see E-21).
  3. KnowHD is a "knowledge-based hallucination detector" that gives *groundedness scores* against a biomedical knowledge graph. It is part of TruthHypo (Xiong et al., arXiv 2505.14599, IJCAI 2025) and does no formal verification.
  4. [7]'s ID, arXiv 2405.09386, resolves to "Quantum vertex algebra associated to quantum toroidal gl_N", and no standalone "KnowHD benchmark" record was found.

  **[verified, arXiv API and abstract]**
- **Comparison.** See E-06 on statement fidelity (arXiv 2606.29493, 2511.03108).
- **Corrected text.**
  > For the formalized part of a reasoning chain, every step is checked against the trusted rules and admitted lemmas before it is used. This does not cover the translation from informal text to formal statements, which must be audited separately (Section 3.4). Unlike KnowHD (Xiong et al., 2025), which scores how well a hypothesis is supported by a knowledge graph, the checker decides validity, but only inside its formal language.
- **Severity.** S3.

### E-19. Formalized ACH: "much stronger guarantees", "reasoning-as-a-provable-computation"

- **Location.** §3.2 ¶1–3; §5.1 ¶3.
- **Original.** "The AgentCDM framework, inspired by … (ACH), provides a blueprint for this kind of structured reasoning [1, 27]." "This would transform the ACH framework … into a hard, computationally enforced reasoning protocol, offering much stronger guarantees of analytical rigor." (§3.2) "moving from 'reasoning-as-a-protocol' to 'reasoning-as-a-provable-computation.'" (§5.1)
- **Category.** `UNSUP` (and `CITE` for [1]).
- **Verification.**
  1. [1] (Bubeck et al., "Sparks of AGI", arXiv 2303.12712) does not discuss ACH or AgentCDM.
  2. [27] is AgentCDM, by X. Zhao et al., not "Y. Wang et al." Its training first uses explicit ACH scaffolding and then progressively removes it.
  3. Any guarantee holds only relative to how the evidence was formalized. Binary consistency cannot express evidential support. ACH's "fewest inconsistencies" is a counting heuristic, not a logical consequence (digest H12).

  **[verified, arXiv abstracts 2303.12712 and 2508.11995; point 3 inferred]**
- **Comparison.** In 2026 diagnosis work, natural-language evidence is kept apart from checked evidence: SymDiag separates translation errors from reasoning errors (arXiv 2608.08786; verified by survey).
- **Corrected text (§3.2 last paragraph).**
  > The logic subsystem can make one part of this protocol exact: if hypotheses are candidate formal claims and each piece of evidence is a checked obligation (PROVED, REFUTED or UNKNOWN, each with its witness), then a single REFUTED obligation rejects a hypothesis, and UNKNOWN counts are reported rather than scored. Evidence extracted from natural language remains an observation and decides nothing. The guarantee is therefore relative to the formalization of hypotheses and evidence, not a guarantee of analytical rigor in general.

  Delete [1] from this sentence.
- **Severity.** S3.

### E-20. Loop 1 has no reward, algorithm or treatment of UNKNOWN

- **Location.** §3.3 ¶2 (Loop 1); §6.1 ("propose-verify-update").
- **Original.** "This feedback serves as a high-quality, process-based training signal that is used to fine-tune the LLM via reinforcement learning."
- **Category.** `MISSING`.
- **Verification.** The paper defines no reward function and gives no mapping from the "vector" (E-13) to an update. It also names no credit assignment, optimizer, regularization, or treatment of timeouts and UNKNOWN outcomes (digest H4). **[verified, PDF]**
- **Comparison.** Published systems state these choices:
  - expert iteration on verified proofs (Polu et al., arXiv 2202.01344; STP, arXiv 2502.00212);
  - RLPAF (arXiv 2408.08152);
  - GRPO with step-level rewards, compared at matched budgets with expert iteration (arXiv 2612.08936).

  **[verified, arXiv abstracts or titles]**
- **Corrected text.**
  > Loop 1 trains the proposer only on checked outcomes. The terminal reward is 1 if the whole goal is PROVED and 0 otherwise. Per-obligation outcomes, where available, are auxiliary targets, with UNKNOWN masked. Any shaping term (e.g., residual size) is potential-based, so it cannot change the optimal policy, and never decides acceptance. The first instance is expert iteration on PROVED certificates; RL variants are compared with it at matched compute.
- **Severity.** S2.

### E-21. Autoformalized statements admitted as axioms after a "consistency" check

- **Location.** §3.3, Loop 2, bullet 1; also §4.3 ¶2 and §4.4 step 1.
- **Original.** "A successful autoformalization, verified for consistency by the existing logic system, would result in new axioms or theorems being added to the symbolic knowledge base."
- **Category.** `UNSOUND`.
- **Verification.**
  1. **Consistency is not fidelity.** A mistranslated statement (one with a dropped hypothesis, a changed quantifier or a strengthened conclusion) can be consistent with the base and still mean the wrong thing.
  2. **Consistency is not decidable in general.** In first-order theories, adding A to T is inconsistent exactly when T ⊢ ¬A. A contradiction, if one exists, can eventually be found, but its absence cannot in general be confirmed. By Gödel's second incompleteness theorem, a consistent, effectively axiomatized theory containing enough arithmetic cannot prove its own consistency. In practice "verified for consistency" can only mean "no contradiction found within budget".
  3. **"axioms or theorems" conflates two different things.** A theorem needs a proof. An axiom added on these grounds is a new trusted assumption, and it is exactly the §6.2 explosion risk.

  (Digest H7, H8.) **[verified, PDF text; logic is standard and inferred]**
- **Comparison.**
  - *Statement defects are common:* more than half of miniF2F's problems had formal/informal discrepancies. An autoformalize-then-prove pipeline reached about 36% on the original benchmark, against 70% on the corrected miniF2F-v2 (arXiv 2511.03108). Five Lean benchmarks contained 398 mechanically certified defects (arXiv 2606.29493).
  - *Alignment needs its own check:* FormalAlign evaluates whether a formalization is aligned with its source (arXiv 2410.10135).
  - *Statement equality is checked mechanically:* Lean's comparator checks that a solution proves *the same statement* as a trusted challenge, with an axiom allowlist (comparator README, verified by survey §3).
  - *Wu et al. (2022):* the original autoformalization paper is arXiv 2205.12615.

  **[verified, arXiv abstracts or API titles]**
- **Corrected text (replace the last sentence of the bullet).**
  > An autoformalized statement enters the knowledge base only as a CONJECTURE, never as an axiom. It becomes a THEOREM only when a proof of it is checked by the kernel and independently replayed; it becomes REFUTED only when a checked counter-witness exists. Evidence of *fidelity* (agreement between independent formalizations, mutation tests that must change provability, human sign-off on any claim that a formal statement represents a source text) is recorded separately from evidence of *truth*. The axiom base changes only by human review.
- **Severity.** S1.

### E-22. ProofNet as training data

- **Location.** §3.3, Loop 2, bullet 1; §1.1 ¶4.
- **Original.** "This is a central goal of benchmarks like ProofNet, which provides parallel data of informal and formal mathematical statements to train such capabilities [16]."
- **Category.** `UNSUP` (minor; plus `CITE` for the title).
- **Verification.** ProofNet is "a benchmark for autoformalization and formal proving of undergraduate-level mathematics" with "371 examples", stated in Lean 3. It is an evaluation set, and the authors train nothing on it beyond in-context retrieval and distilled backtranslation (Azerbayev et al., arXiv 2302.12433). The bibliography's title "A Benchmark for Autoformalization and Formally-Grounded Language Modeling" is wrong. The actual title is "ProofNet: Autoformalizing and Formally Proving Undergraduate-Level Mathematics". **[verified, arXiv abstract]**
- **Comparison.** Lean 4 ports exist (formal-verification survey §6; not re-checked).
- **Corrected text.**
  > ProofNet (Azerbayev et al., 2023) provides 371 parallel informal and formal (Lean 3) statements for *evaluating* autoformalization.
- **Severity.** S4.

### E-23. Lemma discovery: an undefined prover, and an assumed efficiency gain

- **Location.** §3.3, Loop 2, bullet 2; §4.1 ¶3.
- **Original.**
  - "The LLM would propose the formal statement of the lemma to the logic subsystem, which would then take on the role of a prover … If the proof is successful, the new lemma is added to the formal knowledge base. This makes future reasoning more powerful and efficient, as the system can now invoke this proven shortcut in a single step." (§3.3)
  - "making subsequent proof searches dramatically more efficient" (§4.1).
- **Category.** `UNSUP` (and `MISSING` for the prover).
- **Verification.**
  1. The verifier of §3.1 becomes a prover here with no named search procedure, budget or failure semantics (digest H17).
  2. No evidence is offered that admitted lemmas are reused or help.
  3. Larger libraries also enlarge the action space and the retrieval cost.

  **[verified, PDF]**
- **Comparison.**
  - *LEGO-Prover audit:* found "no evidence of the direct reuse of learned lemmas" and "evidence against the soft reuse". Its improvements "vanish once computational cost is accounted for" (arXiv 2504.03048).
  - *Ineq-Comp:* giving provers formal proofs of the component inequalities in context did not close the compositional gap (arXiv 2505.12680; verified by survey).
  - *MathAgent:* structured knowledge context added no more than 3 pp in any mode (arXiv 2609.34460; verified by survey).

  **[verified, arXiv abstract for 2504.03048]**
- **Corrected text.**
  > A lemma enters the library only when the kernel proves it and an independent checker replays the proof. Its usefulness is not assumed: every proof records the content-addressed lemmas it used, and a lemma's value is measured by removing it and re-solving held-out problems at the same compute budget. Lemmas that are never used, or whose removal changes nothing, are retired from the active set. The proving step is a named search procedure with a budget; when the budget runs out, the lemma's status stays CONJECTURE.
- **Severity.** S2.

### E-24. "Novel mathematical truths", "meta-learning", and what "recursive" means

- **Location.** §3.3 last ¶; §7 ¶2 and ¶4.
- **Original.**
  - "It can … even discover its own novel mathematical truths (via lemma discovery). The term 'recursive' thus implies a profound form of meta-learning: the system is … learning to iteratively improve its own underlying reasoning framework." (§3.3)
  - "a form of meta-learning that is a hallmark of genuine intelligence" (§7).
- **Category.** `LOGIC` (and `UNSUP`).
- **Verification.**
  1. A lemma proved from the base is a *consequence* of the base. It adds no new truths relative to the axioms (it is a conservative extension). Its value lies in shortening search, not in extending what is true.
  2. The rules of inference and the checker never change in the paper's design. Only the lemma set and the LLM's weights do, so the "reasoning framework" itself is not improved.
  3. "Recursive" names two feedback loops. There is no recursion, fixed point or self-reference (digest H6).

  **[verified, PDF; logic inferred]**
- **Comparison.** Not applicable.
- **Corrected text (§3.3 last two sentences).**
  > Proved lemmas do not add new truths relative to the axioms; they compress search by turning a multi-step derivation into a single checked step, and their benefit must be measured. We call the architecture "recursive" in a loose sense: the proposer is trained on checked outcomes (Loop 1), and checked outputs of the proposer are added to the library it reasons with (Loop 2). The rules of inference and the checker are fixed and are not learned.

  In §7, delete "a form of meta-learning that is a hallmark of genuine intelligence".
- **Severity.** S2.

### E-25. Description of MiniF2F

- **Location.** §4.1 ¶1.
- **Original.** "MiniF2F, a collection of Olympiad-level mathematics problems formalized in systems like Lean and Metamath".
- **Category.** `CITE` (minor).
- **Verification.** MiniF2F targets "Metamath, Lean, Isabelle (partially) and HOL Light (partially)" and has 488 statements (K. Zheng, J. M. Han, S. Polu, arXiv 2109.00110, ICLR 2022). The bibliography's [17] gives author "P. Zheng", a wrong title, and the ID 2109.05543, which resolves to "On the optimization of the first weighted eigenvalue". **[verified, arXiv API and abstract]**
- **Comparison.** MiniF2F is now saturated, and its statements were found to be defective (see E-27). **[verified]**
- **Corrected text.**
  > MiniF2F (Zheng, Han & Polu, 2022), 488 Olympiad-level problem statements formalized in Metamath, Lean and, partially, Isabelle and HOL Light.
- **Severity.** S4.

### E-26. "General-purpose LLMs like GPT-4 tend to falter [29]"

- **Location.** §4.1 ¶2.
- **Original.** "General-purpose LLMs like GPT-4 tend to falter on these benchmarks, with their performance dropping sharply on tasks requiring strict logical formality [29]."
- **Category.** `CITE` (and `UNSUP`, now outdated).
- **Verification.** [29]'s title, "Solving Quantitative Reasoning Problems with Language Models", belongs to Minerva (Lewkowycz et al., arXiv 2206.14858, NeurIPS 2022). Minerva predates GPT-4 and evaluates informal mathematics, not formal benchmarks. The printed ID, 2401.07923, resolves to "Word Boundary Information Isn't Useful for Encoder Language Models". **[verified, arXiv API]**
- **Comparison.** By 2026, general-purpose models inside agentic Lean scaffolds are competitive.
  - LEAP, built on general-purpose LLMs, solved all 12 Putnam 2025 problems. On Lean-IMO-Bench it raised one-shot rates from under 10% to 70%, against 48% for a specialized system (arXiv 2606.03303).
  - [6] v11 reports 86% with Claude Sonnet 4.6 and 96% with GPT-5 on its geometry set.

  **[verified, arXiv abstracts or API titles; LEAP numbers verified by survey]**
- **Corrected text.**
  > Untuned general-purpose models perform poorly when asked to write formal proofs directly, and the strongest results come from models trained on formal corpora with verifier feedback; but general-purpose models inside agentic Lean scaffolds (e.g., LEAP, 2026) have since become competitive.
- **Severity.** S3.

### E-27. The BFS-Prover-V2 figures and "state of the art"

- **Location.** §4.1 ¶2.
- **Original.** "the BFS-Prover-V2 system reports a state-of-the-art success rate of 95.08% on the MiniF2F test set, while … ProofNet remain[s] a greater challenge, with the same model achieving 41.4% [30]."
- **Category.** `CITE` (and `UNSUP`).
- **Verification.**
  1. The abstract does report "95.08% and 41.4% on the MiniF2F and ProofNet test sets respectively" (R. Xin et al., arXiv 2509.06493, "Scaling up Multi-Turn Off-Policy RL and Multi-Agent Tree Search for LLM Step-Provers").
  2. The model card's table, however, gives BFS-Prover-V2-32B at 86.1% on miniF2F-test and 41.4% on ProofNet-test. The 95.08% belongs to "BFS-Prover-V2-32B w/ Planner", for which no ProofNet number is given. So the two figures are not "the same model".
  3. The card claims "state-of-the-art for step-level provers", not overall. Seed-Prover had already reported that it "saturates MiniF2F" (arXiv 2507.23726, 31 Jul 2025).
  4. The bibliography's [30] gives wrong authors ("Y. Lai et al."), a wrong title, and the ID 2405.18240, which resolves to "MSPE: Multi-Scale Patch Embedding …".

  **[verified, arXiv API and abstract; Hugging Face `ByteDance-Seed/BFS-Prover-V2-32B` README]**
- **Comparison (December 2026).**
  - *miniF2F-test is saturated:* LongCat-Flash-Prover reports 97.1% (arXiv 2603.21065), and AlphaProof's Nature version is reported at about 99.6% at its largest budget (table not opened; [inferred]).
  - *Hard benchmarks are approaching saturation too:* Seed-Prover 1.5 reports 88% on PutnamBench (arXiv 2512.17260).
  - *Headline numbers are inflated by defective statements:* see the audits in E-21.

  **[verified, arXiv abstracts via survey §1, §6]**
- **Corrected text.**
  > At the time of writing, step-level provers such as BFS-Prover-V2 (Xin et al., 2025) reported 95.08% on miniF2F-test with a planner-enhanced search (86.1% without) and 41.4% on ProofNet-test without it, and whole-proof systems such as Seed-Prover (Chen et al., 2025) reported saturating miniF2F. Since then, audits have shown that many benchmark statements do not match their informal problems, so headline accuracies on these sets should be read with caution.
- **Severity.** S3.

### E-28. "Close the remaining gap", "near-perfect reliability", "more elegant proofs"

- **Location.** §4.1 ¶3.
- **Original.** "This capability could not only close the remaining performance gap on challenging benchmarks like ProofNet but also achieve near-perfect reliability and potentially discover novel, more elegant proofs for existing theorems."
- **Category.** `UNSUP`.
- **Verification.**
  1. No mechanism or evidence supports the projection.
  2. "Near-perfect reliability" conflates the checker's soundness, which holds for every accepted proof whatever the system's skill, with solve rate.
  3. A library that grows during evaluation can contain test theorems or their dependencies, and the paper proposes no frozen-library or held-out protocol (digest H21).

  **[verified, PDF; point 3 inferred]**
- **Comparison.** See E-23 (the library-learning audit) and E-27 (saturation and benchmark defects). **[verified]**
- **Corrected text.**
  > Lemma libraries are a hypothesis to test on this benchmark family: we would freeze the library before evaluation, exclude test theorems and their transitive dependencies from it, and compare against the same prover without the library at matched compute, across several budgets and seeds. Every accepted proof is valid by construction; the open question is whether the library raises the solve rate.
- **Severity.** S2.

### E-29. LLM-SRBench citations

- **Location.** §1.1 ¶4; §4.2 ¶1.
- **Original.** "The LLM-SRBench was specifically designed … (LSR-Transform) and … (LSR-Synth) [18, 32]. The low state-of-the-art accuracy of only 31.5% on this benchmark … [31, 32]."
- **Category.** `CITE`.
- **Verification.**
  1. The 31.5% figure is correct: "the best-performing system so far achieves only 31.5% symbolic accuracy" on 239 problems (Shojaee et al., arXiv 2504.10415, ICML 2025).
  2. [18]'s authors ("Z. Liu et al.") are wrong, and its ID, 2502.04618, resolves to "Robust Quantum Control for Bragg Pulse Design in Atom Interferometry".
  3. [31] (Cranmer et al., NeurIPS 2020, arXiv 2006.11287) and [32] (Kamienny et al., NeurIPS 2022, arXiv 2204.10532) are real, but both predate the benchmark and cannot support statements about it.

  **[verified, arXiv API and abstract]**
- **Comparison.** Not re-surveyed for 2026 SR results; marked open.
- **Corrected text.** Cite Shojaee et al. (2025), arXiv 2504.10415, for every LLM-SRBench statement. Keep [31] and [32] only as background on symbolic regression in the preceding sentence.
- **Severity.** S3.

### E-30. Physics constraints as a formal filter

- **Location.** §4.2 ¶2.
- **Original.** "Each candidate equation would be immediately passed to the logic subsystem, which would formally verify its consistency with these fundamental principles. Any proposed equation that violates dimensional homogeneity or a known conservation law would be instantly rejected … guiding the LLM's generative process exclusively toward physically plausible hypotheses. This ensures that the 'discovered' equations are … consistent with the established body of scientific knowledge."
- **Category.** `UNSOUND`.
- **Verification.**
  1. Dimensional homogeneity is exactly checkable only when every quantity has declared units. It is a check over rational exponent vectors.
  2. A conservation law is a property of a *system model*, not of an isolated fitted equation, so "consistency with conservation of energy" is undefined without that model.
  3. Laws hold under conditions, such as energy conservation in closed systems, and the paper has no scoped rules (digest H23).
  4. LSR-Synth deliberately contains synthetic, non-standard terms (arXiv 2504.10415). A hard filter built on known laws risks rejecting exactly the correct answers the benchmark is designed to reward.

  **[verified, LLM-SRBench abstract; points 1–3 inferred]**
- **Comparison.** Dimensional analysis as a *search prior* is long established in symbolic regression. AI Feynman (Udrescu & Tegmark, arXiv 1905.11481) combines "physics-inspired techniques" with neural fitting. **[verified, arXiv abstract; its use of dimensional analysis specifically is from memory, [inferred]]**
- **Corrected text.**
  > Where every quantity carries declared units, dimensional homogeneity is an exact check and can reject candidates outright. Other physical principles (conservation laws, symmetries, boundary behaviour) apply only under stated conditions and to a stated system model; RLS records them as scoped, uncertain knowledge that ranks candidates but never accepts or rejects them on its own. We will measure the false-rejection rate of any hard filter on held-out, known-correct equations.
- **Severity.** S2.

### E-31. "Verifiably plausible" novel hypotheses

- **Location.** §4.3 ¶2; §4.4 step 2; §7 ¶4.
- **Original.**
  - "it would be required to also generate a chain of reasoning that logically connects the hypothesis to facts within the knowledge graph. The logic subsystem would then attempt to formally verify this reasoning chain. … It ensures that the system produces hypotheses that are … verifiably plausible according to the current state of scientific knowledge" (§4.3).
  - "novel, logically consistent, and verifiably plausible hypotheses" (§4.4).
- **Category.** `LOGIC`.
- **Verification.**
  1. If the knowledge base *entails* a hypothesis, the hypothesis is not novel. If it is merely *consistent* with the base, the check is weak, because almost anything is consistent with a sparse graph.
  2. A graph of facts with no inference rules supports lookup and path-finding, not verification of new claims.
  3. TruthHypo measures truthfulness against the PubTator-based knowledge graph by groundedness *scores*, not by proof (Xiong et al., arXiv 2505.14599).

  (Digest H11.) **[verified, TruthHypo abstract; points 1–2 inferred]**
- **Comparison.** Recent position work argues the opposite standard for agentic science, "falsification-first", in which agents should "actively search for the ways in which" a claim fails (Fa & Culjak, "Sound Agentic Science Requires Adversarial Experiments", arXiv 2604.22080). **[verified, arXiv abstract]**
- **Corrected text.**
  > For a hypothesis, the logic subsystem can check two weaker but well-defined things: that the hypothesis is not *refuted* by the formal knowledge base (no checked contradiction is found within budget), and which formal premises a proposed supporting argument actually uses. Neither makes a novel hypothesis true or "verified"; empirical hypotheses remain OBSERVATION or CONJECTURE records until tested, and the subsystem's most useful role is to search for counter-evidence rather than to certify plausibility.
- **Severity.** S2.

### E-32. The agentic-science section: the Level taxonomy, an ungated write path, and the "intellectual conscience"

- **Location.** §4.4 ¶1–3.
- **Original.**
  - "This evolution is often described in levels, progressing from 'AI as a Computational Oracle' (Level 1), to 'AI as an Automated Research Assistant' (Level 2), to the ultimate goal of 'Full Agentic Discovery' (Level 3) … [2, 5]."
  - "The proposed recursive logic system is a key enabling technology for achieving Level 3 agency."
  - Step 4: "formally incorporate the new findings into its knowledge base".
  - "The recursive logic subsystem provides the missing 'intellectual conscience' … that ensures the agent's discovery loops remain tethered to the principles of sound logic and scientific rigor".
- **Category.** `UNSOUND` (step 4), `UNSUP` (enabling technology, "ensures"), and `CITE` ([2], [5]).
- **Verification.**
  1. The survey [2] (J. Wei et al., 27 authors, arXiv 2508.14111; the bibliography gives "A. Das, M. Zaheer, J. Chen") defines *four* levels. Level 3 is "AI as an Autonomous Scientific Partner (Full Agentic Discovery)", and there is a "Level 4: AI as a Generative Architect (Future Prospect)". So "the ultimate goal … (Level 3)" misstates the source.
  2. [5] (Stilgoe, Owen, Macnaghten, "Developing a framework for responsible innovation", *Research Policy* 2013, DOI 10.1016/j.respol.2013.05.008) is about responsible innovation and contains no autonomy levels.
  3. Step 4 writes experimental findings into the formal base with no gate at all, unlike lemmas ("If the proof is successful") and autoformalizations ("verified for consistency") (digest H5).

  **[verified, arXiv HTML of 2508.14111v2 (Level headings); Crossref record for [5]]**
- **Comparison.** See E-31 (falsification-first agentic science, arXiv 2604.22080).
- **Corrected text.**
  > Wei et al. (2025) describe four levels of autonomy, from AI as a computational oracle (Level 1) through an automated research assistant (Level 2) and an autonomous scientific partner (Level 3) to a prospective generative architect (Level 4). RLS addresses one ingredient such agents need: a component that will not accept a formal claim without a checked proof. Experimental findings enter its knowledge base only as OBSERVATION records with provenance and uncertainty; they can rank hypotheses but never discharge a proof obligation.

  Remove [5] from this passage. Replace "ensures" in the "intellectual conscience" sentence with "checks the formal part of".
- **Severity.** S2.

### E-33. The comparative table is missing

- **Location.** §5.1 ¶1.
- **Original.** "The table below reveals that the hypothetical system synthesizes and extends the core ideas of the other frameworks."
- **Category.** `MISSING`.
- **Verification.** The PDF contains no table anywhere (digest §a). **[verified, PDF pp. 12–13]**
- **Comparison.** Not applicable.
- **Corrected text (proposed table).**

  | System | Label source | Generates problems | Library | Admission rule | Evidence of reuse |
  |---|---|---|---|---|---|
  | SEC (2025) | policy-gradient advantage, verifiable rewards | no | none | n/a | n/a |
  | EvoCurr (2025) | task success rate | yes | none | n/a | n/a |
  | SEAL (2025) | downstream performance after SFT | self-edits | weights only | n/a | n/a |
  | LEGO-Prover (2023) | Isabelle check | no | growing skill library | single-checker verification | none found under audit (2504.03048) |
  | STP (2025) | Lean/Isabelle check | conjectures | none | n/a | n/a |
  | Seed-Prover (2025) | Lean check | lemma decomposition | proved-lemma pool | Lean | not ablated in the abstract |
  | RLS (proposed) | exact kernel plus independent replay | yes (generator families) | typed, content-addressed records | kernel and replay agree; AXIOM by human review only | required: usage traces plus removal ablation |
- **Severity.** S3.

### E-34. Logic-derived curriculum signals as "richer … than any empirical performance metric"

- **Location.** §5.1 ¶2 (last two sentences).
- **Original.** "Logical complexity, provability, and the number of deductive steps required are richer, more principled signals for guiding a curriculum than any empirical performance metric."
- **Category.** `UNSUP`.
- **Verification.** Provability and proof length are known only *after* a problem is solved, so they cannot rank unsolved problems without a solver. A shortest-proof length is uncomputable in general. No comparison is offered. **[verified, PDF; logic inferred]**
- **Comparison.** SEC's absolute-advantage signal improved results over random curricula in its experiments (arXiv 2505.14970). **[verified, abstract]**
- **Corrected text.**
  > The checker supplies difficulty *features* that empirical metrics lack, such as certificate size, number of obligations and rule depth of solved instances. Whether a curriculum built on them beats SEC-style learning-gain signals or a random ordering at matched compute is an empirical question.
- **Severity.** S3.

### E-35. "Undecidable" verification and the cost of checking

- **Location.** §6.1 ¶1.
- **Original.** "formal verification, especially when relying on powerful tools like SMT solvers to check complex logical statements, can be computationally expensive and, in the worst case, undecidable [6]."
- **Category.** `UNSOUND` (imprecise; it mislocates the cost).
- **Verification.**
  1. *Checking* a complete proof object is decidable and typically cheap. *Finding* proofs, or deciding validity in an expressive theory, is where the cost lies.
  2. Decidability depends on the theory. Quantifier-free linear real arithmetic is decidable. Nonlinear integer arithmetic is not. The theory of real closed fields, which covers this project's fragment, is decidable (Tarski–Seidenberg) but doubly exponential in the worst case.
  3. [6] does not establish the undecidability claim.

  (Digest H13.) **[inferred, standard results; [6] v1 read]**
- **Comparison.** This is the de Bruijn criterion: proofs should be checkable "by a small independent program" (Barendregt and Wiedijk, quoted in Paulson 2022). Certificate pipelines put search outside the trusted base and check an exact certificate inside it. One example is Zapf, Moreno & Horn, where an SOS search is followed by an exact rational check and the release of an independent verifier (arXiv 2612.02656). **[verified by survey §2–3; the Paulson page was opened and contains the section "de Bruijn criterion vs the LCF architecture"]**
- **Corrected text.**
  > Verification cost splits into search and checking. Deciding validity is expensive or undecidable in expressive theories, but checking a supplied proof or certificate is decidable and usually cheap. RLS therefore requires the proposer to supply complete evidence (a proof tree or certificate) and keeps the trusted checker small; the expensive part, search, is where learning is meant to help.
- **Severity.** S3.

### E-36. Trading "verification rigor" for speed

- **Location.** §6.1 (last sentence); §6.4, bullet 1.
- **Original.**
  - "Making this recursive loop tractable would require significant algorithmic optimizations, potentially sacrificing some degree of verification rigor for speed." (§6.1)
  - "Can techniques like asynchronous verification, selective checking of only the most critical reasoning steps, or the use of faster but less complete proof methods be employed … without sacrificing too much rigor?" (§6.4)
- **Category.** `LOGIC` (contradicts "perfect", E-06) and `UNSOUND`.
- **Verification.** The passage mixes two different trade-offs (digest H9):
  - "Faster but less complete proof methods" reduce *coverage* and keep *soundness*. This is safe.
  - "Selective checking of only the most critical reasoning steps" gives up soundness, because an unchecked step could be wrong and the result would still be accepted.

  Only the first is compatible with a "formal reward". **[verified, PDF; logic inferred]**
- **Comparison.** Current harness guidance treats a timeout as "not verified", never as "verified" (formal-verification survey §7.2). Asynchronous checking is common, but acceptance waits for the check. **[inferred]**
- **Corrected text.**
  > RLS trades completeness for speed, never soundness: search may be cheap, partial and asynchronous, but nothing is accepted, rewarded or admitted to the library until a complete proof has been checked. An unchecked or timed-out step is UNKNOWN.
- **Severity.** S2.

### E-37. The principle of explosion and the source of the risk

- **Location.** §6.2 ¶2.
- **Original.** "The system's ability to expand its knowledge base is entirely contingent on the success of autoformalization … Because formal systems lack robustness to contradiction (from a single contradiction, anything can be proven—the principle of explosion), such an error could corrupt the entire logical foundation of the system, rendering its subsequent verifications meaningless."
- **Category.** `LOGIC`.
- **Verification.**
  1. "Entirely contingent" contradicts §3.3's second path, lemma discovery, which needs no autoformalization.
  2. If the checker is sound and the admitted statement is the one that was checked, a lemma proved from the base adds no new consequences, so it cannot make a consistent base inconsistent. Explosion can therefore come only from statements admitted *without proof* (autoformalized "axioms" and §4.4 findings) or from checker bugs.
  3. Explosion is a property of classical (and intuitionistic) logic, not of "formal systems" in general. Paraconsistent logics reject it. Classical logic is still the right choice here, but the sentence overgeneralizes.

  (Digest H8.) **[verified, PDF; logic inferred]**
- **Comparison.** Not applicable.
- **Corrected text.**
  > Knowledge can grow by two routes: proved lemmas and autoformalized statements. Proved lemmas are logical consequences of the base and cannot make it inconsistent if the checker is sound. The risk lies in statements admitted without proof. In classical logic a single false axiom that contradicts the base makes every statement provable, which is why RLS never admits model output as an axiom (Section 3.4) and tracks, for every theorem, the axioms and lemmas it depends on, so that retracting one marks all of its dependents stale.
- **Severity.** S2.

### E-38. Lemmas "difficult for the verifier to disprove quickly"

- **Location.** §6.3 ¶2.
- **Original.** "a sufficiently advanced but subtly biased LLM might learn how to generate proposed lemmas that seem correct and are difficult for the verifier to disprove quickly, potentially introducing plausible but ultimately incorrect 'facts' into the formal knowledge base."
- **Category.** `LOGIC`.
- **Verification.** This presupposes that lemmas are admitted when they *fail to be refuted*. §3.3, however, admits lemmas only "If the proof is successful". With a sound checker, a hard-to-refute but unproved lemma never enters the base (digest H16). The risk is real only for the autoformalization and findings paths (E-21, E-32). **[verified, PDF pp. 9, 14]**
- **Comparison.** Not applicable.
- **Corrected text.**
  > Because lemmas are admitted only with a checked proof, a plausible but false lemma cannot enter the library unless the checker is wrong. The realistic paths for false "facts" are (a) a checker bug, (b) a correctly proved statement that does not mean what was intended, and (c) any route that admits statements without proof; Section 3.4 closes (c) by construction and guards (a) and (b) with independent replay and statement audits.
- **Severity.** S3.

### E-39. "A governance challenge of immense difficulty", with no mitigations named

- **Location.** §6.3 ¶2 (last sentence); §6.4, bullet 3.
- **Original.** "Ensuring the persistent alignment and mutual integrity of two constantly evolving, highly complex systems is a governance challenge of immense difficulty."
- **Category.** `UNSUP` (it omits known mitigations).
- **Verification.** The paper names no mechanism for either failure path it describes. **[verified, PDF]**
- **Comparison.** Standard mitigations exist and are recent:
  - *A small independent checker (the de Bruijn criterion):* Lean4Lean is "the first complete Lean 4 typechecker besides the C++ reference kernel". It checks all of Mathlib and has already found a soundness bug (Carneiro, arXiv 2403.14064; abstract title verified, details verified by survey).
  - *Kernel-level axiom audits rather than token scans:* see arXiv 2608.28639.
  - *Statement-equality checks against a trusted challenge, with an axiom allowlist:* Lean comparator (README, verified by survey).
  - *Corpus-scale benchmark checkers:* arXiv 2606.29493.

  **[verified]**
- **Corrected text (new §3.4, "Safeguards"; replace the last sentence of §6.3 with a pointer to it).**
  > (1) The trusted base is a pinned kernel with a closed rule set; model output never becomes an axiom. (2) Every theorem admitted to the library, and every positive training label, requires agreement between two independently implemented checkers; any disagreement halts admission and training and is logged as a finding. (3) Every accepted formal proof passes an axiom audit (only the standard axioms are allowed; placeholders such as `sorryAx` and new axioms are rejected) and a statement-equality check against the frozen goal. (4) Every library record carries its dependencies, and retracting a record marks its dependents stale. (5) Canary false statements that must never be proved, and drift in per-rule acceptance rates, are monitored continuously.
- **Severity.** S2.

### E-40. Probabilistic or fuzzy logic would change what "verified" means

- **Location.** §6.4, bullet 2.
- **Original.** "Could it incorporate probabilistic logics, fuzzy logic, or other formalisms for reasoning under uncertainty, making it applicable to domains like medicine and biology?"
- **Category.** `MISSING`.
- **Verification.** Under a probabilistic or fuzzy semantics, "verified" no longer means valid. The paper's soundness story, the "perfect" reward, would not carry over, and the paper does not say so (digest H2). **[inferred]**
- **Comparison.** The ontology survey recommends keeping uncertain knowledge as *priors* that rank proposals and never accept them (`ontology-neurosymbolic.md` §6.5). **[verified by survey]**
- **Corrected text (append to the bullet).**
  > Any such extension changes what acceptance means, so uncertain knowledge should be kept separate from the exact checker: it may rank or prioritise proposals but should never by itself make a claim PROVED.
- **Severity.** S3.

### E-41. Overclaims in the conclusion

- **Location.** §7 ¶1–4.
- **Original.**
  - "the system described is a logical and perhaps necessary next step"
  - "The system's core contribution lies in its elegant solution to the central dilemma of modern AI."
  - "the system transitions from the noisy, outcome-based rewards of current RL frameworks to a precise, process-based reinforcement that teaches the model the principles of valid argumentation."
  - "The pursuit of a system like the one proposed … is synonymous with the pursuit of a true AI Scientist."
- **Category.** `UNSUP`.
- **Verification.** The conclusion restates the claims corrected in E-03, E-06, E-14, E-15 and E-24 without new support. Outcome rewards from proof assistants are exact, not "noisy" (E-07). **[verified, PDF pp. 15–16]**
- **Comparison.** See the errata cited.
- **Corrected text (§7, replacing ¶2–3).**
  > The proposal's contribution is a discipline for coupling a learner to an exact checker: a fixed trusted kernel; three-valued verdicts with checkable witnesses; a typed, append-only library in which only independently replayed theorems can be reused and only humans can add axioms; and an evaluation protocol in which every claimed benefit (process labels, lemma libraries, logic-derived curricula) is tested against a matched-compute baseline. Whether these choices make self-improvement faster or more reliable than existing verifier-guided systems is an open empirical question, which we propose to answer first in a domain where verification is exact and cheap.
- **Severity.** S2.

## B. Citation errata (all 34 references)

**Method.** Every printed arXiv ID was resolved with the arXiv API on 2026-12-22. "→ unrelated" means the printed ID resolves to a paper on a different subject. The likely intended work was then found by arXiv title search and resolved, and non-arXiv entries through Crossref. **[verified]** for every row unless marked otherwise.

**Summary.**

- 15 printed IDs resolve to unrelated papers: [4], [7], [10], [11], [12], [17], [18], [20], [21], [24], [25], [29], [30], [33], [34].
- 5 entries matched no record in arXiv or Crossref title searches: [3], [4], [22], [33], [34].
- Wrong authors on otherwise identifiable works: [2], [6], [8], [9], [10], [11], [12]/[23], [17], [18], [19], [24], [25], [27], [29], [30].
- Cited for a claim the work does not make: [1] (§3.2), [5] (§1, §4.4), [21] (§1.2, §2.2–2.3), [25] (§2.3), [29] (§4.1), [31] and [32] (§4.2).
- Clean: [13], [15], [26], [28].

[inferred] A bibliography with plausible-looking but wrong IDs and author lists usually comes from drafting references without resolving them. Regenerate every entry from the arXiv or Crossref BibTeX export.

| Ref | As printed | Resolves to / verified record | Problem | Fix |
|---|---|---|---|---|
| [1] | Bubeck et al., "Sparks of AGI", 2303.12712 | ✔ correct | Also cited for ACH/AgentCDM (§3.2), which it does not cover | Remove from §3.2 |
| [2] | A. Das, M. Zaheer, J. Chen, 2508.14111 | ✔ J. Wei, Y. Yang, X. Zhang, Y. Chen et al. (27 authors), "From AI for Science to Agentic Science: A Survey on Autonomous Scientific Discovery" | Wrong authors; the survey has Levels 1–4, not 1–3 | Fix authors; see E-32 |
| [3] | A. Dunn et al., "A Survey of the State of the Art in Autonomous Materials Research", *Nat. Rev. Mater.* 2020 | No matching record (Crossref title search) | Unverifiable | Remove, or replace with a verified review |
| [4] | C. Gao et al., "From AI for Science to Agentic Science", 2408.08226 | → "Predictive Multiplicity of Knowledge Graph Embeddings in Link Prediction"; no record under the printed title | Near-duplicate title of [2]; ID unrelated | Remove |
| [5] | Stilgoe, Owen, Macnaghten, *Research Policy* 2013 | ✔ "Developing a framework for responsible innovation", DOI 10.1016/j.respol.2013.05.008 | Real, but cited for AI-for-Science framing and autonomy levels, which are not its topic | Remove from §1 and §4.4 |
| [6] | Y. Feng et al., "Towards Reliable Proof Generation with LLMs: A Neuro-Symbolic Approach", 2505.14479 | ✔ O. Sultan, E. Stern, D. Shahaf; v1 title matches; v11 retitled "Reliable Proof Generation with LLMs via Analogical Retrieval and Symbolic Verification: A Case Study in Euclidean Geometry" | Wrong authors; method misdescribed (E-17) | Fix authors and cite v1 |
| [7] | K. Wang et al., "KnowHD: A Benchmark for Hallucination Detection in Scientific Literature", 2405.09386 | → "Quantum vertex algebra associated to quantum toroidal gl_N"; no standalone KnowHD record | KnowHD is introduced in [8] | Remove; cite [8] |
| [8] | K. Wang et al., 2505.14599 | ✔ G. Xiong, E. Xie, C. Williams et al., "Toward Reliable Scientific Hypothesis Generation: Evaluating Truthfulness and Hallucination in Large Language Models", IJCAI 2025 | Wrong authors | Fix authors |
| [9] | S. Chen et al., "Self-Evolving Curriculum for Large Language Models", 2505.14970 | ✔ X. Chen, J. Lu, M. Kim, D. Zhang et al., "Self-Evolving Curriculum for LLM Reasoning" | Wrong first-author initial; title differs | Fix |
| [10] | Y. Li et al., "EvoCurr: A Curriculum Learning Framework for Complex Decision-Making", 2402.10237 (2024) | → "Radiative-Conductive Heat Transfer Dynamics …"; intended: Y. Cheng, W. Ma, Z. Wang et al., "EvoCurr: Self-evolving Curriculum with Behavior Code Generation for Complex Decision-making", 2508.09586 (2025) | Wrong authors, title, ID and year | Replace |
| [11] | J. Lehman et al., "SOAR: Self-improving Operators for Automated program Refinements", 2403.01524 (2024) | → "Aerosol Jet Printing of High-Temperature Multimodal Sensors …"; intended: J. Pourcel, C. Colas, P.-Y. Oudeyer, "Self-Improving Language Models for Evolutionary Program Synthesis: A Case Study on ARC-AGI", 2507.14172 (ICML 2025) | Wrong authors, title, ID and year | Replace |
| [12] | Z. Luo et al., "Self-Adapting Large Language Models with Minimal Human Supervision", 2404.09827 | → "Triple Higgs couplings at LHC"; intended: A. Zweiger, J. Pari, H. Guo, E. Akyürek et al., "Self-Adapting Language Models", 2506.10943 | Wrong authors, title, ID and year | Replace; merge with [23] |
| [13] | Besold et al., 1711.03902 | ✔ correct | none | none |
| [14] | Garcez & Lamb, "Neurosymbolic AI: The 3rd Wave", *Artif. Intell. Rev.* (2020) | ✔ arXiv 2012.05876 (2020); journal version DOI 10.1007/s10462-023-10448-w, published 2023 | Year of the journal version is 2023 | Fix year or cite arXiv |
| [15] | Mao et al., NS-CL, 1904.12584 | ✔ correct (ICLR 2019) | none | none |
| [16] | Azerbayev et al., "ProofNet: A Benchmark for Autoformalization and Formally-Grounded Language Modeling", 2302.12433 | ✔ "ProofNet: Autoformalizing and Formally Proving Undergraduate-Level Mathematics" | Wrong title | Fix |
| [17] | P. Zheng et al., "miniF2F: A Cross-System Formal-to-Formal Verification Benchmark", 2109.05543 | → "On the optimization of the first weighted eigenvalue"; intended: K. Zheng, J. M. Han, S. Polu, "MiniF2F: a cross-system benchmark for formal Olympiad-level mathematics", 2109.00110 (ICLR 2022) | Wrong author initial, title and ID | Replace |
| [18] | Z. Liu et al., "LLM-SRBench …", 2502.04618 | → "Robust Quantum Control for Bragg Pulse Design …"; intended: P. Shojaee, N.-H. Nguyen, K. Meidani et al., "LLM-SRBench: A New Benchmark for Scientific Equation Discovery with Large Language Models", 2504.10415 (ICML 2025) | Wrong authors, title and ID | Replace |
| [19] | H. Luo et al., "HypoGen: An Automated Hypothesis Generation Framework for Scientific Literature", 2504.12976 | ✔ ID correct: C. O'Neill, T. Ghosal, R. Răileanu, M. Walmsley et al., "Sparks of Science: Hypothesis Generation Using Structured Paper Data" | Wrong authors and title | Fix |
| [20] | T. Hope et al., "Sparks of Science …", 2407.12711 (2024) | → "Teleoperation in Robot-assisted MIS with Adaptive RCM via Admittance Control" | Duplicate of [19] with an unrelated ID | Remove |
| [21] | Z. Jiang et al., "Self-Exploring Language Models: The Power of Self-Generated Preference Data", 2402.10237 | → same heat-transfer paper as [10]; SELM is S. Zhang et al., "Self-Exploring Language Models: Active Preference Elicitation for Online Alignment", 2405.19332 | Wrong ID and authors; cited for SEAL's reward (§2.2–2.3) and for "most self-improving systems" (§1.2), which it does not support | Replace with [12] (SEAL) in §2.2–2.3; see E-07 for §1.2 |
| [22] | G. Team, "Evolving curricula for machine learning", Google Research Blog (2022) | No matching record (arXiv and Crossref title search). The closest arXiv title is Parker-Holder, Jiang, Dennis et al., "Evolving Curricula with Regret-Based Environment Design" (ACCEL), 2203.01302 (2022), an RL environment-design paper that is not about EvoCurr | Unverifiable; cited as co-source for EvoCurr | Remove |
| [23] | Z. Luo et al., "SEAL: Self-Adapting Language Models", MIT CSAIL (2024) | Same work as corrected [12] (2506.10943, 2025) | Duplicate; wrong authors and year | Merge into [12] |
| [24] | W. Yu et al., "Crescent: Evolving a Fully Autonomous Reinforcement Learning Agent for Math Reasoning", 2406.10183 | → "A SART-Based Iterative Inversion Methodology to Infer the Solar Rotation Rate …"; intended: Y. Sun, M. Chen, T. Zhao et al., "The Self-Improvement Paradox: Can Language Models Bootstrap Reasoning Capabilities without External Scaffolding?", 2502.13441 | Wrong authors, title and ID. The §2.2 description ("zero external supervision signals") matches the abstract; note that Crescent labels answers by majority vote | Replace |
| [25] | L. Chen et al., "SynPO: A New Framework for Self-Boosting Language Models", 2405.15842 | → "Model Cascading for Code …"; intended: Q. Dong, L. Dong, X. Zhang et al., "Self-Boosting Large Language Models with Synthetic Preference Data", 2410.06961 (ICLR 2025) | Wrong authors, title and ID; also misused in §2.3 (E-12) | Replace; cite Gao et al. 2210.10760 in §2.3 |
| [26] | Alemohammad et al., 2307.01850 | ✔ correct | none | Add Shumailov et al., *Nature* 2024 (DOI 10.1038/s41586-024-07566-y) and Gerstgrasser et al. 2404.01413 (E-16) |
| [27] | Y. Wang et al., AgentCDM, 2508.11995 | ✔ X. Zhao, S. Zhao, H. Yu, L. Zhang et al. | Wrong authors | Fix |
| [28] | Polu et al., 2202.01344 | ✔ correct | Cited only for benchmarks, though it is the closest prior instance of Loop 1 with a curriculum (E-03) | Also cite in §1.2 and §2 |
| [29] | Trinh, Wu, Le, "Solving Quantitative Reasoning Problems with Language Models", 2401.07923 (2024) | → "Word Boundary Information Isn't Useful for Encoder Language Models"; title belongs to Lewkowycz et al. (Minerva), 2206.14858 (NeurIPS 2022) | Wrong authors, ID and year; does not support the GPT-4 claim (E-26) | Replace the claim and the citation |
| [30] | Y. Lai et al., "BFS-Prover-V2: A Hybrid Approach for Automated Theorem Proving", 2405.18240 (2024) | → "MSPE: Multi-Scale Patch Embedding …"; intended: R. Xin, Z. Zheng, Y. Nie, K. Yuan et al., "Scaling up Multi-Turn Off-Policy RL and Multi-Agent Tree Search for LLM Step-Provers", 2509.06493 (2025) | Wrong authors, title, ID and year; configuration conflated (E-27) | Replace |
| [31] | Cranmer et al., NeurIPS 2020 | ✔ arXiv 2006.11287 | Real, but cited for LLM-SRBench (2025) facts | Move to background (E-29) |
| [32] | Kamienny et al., NeurIPS 2022 | ✔ arXiv 2204.10532 | Same as [31] | Same as [31] |
| [33] | M. Jin et al., "When Large Language Models Can't Do Basic Math, But We Thought They Could", 2405.18042 | → "Visualizing the loss landscape of Self-supervised Vision Transformer"; no record under the printed title | Unverifiable; ID unrelated | Remove (cited in §4.2 and §4.3) |
| [34] | A. Bran et al., "Leveraging Large Language Models for Scientific Discovery", 2311.07362 | → "Volcano: Mitigating Multimodal Hallucination through Self-Feedback Guided Revision"; no record under the printed title | Unverifiable; ID unrelated | Remove (cited in §4.3) |

**References to add** (all verified 2026-12-22):

| Work | Use |
|---|---|
| Lightman et al., arXiv 2305.20050 | Process supervision (E-14) |
| Gao, Schulman, Hilton, arXiv 2210.10760 | Reward-model overoptimization (E-12) |
| DeepSeek-Prover-V1.5, arXiv 2408.08152 | RLPAF (E-03, E-07) |
| LEGO-Prover, arXiv 2310.00656, and its audit, arXiv 2504.03048 | E-03, E-23 |
| LeanAgent, arXiv 2410.06209 | E-03 |
| STP, arXiv 2502.00212 | E-03, E-11 |
| Seed-Prover, arXiv 2507.23726 | E-03, E-27 |
| Lean4Lean, arXiv 2403.14064 | E-39 |
| `sorryAx` audit, arXiv 2608.28639 | E-06, E-15, E-39 |
| Benchmark defects, arXiv 2606.29493 | E-06, E-21 |
| miniF2F-v2, arXiv 2511.03108 | E-06, E-21 |
| FormalAlign, arXiv 2410.10135 | E-21 |
| Wu et al. (autoformalization), arXiv 2205.12615 | E-21 |
| Gerstgrasser et al., arXiv 2404.01413 | E-16 |
| Yi et al., arXiv 2510.16657 | E-06, E-16 |
| Shumailov et al., *Nature* 2024 | E-16 |
| Marks & Tegmark, arXiv 2310.06824 | E-04 |
| Fa & Culjak, arXiv 2604.22080 | E-31 |

## C. Design claims the implementation now answers

All results are for one fragment, ∀x∈ℝⁿ p(x) ≥ 0 with rational coefficients (`forall_real_nonnegative`), on branch `codex/rls-exact-checker`, working tree of 2026-12-22. None of it tests a learning claim: no model has been trained on checker feedback yet.

**Re-measured in this review.**

- `.venv/bin/python -m unittest tests.test_rls tests.test_rls_proof tests.test_rls_gram tests.test_rls_ontology`: **65 tests OK in 70.1 s**. **[verified, run 2026-12-22]**
- `tests.test_rls_lean` (full Lean agreement suite): **4 tests OK in 1,989 s** (wall-clock 33 min, run alongside other Lean jobs on the same machine). The suite asserts that Python accepts every request; that Lean accepts every Python-proved request using only `propext`, `Classical.choice` and `Quot.sound`; that every tampered statement fails in both checkers; and that `sorry` and custom-axiom blocks are rejected. The request set is 3 examples + 250 random proof trees + 250 pilot witnesses (503). `tests/rls/test_lean.py` was edited at 19:15 while the run was in progress, adding 40 random + 2 fixture Gram requests (545 accepted, 105 tampered in the current file). Python had already imported the module, so the run most likely used the earlier version; I cannot confirm which. Either way, there were no failures and no kernel/Lean disagreement. **[verified, run 2026-12-22]**

| Paper claim or gap | Erratum | What the code does | File | Evidence |
|---|---|---|---|---|
| "formal language of the logic subsystem" undefined | E-05 | One statement kind, `forall_real_nonnegative`, with rational coefficients. Evidence is a weighted SOS, a Gram matrix, a partial certificate, a counterexample, or a proof tree over seven rules: `sq`, `const`, `scale`, `add`, `mul`, `lemma`, `cancel`. A `gram` node is also allowed. | `src/ananta/rls/statement.py`, `proof.py`, `gram.py`, `checker.py` | 65 tests OK [verified, re-run] |
| Two-valued outcomes; failure treated as refutation | E-08 | Verdicts `PROVED` / `REFUTED` / `UNKNOWN`. Statuses `CHECKED`, `INVALID`, `INCOMPLETE`, `MALFORMED`, `RESOURCE_LIMIT`. Only an exact rational point with a negative target value refutes (`target.negative_at_point`). Invalid evidence leaves the goal `UNKNOWN`. | `src/ananta/rls/checker.py` | Unit tests [verified, re-run] |
| "specific axiom or theorem that was violated" | E-13 | Closed rule-ID set with tree paths and witnesses: `proof.identity_mismatch` and `sos.identity_mismatch` (with the exact residual polynomial), `proof.negative_weight`, `proof.negative_constant`, `proof.multiplier_not_strict`, `proof.quotient_mismatch`, `proof.bad_substitution`, `proof.unknown_lemma`, `gram.not_psd` (with a rational vector v such that vᵀQv < 0), `partial.negative_residual`, `request.limit`, and others. | `src/ananta/rls/checker.py`, `proof.py`, `gram.py` | Unit tests [verified, re-run] |
| "undecidable" verification; cost | E-35 | The kernel checks only supplied evidence: exact rational polynomial identity, plus an LDLᵀ PSD decision for Gram matrices. Hard caps apply: `MAX_NODES = 2048`, `MAX_DEPTH = 32`, `MAX_LEMMAS = 64`, `MAX_BASIS = 128`, `MAX_RESULT_BITS = 2048`. Exceeding a cap returns `RESOURCE_LIMIT`, never a verdict. | `src/ananta/rls/proof.py`, `gram.py`, `polynomial.py` | Journal: 7,756/7,756 pilot certificates replayed, 7,756/7,756 corrupted ones rejected [measured by journal, `ANANTA_RESEARCH.md`; not re-run here] |
| Lemma admission "If the proof is successful"; dependencies | E-23, E-37 | Lemma IDs are SHA-256 hashes of the canonical statement. Every lemma proof is replayed inside each request. A lemma may cite only earlier lemmas. `PROVED` returns the transitive dependency set. | `src/ananta/rls/statement.py`, `proof.py` | Unit tests [verified, re-run] |
| Knowledge-base schema; "retract faulty axioms" (§6.4) | E-05, E-21, E-37 | Append-only, content-addressed JSONL store with statuses `AXIOM`, `THEOREM`, `CONJECTURE`, `REFUTED`, `OBSERVATION`, `HEURISTIC`, `STALE`, and a use policy per status. Only `Source.HUMAN` may add an `AXIOM`. A `THEOREM` needs a kernel proof **and** replay agreement; a disagreement raises `Disagreement` and records nothing. `REFUTED` needs a checked counterexample. `invalidate()` makes all transitive dependents `STALE`. `without()` supports removal ablations. Snapshots are a hash chain. Edited, reordered or truncated logs are rejected on reload. | `src/ananta/rls/ontology.py` | 22 tests, e.g. `test_model_never_writes_an_axiom`, `test_disagreement_records_nothing`, `test_invalidation_propagates_to_dependents`, `test_forged_theorem_with_matching_id_is_rejected`, all OK [verified, re-run as part of the 65] |
| Verifier bug exploited by RL; "governance" | E-15, E-39 | A second checker: each Python-proved `proof`/`gram` request is translated into a structural Lean 4 + Mathlib proof (`sq_nonneg`, `mul_nonneg`, `add_nonneg`, lemma instantiation, `nonneg_of_mul_nonneg_right`, with `ring` used only for exact identities). `#print axioms` must report only `propext`, `Classical.choice`, `Quot.sound`. The Lean toolchain and Mathlib are pinned at `v4.38.0-rc2` (Mathlib rev `3b556f8…`). | `src/ananta/rls/lean.py`, `formal/AnantaFormal/` | Journal: Lean accepted **503/503** kernel-proved requests (3 examples, 250 random trees, 250 pilot witnesses) and rejected **63/63** tampered statements, one run of 772 s [measured by journal]. Re-run: see above. `sorry` and custom-axiom blocks are rejected by test. |

**Limits a reader should know** [inferred from reading the code]:

1. **The Lean statements depended on the kernel; fixed in PR #8.** The earlier wording here, that the Lean statement was "produced by code shared with the kernel", was imprecise. On the kernel branch, `lean.py` rendered goal and lemma polynomials from the raw JSON with its own `_poly`. The real dependence was elsewhere:
   - lemma theorems were named by the claimed id, which only the kernel checked against its statement;
   - one renderer wrote both statement and proof;
   - nothing outside the kernel validated the raw request;
   - Gram evidence went through the kernel's `encode` and `terms_of`.

   PR #8 moves every theorem statement and lemma name into `src/ananta/rls/lean_statement.py`, which imports only the standard library; an AST test enforces this. Two kernel bugs were injected: `terms_of` drops a term, and `encode` flips a sign. Under them, the old replay accepted 3 of the 4 proofs the buggy kernel PROVED; the new one accepts none [measured]. Header and proof still share one generated Lean file. A comparator check (`con-leche --module --compare`) works in a prototype at about 31 s per batch [measured, one run], but is not integrated.
2. **The mutation suite was narrow; widened in PR #8.** `tamper()` added 1 to the first coefficient of the goal. PR #8 adds six classes over 23 requests: drop a term, add a term, change an exponent, swap two variables, scale by −3/2, and claim 0 < P.
   - Lean rejects all 128 tampered blocks and accepts the 23 honest ones.
   - Python returns UNKNOWN on all 105 request tampers [measured].

   The swap covers altered binders. The statement kind has no hypotheses, so the strict claim stands in for a strengthened statement.
3. **There is a single external kernel.** Lean's C++ kernel is the second checker. No third kernel (Lean4Lean or nanoda) is run.
4. **No learning loop exists.** E-14, E-16, E-20, E-23 and E-34 remain untested hypotheses. `src/ananta/sleb/`, the curriculum, and the matched-compute evaluation are not built (design doc §3 table).
5. **Autoformalization and empirical knowledge are out of scope by design.** There is no text input. `OBSERVATION` and `HEURISTIC` exist as statuses but have no producer.

## D. Claims to withdraw or reframe

| # | Claim (where) | Action | Why | Erratum |
|---|---|---|---|---|
| W1 | The novelty is the "synergistic and recursive integration" of self-learning and verification (Abstract, §1.2, §5.1, §7) | **Withdraw** as stated. **Reframe** as an epistemic discipline for an existing pattern | The pattern was already established by 2023–2025 (Polu 2022, LEGO-Prover, RLPAF, LeanAgent, STP, Seed-Prover) | E-03 |
| W2 | "perfect", "non-learnable", "incorruptible" feedback; "prevent the model from learning to cheat" (§1.2, §2.3, §4.1) | **Withdraw**. Use "sound relative to a pinned trusted base and the formal statement; incomplete" | Contradicted by §6.1 and §6.3 and by documented exploits (`sorryAx`, benchmark defects) | E-06, E-15, E-36 |
| W3 | Autoformalized text becomes "new axioms or theorems" after a consistency check (§3.3) | **Withdraw**. Use CONJECTURE until proved; never an axiom | Consistency is not fidelity, and it is not decidable in general | E-21 |
| W4 | RLS "overcom[es] the traditional knowledge acquisition bottleneck" (Abstract, §3.3, §5.1, §7) | **Reframe** as a hypothesis | §6.2 itself says growth is "contingent on" autoformalization, and lemma growth is conservative | E-03, E-24, E-37 |
| W5 | The system will "discover its own novel mathematical truths" and do "meta-learning … hallmark of genuine intelligence" (§3.3, §7) | **Withdraw** | Lemmas are consequences of the base, and the rules are fixed | E-24 |
| W6 | "close the remaining performance gap … near-perfect reliability … more elegant proofs" (§4.1) | **Withdraw**. Replace with a test protocol | No evidence; the library-learning audit found no gain at matched compute | E-23, E-28 |
| W7 | Process feedback is "much more powerful" than outcome feedback (§2.3, §7) | **Reframe** as an open question | Matched-budget evidence is mixed, and step rewards induce hacking | E-14 |
| W8 | Physics constraints guide "exclusively toward physically plausible hypotheses" and "ensure" consistency (§4.2) | **Reframe**. Exact dimensional checks only with declared units; everything else is a scoped prior | Conservation laws require a system model; hard filters reject correct novel laws | E-30 |
| W9 | Hypotheses become "verifiably plausible" (§4.3, §4.4) | **Withdraw**. Use "not refuted within budget; premises identified" | Entailed means not novel; merely consistent is a weak check | E-31 |
| W10 | Formal ACH gives "much stronger guarantees of analytical rigor" (§3.2, §5.1) | **Reframe** as "exact relative to the formalization of evidence" | Binary consistency cannot express evidential support | E-19 |
| W11 | Logic-derived signals are "richer … than any empirical performance metric" (§5.1) | **Reframe** as a hypothesis for experiment M8 | Provability and proof length are unknown before solving | E-34 |
| W12 | RLS is "a key enabling technology for achieving Level 3 agency" and "ensures" rigour (§4.4) | **Reframe**. It checks the formal part of an agent's claims | Untestable as stated; the cited taxonomy has four levels | E-32 |
| W13 | "We evaluate the potential impact … on key … benchmarks" (Abstract) | **Withdraw**. Use "We discuss" | No evaluation in the paper | E-02 |
| W14 | GPT-4 "falter[s]" [29]; BFS-Prover-V2 is "state-of-the-art" on both benchmarks with "the same model" (§4.1) | **Correct and date-stamp** | Wrong citation; configurations conflated; the field has since saturated miniF2F | E-26, E-27 |

## E. What the corrected paper can honestly claim today

Each item is backed by a file in this repository or by a verified source. The tag gives the evidence class.

1. **A precise problem statement.** Coupling a learner to a formal checker is established practice. What is under-specified in existing systems is *which checked outcomes may become training labels or reusable knowledge, and on what evidence*. RLS answers this with a closed set of record statuses and use policies. [verified: E-03 sources; `src/ananta/rls/ontology.py`]
2. **A sound kernel for one exact fragment.** The fragment is ∀x∈ℝⁿ p(x) ≥ 0 over ℚ[x]. The kernel issues PROVED only on a checked certificate or proof tree, REFUTED only on an exact rational counterexample, and UNKNOWN otherwise. Typed rule IDs and re-checkable witnesses accompany each verdict. [measured: 65 unit tests pass; the journal's 7,756/7,756 pilot replay with 7,756/7,756 corruptions rejected]
3. **Independent replay with an axiom audit.** Kernel-proved proof trees are replayed as structural Lean 4 + Mathlib proofs with only the three standard axioms. In the journal's run Lean agreed on 503/503 accepted requests and rejected 63/63 tampered statements. My re-run of the suite in this review passed with no disagreement (§C). The caveats are that the statement encoder is shared with the kernel and the mutation set is narrow (§C). [measured]
4. **A library whose admission rule makes §6.2's explosion risk structural rather than probabilistic.** Model output never becomes an AXIOM. A THEOREM requires agreement between the kernel and the replay checker, and records the exact lemmas used. Retraction propagates staleness to dependents, and removal views allow ablations. [measured: `tests/rls/test_ontology.py`, 22 tests]
5. **A falsifiable research programme instead of projections.** The open claims are now stated as experiments with refutation conditions at matched compute: process versus outcome labels (E-14); lemma utility by removal ablation (E-23, E-28); logic-derived versus SEC versus random curricula (E-34); in-loop diagnostics versus output filtering (design doc §2, claims C1–C5). [inferred: design]
6. **What it cannot claim yet.** That any of the following works: training on checker feedback, lemma libraries, autoformalization, or physical-law filtering. That RLS beats any baseline. Anything beyond the polynomial-nonnegativity fragment. [verified: absence of `src/ananta/sleb/` and evaluation code; design doc §3]

**Suggested corrected title.** "A Recursive Logic Subsystem: Status-Typed Verified Libraries for Self-Improving Provers — Design, Safeguards, and an Exact Reference Implementation".

**Suggested corrected abstract (ready to paste).**

> Language models used for scientific and mathematical reasoning need feedback they cannot fool and knowledge they can safely reuse. Coupling a model to a formal verifier, and growing a library of verified lemmas, are now standard in neural theorem proving; less settled is the epistemic discipline of such loops: what may become a training label, what may enter the library, and on what evidence. We propose the Recursive Logic Subsystem (RLS), which fixes these choices. A small trusted kernel returns three-valued verdicts (proved, refuted by an exact counter-witness, or unknown) with typed diagnostics. Only statements whose proofs are accepted by the kernel and independently replayed become reusable theorems; model output, including autoformalized text, never becomes an axiom; and every theorem records its dependencies, so retracting a premise invalidates its consequences. We implement RLS for universally quantified real polynomial nonnegativity with rational coefficients, replay its proofs in Lean 4 with Mathlib under an axiom audit, and report agreement on all tested proofs and rejection of all tampered statements. We do not yet train a model; we state the learning claims (process versus outcome labels, lemma utility, verifier-derived curricula) as matched-compute experiments with explicit refutation conditions, and we list the residual risks: shared encoders between checkers, misformalized goals, and diversity collapse.

## F. Counts

**Text errata (§A, 41 entries).** Each entry is counted under its primary category; secondary categories are noted in the entries.

| Category | S1 | S2 | S3 | S4 | Total |
|---|---|---|---|---|---|
| `LOGIC` logical inconsistency | 1 (E-15) | 5 (E-08, E-24, E-31, E-36, E-37) | 3 (E-09, E-11, E-38) | 0 | 9 |
| `UNSOUND` unsound design claim | 2 (E-06, E-21) | 2 (E-30, E-32) | 1 (E-35) | 0 | 5 |
| `UNSUP` unsupported claim | 1 (E-03) | 7 (E-02, E-14, E-16, E-23, E-28, E-39, E-41) | 4 (E-04, E-18, E-19, E-34) | 1 (E-22) | 13 |
| `CITE` citation error, in text | 0 | 0 | 6 (E-07, E-12, E-17, E-26, E-27, E-29) | 1 (E-25) | 7 |
| `MISSING` missing definition | 1 (E-05) | 3 (E-01, E-13, E-20) | 2 (E-33, E-40) | 1 (E-10) | 7 |
| **Total** | **5** | **17** | **16** | **3** | **41** |

**Bibliography (§B, 34 entries).**

| Defect | Count |
|---|---|
| At least one defect | 30 |
| Printed arXiv ID resolves to an unrelated paper | 15 |
| No record found under the printed title | 5 |
| Wrong authors | 16 |
| Cited for a claim the work does not make | 7 |
| Clean | 4 |

The categories overlap.
