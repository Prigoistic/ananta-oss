# RLS paper digest

*A Critical Analysis of the Proposed Recursive Logic Subsystem for Self-Learning LLMs in Scientific Discovery*

Sections: a. header, b. thesis, c. section summary, d. architecture as stated, e. challenges and mitigations, f. roadmap and evidence, g. claims versus evidence, h. technical problems, i. implementable mechanisms, j. cited works to follow up.

## a. Header

| Field | Value |
| --- | --- |
| Title | A Critical Analysis of the Proposed Recursive Logic Subsystem for Self-Learning LLMs in Scientific Discovery |
| Author (title page) | Priyam Ghosh, Ananta Research |
| Date | September 13, 2025 (title page; PDF created 2025-09-13 17:11 IST) |
| Length | 18 A4 pages. Body pp. 1–16, references pp. 17–18 (34 entries). |
| Figures and tables | Two raster figures: Fig. 1 on p. 4 and Fig. 2 on p. 15. No tables. §5.1 says "The table below reveals…", but the PDF contains no table. |
| Mathematics | No numbered equation, definition, theorem or algorithm. The only formula is an inline term typeset as `\|A_{bt}\|` in §2.1, describing SEC's absolute advantage (probably intended as $\lvert\hat A_t\rvert$). |
| Kind of paper | Conceptual analysis. No implementation, experiment, dataset or new result. It calls itself an analysis of "a hypothetical research proposal". §1 names the proposal as "’A Recursive Logic Subsystem for Self-Learning Large Language Models in Scientific Reasoning’", but the reference list omits it. This paper is therefore the only available specification of RLS. |
| Absent topics | HMTT, tokenization, SLEB or energy-based learning ("energy" occurs only in "conservation of energy"), the word "ontology", first-order logic, description logic, Datalog, RDF/OWL, Isabelle, Coq. |
| Public copy | ResearchGate publication 395473790, linked from the README. |
| Digest provenance | Prepared 2026-12-22 from `pdftotext -layout` output. Both figures and pp. 4, 5, 8, 12, 13 and 15 were inspected as images. Quotations are verbatim. Line-break hyphenation is removed and italics are dropped. Typesetting artifacts are kept: the PDF prints `”` for opening and closing quotes, "-¿" for "->", and stray "‘" characters at the ends of §1.2, §4.4 and §6.3. Bibliographic checks in h.5 and j used title searches of arXiv and proceedings pages on 2026-12-22. Full texts were not read except where stated. |

## b. Thesis

The paper argues that a reliable "AI scientist" needs two capabilities that existing systems develop separately: autonomy through self-learning (adaptive curricula and self-generated training data) and reliability through symbolic verification. It claims that the RLS's "innovation lies not in its individual parts, but in their synergistic and recursive integration" (Abstract). A generative LLM proposes hypotheses, proofs and synthetic data. A formal logic engine verifies them and returns structured, step-level feedback that acts as "a perfect, non-learnable ”reward model”" for reinforcement learning (Loop 1, Logic → LLM). The improved LLM then grows the engine's knowledge base by autoformalizing literature and proposing lemmas for the engine to prove (Loop 2, LLM → Logic). The paper says this overcomes symbolic AI's knowledge-acquisition bottleneck. It projects gains on formal theorem proving, equation discovery and hypothesis generation, and presents RLS as an enabler of "Level 3" agentic science. Finally, it names three hard problems: the cost of verification inside RL, the brittleness of formal systems and autoformalization, and mutually amplifying errors between the two loops. It treats these as a research roadmap and reports no implementation or experiment of its own.

## c. Section-by-section summary

**Abstract.** Positions RLS as a synthesis of "self-learning through synthetic data generation, rigorous logical verification via neuro-symbolic integration, and dynamic curriculum learning", compared against SEC, SEAL and AgentCDM. It claims a "high-fidelity, process-based training signal" and knowledge-base growth "through autoformalization". It names MiniF2F, ProofNet, LLM-SRBench, HypoGen and TruthHypo, and three challenges: "computational cost, the brittleness of formal systems, and the risk of misaligned error propagation".

**§1 The Emerging Paradigm of Self-Learning Systems with Verifiable Reasoning.** LLMs show "factual ”hallucination,”", struggle "with rigorous, formal deduction" and are inconsistent "when faced with superficial problem variations", suggesting "a reliance on pattern matching rather than genuine, deep reasoning". TruthHypo shows models "struggle to generate truthful hypotheses". The section introduces the analysed proposal.

- **§1.1 Deconstructing the Proposed Solution.** Splits the title into three concepts. *Self-Learning* covers curriculum learning (SEC, EvoCurr) and self-generated training data (SOAR, SEAL). The *Recursive Logic Subsystem* is a neuro-symbolic "formal verifier" working "against a set of axioms and rules", where "recursive" means "a dynamic, two-way interaction". *Scientific Reasoning* covers theorem proving (MiniF2F, ProofNet), symbolic equation discovery (LLM-SRBench) and hypothesis generation (HypoGen).
- **§1.2 Central Thesis.** The novelty is "synergistic and recursive integration". The logic subsystem supplies "a perfect, interpretable feedback signal", and the LLM extends "the logic subsystem’s knowledge base". By analogy, the self-learning component plays "the creative theorist" and the logic subsystem "the unforgiving experimentalist".
- **Figure 1** (p. 4) is transcribed in d.1.

**§2 The Self-Learning Engine: Architectures of Autonomous Improvement.**

- **§2.1 Dynamic Curriculum Learning.** SEC treats curriculum selection as a non-stationary multi-armed bandit, rewards arms with absolute advantage and updates values by TD(0). EvoCurr pairs a solver LLM with a curriculum-generation LLM and uses threshold-based escalation. Limitation: "They optimize the path through a known territory but cannot explore beyond its borders."
- **§2.2 Self-Improvement via Synthetic Data Generation.** SOAR alternates "Sample&Refine" and "Learning" on successful and failed traces. SEAL produces "self-edits", fine-tunes on them and uses RL on downstream performance. Crescent synthesizes math QA "with zero external supervision signals". SynPO generates its own synthetic preference data.
- **§2.3 The Critical Weakness: The Unreliability of the Reward Signal.** SEC's advantage "does not guarantee logical correctness". EvoCurr's thresholds are "coarse, binary". SEAL's downstream reward is "”black box” evaluation" that can reinforce "spurious correlations or logically unsound reasoning chains". Model collapse follows [26]. Proposed fix: the logic subsystem acts as a "”Formal Reward Modeler.”" with step-level vector feedback, giving "”process-based reinforcement.”"

**§3 The Neuro-Symbolic Core: A Recursive Architecture for Logical Grounding.**

- **§3.1 Architectures for Neuro-Symbolic Integration.** Pairs a proposer with a verifier. The implementation is modelled on geometry proof generation [6], with a verifier that "could be built upon" an SMT solver such as Z3 and that returns categorical errors. The paper claims this internalizes KnowHD-style hallucination checks for formal domains.
- **§3.2 Beyond Verification: Structured Reasoning Paradigms.** Describes AgentCDM's seven-step ACH protocol. RLS would turn hypotheses into "formal logical claims" and evidence into "logical predicates", so that evaluating the matrix becomes "automated deduction".
- **§3.3 The ”Recursive” Loop: A System That Learns How to Reason.** Loop 1 guides the LLM: verification feedback drives RL fine-tuning. Loop 2 expands the knowledge base through autoformalization and automated lemma discovery. "Recursive" is said to imply "a profound form of meta-learning".

**§4 The Application Frontier: From Formal Mathematics to Agentic Science.**

- **§4.1 Advancing Automated Theorem Proving.** Cites BFS-Prover-V2 (95.08% on the MiniF2F test set, 41.4% on ProofNet). Predicts that lemma libraries could "close the remaining performance gap" and reach "near-perfect reliability".
- **§4.2 Grounding Symbolic Equation Discovery.** LLM-SRBench (LSR-Transform, LSR-Synth) has a state of the art of 31.5%. RLS would pre-load conservation laws, dimensional analysis and boundary conditions and reject equations that violate them.
- **§4.3 Ensuring Truthfulness in Hypothesis Generation.** Builds on HypoGen's Bit-Flip-Spark schema and on TruthHypo and KnowHD. RLS would keep "a dynamic, formal knowledge graph" and require a formally verified reasoning chain from each hypothesis to known facts.
- **§4.4 A Cornerstone for Agentic Science.** Describes Levels 1–3 and a four-step loop (Observe and Learn, Hypothesize, Experiment, Analyze and Refine). RLS is the "”intellectual conscience”".

**§5 A Comparative Framework for Advanced Reasoning Systems.**

- **§5.1 Elaboration and Analysis.** Compares RLS with three groups. Against SEC and EvoCurr, RLS is a data *generator* rather than a scheduler and has logic-derived difficulty signals. Against AgentCDM, it moves from "”reasoning-as-a-protocol” to ”reasoning-as-a-provable-computation.”" Against static neuro-symbolic provers, it has a co-evolving knowledge base. The table this section mentions is missing.

**§6 Critical Assessment: Inherent Challenges and Future Trajectories.**

- **§6.1** covers computational overload.
- **§6.2** covers brittleness and incompleteness: autoformalization can introduce a flawed axiom, and explosion follows.
- **§6.3** covers error propagation in both directions.
- **§6.4** asks four research questions.
- **Figure 2** (p. 15) is transcribed in d.1.

**§7 Conclusion: Toward a New Generation of AI Scientists.** Restates the thesis. The system "learns to iteratively improve its own fundamental reasoning framework—a form of meta-learning that is a hallmark of genuine intelligence". The challenges are "a clear and compelling research roadmap".

## d. The proposed RLS architecture, as stated

### d.1 Figures

**Figure 1 (p. 4).** Caption: "Conceptual diagram of the Recursive Logic Subsystem (RLS) architecture. It illustrates the dual feedback loops between the generative LLM and the formal logic engine, facilitating both self-improvement and knowledge base expansion."

The labels below are transcribed from the image, with spelling as printed.

- Title: "Recursive Logic Subsystem (RLS) Architecture: Dual Feedback for Autonmous Scientfic Discovery".
- Boxes: "Generative LLM (Proposer)", "Formal Logic Engine (Verifier)", "Formal Logic Engic Base", "Verifiability, Error Type", "Autoformalization (Knowledge Update)".
- From LLM to Verifier: an upper arc labelled "Propose: Hypothisis, Reasoning Chain, Synthetic Data" (one glyph of "Reasoning" is damaged), plus an unlabelled straight arrow.
- A large return arc runs from the Verifier through the "Autoformalization (Knowledge Update)" box and back up into the LLM.
- Thin arrows labelled "Verify & Feedback" point to the LLM and to the Autoformalization box.
- A thin arrow labelled "Feedback: Validity, Error Type" points up into the **Verifier**.
- A chain of arrows: Verifier → "Formal Logic Engic Base" → "Verifiability, Error Type". Another arrow, labelled "Fine-tuining & (Knowledge Update)", points into "Verifiability, Error Type".
- Footer arrow: "Autonmous Scientific Discovery Loop".

As drawn, the figure contradicts the text in three ways (see h.6). It routes autoformalization from the Verifier toward the LLM, while the text's Loop 2 runs from the LLM into the knowledge base. It has no edge from autoformalization into the knowledge base. And it points validity feedback at the Verifier rather than the LLM.

**Figure 2 (p. 15).** Caption: "Diagram illustrating the potential for catastrophic error propagation and knowledge corruption in a misaligned recursive system. A flaw in one component can be amplified by the other, leading to a breakdown of reliability."

The image is titled "Catastrophic Error Propagation and Knowledge Corruption in a Misaligneed Recursive System". It shows a chain of gears shrinking in size, labelled "Initial Flaw", "Misinterpreted Information", "Distorted Data", "Distorted Data" and "Corupted Knowledge". Three curved, double-headed arrows join the later gears back to the initial flaw. It illustrates the risk and specifies no mechanism.

### d.2 Components

| Component | Names used in the paper | Role as stated (verbatim) | § |
| --- | --- | --- | --- |
| Proposer | "Generative LLM (Proposer)" (Fig. 1); "”generator” or ”proposer,”" (§3.1); "self-learning engine" | "The self-learning engine provides the creative, exploratory fuel, constantly generating new hypotheses, reasoning chains, and potential knowledge." | 1.2, 3.1 |
| Self-learning machinery | "Dynamic Curriculum Learning" (foundational layer); "Self-Improvement via Synthetic Data Generation" (advanced layer) | Curricula: "intelligently selecting the order and difficulty of training examples". Synthetic data: "a model’s outputs—be they refined program solutions or explicit update directives—are used as training data for subsequent iterations". | 1.1, 2.1, 2.2 |
| Verifier | "Formal Logic Engine (Verifier)" (Fig. 1); "Recursive Logic Subsystem"; "”verifier” or ”reasoner.”"; "”Formal Reward Modeler.”" | "A logic subsystem acts as this missing component: a formal verifier that can check the logical soundness of the LLM’s outputs against a set of axioms and rules." "The logic subsystem … can serve as a perfect, non-learnable ”reward model” for any task that can be formalized." | 1.1, 2.3, 3.1 |
| Prover (Loop 2 only) | the logic subsystem in a second role | "The LLM would propose the formal statement of the lemma to the logic subsystem, which would then take on the role of a prover, attempting to formally derive the proposed lemma from its existing set of axioms and theorems." | 3.3 |
| Knowledge base | See d.3 | "a dynamic, co-evolving knowledge base" | 3.3 |
| Recursion mechanism | "dual loop": Loop 1 (Guidance), Loop 2 (Expansion); "propose-verify-update" cycle | See d.5 | 3.3, 6.1 |
| Reasoning-structure enforcer | formalized ACH | "It can be used to actively structure the LLM’s entire reasoning process, imposing a formal discipline that mitigates cognitive biases and ensures comprehensive analysis." | 3.2 |

### d.3 The knowledge base

The paper never uses the word "ontology". Every description of the knowledge layer follows, verbatim.

- §1.1: "a set of axioms and rules".
- §3.1: "Every statement generated by the LLM is not taken on faith but is immediately subjected to rigorous scrutiny against the system’s axiomatic knowledge base. This ensures that the entire reasoning process, not just the final output, is grounded in and consistent with the system’s formal understanding of the domain."
- §3.1: "Each generated step, which might invoke a theorem from a predefined dictionary, is then passed to the formal verifier."
- §3.3: "new axioms or theorems being added to the symbolic knowledge base"; "the new lemma is added to the formal knowledge base"; "a dynamic, co-evolving knowledge base"; "The system is no longer constrained by its initial, hand-coded set of rules."
- §4.1: "the system could build up its own library of powerful, domain-specific theorems".
- §4.2: "The symbolic component could be pre-loaded with a formal knowledge base of fundamental scientific principles, such as conservation laws (e.g., conservation of energy, momentum), principles of dimensional analysis, and known boundary conditions for the domain in question."
- §4.3: "The logic subsystem would maintain a dynamic, formal knowledge graph of established scientific facts, continuously updated via the recursive autoformalization loop."
- §4.4, step 4: "formally incorporate the new findings into its knowledge base".
- §5.1: "The verifier’s knowledge base—its dictionary of theorems and axioms—is fixed" (describing prior systems); RLS makes it "a dynamic, growing repository of formal knowledge".
- §6.3: "the symbolic logic base"; "plausible but ultimately incorrect ”facts” into the formal knowledge base".
- §6.4: "the initial axiomatic base provided to the logic subsystem"; "the dynamically evolving knowledge base"; "retract faulty axioms that the system has learned".

The paper gives the knowledge base no schema. It defines no record types, does not distinguish axioms from theorems, facts or observations, and records no provenance, scope, versions or dependencies.

### d.4 Formal languages, logics and tools named

| Named | Where and how |
| --- | --- |
| SMT solver, Z3 | §3.1, as a possible verifier engine: "could be built upon a robust engine like a Satisfiability Modulo Theories (SMT) solver (e.g., Z3)". §6.1: "SMT solvers … can be computationally expensive and, in the worst case, undecidable [6]". |
| Lean, Metamath | §4.1, only as the systems in which MiniF2F is formalized: "formalized in systems like Lean and Metamath". |
| "the formal language of the logic subsystem" | §3.3. Never specified. |
| "formal logical claims", "logical predicates" | §3.2, for formalized ACH. |
| "knowledge graph" | §4.3. No rule language given. |
| Classical logic | §6.2 invokes "the principle of explosion". §6.4: "extended beyond classical logic". |
| "probabilistic logics, fuzzy logic, or other formalisms for reasoning under uncertainty" | §6.4, as an open question. |

The paper names neither first-order logic nor any decidable fragment, description logic, Datalog, OWL/RDF, type theory or proof certificates.

### d.5 The loops, verbatim

**Loop 1 (§3.3).** The PDF prints "-¿" where "->" was intended. "Loop 1 (Logic -¿ LLM): The Guidance Loop. This is the primary feedback mechanism. As established in Section 2, the logic subsystem verifies the LLM’s generated outputs (e.g., proof steps, reasoning chains, synthetic data). It provides structured, granular feedback on logical validity. This feedback serves as a high-quality, process-based training signal that is used to fine-tune the LLM via reinforcement learning. This loop continuously improves the LLM’s ability to generate logically sound and coherent reasoning, making it a more effective ”proposer” over time."

**Loop 2 (§3.3).** "Loop 2 (LLM -¿ Logic): The Expansion Loop. This is the novel and truly recursive step, where the LLM, having been improved by the logic subsystem, now contributes to the enhancement of the logic subsystem itself. This addresses the primary historical weakness of symbolic AI: the knowledge acquisition bottleneck, or the immense difficulty of manually encoding a comprehensive body of world knowledge into a formal system. The LLM acts as an automated knowledge engineer, bridging the gap between the unstructured world of human knowledge and the structured world of the formal system. This loop can manifest in at least two critical ways:"

> • **Autoformalization of New Knowledge:** The LLM can be tasked with reading new, unstructured scientific texts—such as a newly published paper on arXiv or a chapter from a textbook. It would then use its natural language understanding and generation capabilities to perform autoformalization: the process of translating informal, natural language statements into the formal language of the logic subsystem. This is a central goal of benchmarks like ProofNet, which provides parallel data of informal and formal mathematical statements to train such capabilities [16]. A successful autoformalization, verified for consistency by the existing logic system, would result in new axioms or theorems being added to the symbolic knowledge base.
>
> • **Automated Lemma Discovery:** As the system solves a large number of problems in a specific domain, the LLM can be trained to identify recurring patterns, intermediate results, or sub-proofs that are frequently useful. It can then hypothesize these patterns as potentially generalizable new lemmas. The LLM would propose the formal statement of the lemma to the logic subsystem, which would then take on the role of a prover, attempting to formally derive the proposed lemma from its existing set of axioms and theorems. If the proof is successful, the new lemma is added to the formal knowledge base. This makes future reasoning more powerful and efficient, as the system can now invoke this proven shortcut in a single step.

The closing paragraph of §3.3:

> This recursive architecture transforms the symbolic component from a static, brittle verifier into a dynamic, co-evolving knowledge base. The system is no longer constrained by its initial, hand-coded set of rules. It can actively learn and incorporate new scientific knowledge as it is discovered by humans (via autoformalization), and even discover its own novel mathematical truths (via lemma discovery). The term ”recursive” thus implies a profound form of meta-learning: the system is not just learning to solve problems within a fixed framework; it is learning to iteratively improve its own underlying reasoning framework.

**The verifier step and repair loop (§3.1).**

> A highly plausible implementation of this architecture can be modeled on recent work in automated proof generation for geometry [6]. In such a system, the LLM is tasked with generating a proof, one step at a time. Each generated step, which might invoke a theorem from a predefined dictionary, is then passed to the formal verifier. This verifier, which could be built upon a robust engine like a Satisfiability Modulo Theories (SMT) solver (e.g., Z3), checks the step for logical validity. It ensures that the theorem call syntax is correct, that all premises required by the theorem have been established by the problem statement or previous proof steps, and that the step contributes toward the final goal. If a step is invalid, the verifier does not simply reject it; it provides structured, categorical feedback, identifying the specific type of error (e.g., syntax violation, premise violation, goal not reached). This feedback is then passed back to the LLM, which can use it to revise its attempt in an iterative loop until a valid proof is constructed [6].

**The feedback signal (§2.3).**

> Consider a self-learning loop for mathematical theorem proving. The LLM generates a proof attempt, which constitutes a piece of synthetic data. Instead of receiving a simple scalar reward based on whether the final conclusion matches a known solution, the logic subsystem can verify each individual step of the generated proof. The ”reward” signal is no longer a single number but a structured, high-dimensional vector indicating precisely which steps were logically valid and which were not. It can even provide the specific axiom or theorem that was violated in an invalid step. This transforms the learning problem from simple ”outcome-based reinforcement” to a much more powerful ”process-based reinforcement.” The LLM is no longer being trained merely to guess the right answer; it is being trained to produce a valid logical argument. This feedback is dense, precise, and directly targets the reasoning process itself, providing a robust, reliable, and incorruptible signal to guide the self-improvement loop and prevent the model from learning to cheat or reinforcing flawed logic.

**The "propose-verify-update" cycle (§6.1).** The paper names this cycle but never defines its update step beyond "fine-tune the LLM via reinforcement learning" (§3.3) and "gradient-based updates for every piece of synthetic data" (§6.1).

**Formalized ACH (§3.2).** The AgentCDM protocol is: "(1) Propose Hypotheses by treating each agent’s conclusion as a competing claim; (2) List all discrete pieces of Evidence from the agents’ responses; (3) Construct a Hypothesis-Evidence Matrix and evaluate the consistency (+) or inconsistency (-) of each piece of evidence with each hypothesis; (4) Refine the matrix through critical self-examination; (5) Draw a Preliminary Conclusion based on the hypothesis with the fewest inconsistencies; (6) Actively Challenge the conclusion to stress-test its robustness; and (7) State a Final Analytic Report [27]." The RLS version: "Hypotheses generated by the LLM could be translated into formal logical claims. Evidence could be extracted and represented as logical predicates. The evaluation of the matrix would then become a process of automated deduction, where the symbolic engine programmatically checks for consistency or contradiction between each evidence predicate and each hypothesis claim."

**Agentic discovery loop (§4.4).**

> 1. Observe and Learn: The agent would continuously ingest new scientific literature, using its LLM component to read and understand the text and its recursive loop to autoformalize key findings, thereby updating and expanding its formal knowledge base.
> 2. Hypothesize: The agent’s self-learning engine, guided by the constraints of its logic subsystem, would generate novel, logically consistent, and verifiably plausible hypotheses about gaps or contradictions in its knowledge base.
> 3. Experiment: The agent would then design experiments to test these hypotheses. This could involve writing code to run simulations, querying databases, or even controlling automated robotic laboratory equipment.
> 4. Analyze and Refine: The agent would analyze the results of its experiments, formally incorporate the new findings into its knowledge base, and begin the cycle anew, generating further hypotheses based on its updated understanding.

**Logic-derived curriculum (§5.1).** "Furthermore, its logic subsystem provides a far more sophisticated and meaningful metric of ”difficulty” and ”learning gain” than the proxies used by SEC (”absolute advantage”) or EvoCurr (task success rates). Logical complexity, provability, and the number of deductive steps required are richer, more principled signals for guiding a curriculum than any empirical performance metric."

### d.6 Interfaces: what crosses each boundary

| From → to | Payload as stated | § |
| --- | --- | --- |
| LLM → verifier | "proof steps, reasoning chains, synthetic data"; "Hypothisis, Reasoning Chain, Synthetic Data" (Fig. 1); "candidate equations" (§4.2); "a chain of reasoning that logically connects the hypothesis to facts within the knowledge graph" (§4.3) | 3.3, Fig. 1, 4.2, 4.3 |
| Verifier → LLM, during reasoning | "structured, categorical feedback, identifying the specific type of error (e.g., syntax violation, premise violation, goal not reached)"; the LLM uses it "to revise its attempt in an iterative loop" | 3.1 |
| Verifier → LLM, during training | "a structured, high-dimensional vector indicating precisely which steps were logically valid and which were not"; "the specific axiom or theorem that was violated"; used "to fine-tune the LLM via reinforcement learning" | 2.3, 3.3 |
| LLM → knowledge base | autoformalized "new axioms or theorems"; "the formal statement of the lemma"; "new findings" from experiments | 3.3, 4.4 |
| Admission gates | autoformalization: "verified for consistency by the existing logic system"; lemmas: "If the proof is successful"; experimental findings: none stated | 3.3, 4.4 |
| Knowledge base → verifier | "axioms and theorems"; "dictionary of theorems and axioms"; physical principles | 3.1, 3.3, 4.2, 5.1 |
| Human → knowledge base | Open question only: "human-in-the-loop oversight, auditing, and correction"; "retract faulty axioms" | 6.4 |

### d.7 Definitions, equations and algorithms

The paper contains no RLS-specific definition, formula, objective, loss, reward function or algorithm. Everything formal in the text describes cited systems:

- **SEC (§2.1).** "SEC reframes the task of curriculum selection as a non-stationary Multi-Armed Bandit (MAB) problem. In this formulation, the training data is partitioned into distinct categories based on difficulty or problem type (e.g., algebra, number theory), with each category representing an ”arm” of the bandit. … it uses the absolute advantage from policy gradient methods as a proxy for immediate learning gain. The intuition, derived from policy gradient theory, is that the gradient norm is weighted by the absolute value of the advantage function," followed by the inline term $|A_{bt}|$ as typeset, probably intended as $\lvert\hat A_t\rvert$. "At each training step, the SEC curriculum policy selects problem categories to maximize this reward signal, using the TD(0) method (an exponential moving average) to update its value estimates for each arm."
- **EvoCurr (§2.1).** "if the solver’s performance on a set of problems exceeds a predefined threshold, the curriculum designer escalates the complexity by introducing new variables or tighter constraints. Conversely, if the solver struggles, the designer reverts to simpler configurations to reinforce foundational skills."
- **SOAR (§2.2).** "a ”Sample&Refine” phase, where the LLM is used to sample and refine candidate programs through an evolutionary search, and a ”Learning” phase, where the search traces—including both successful and failed attempts—are used as fine-tuning data".
- **SEAL (§2.2).** "the model produces a ”self-edit”—a generation that can restructure information, specify optimization hyperparameters (like learning rate or number of epochs), or invoke tools for data augmentation. These self-edits are then used to perform a persistent weight update via supervised fine-tuning. … SEAL employs a reinforcement learning loop where the downstream performance of the updated model serves as the reward signal."
- **ACH protocol and agentic loop.** Quoted in d.5.

## e. Challenges, risks and mitigations

| # | Challenge (verbatim core) | § | Mitigation proposed (verbatim) | Concreteness |
| --- | --- | --- | --- | --- |
| C1 | Compute: "The core ”propose-verify-update” cycle … is extraordinarily computationally intensive." Verification "can be computationally expensive and, in the worst case, undecidable [6]" and runs "potentially thousands or millions of times inside a reinforcement learning loop". | 6.1 | "significant algorithmic optimizations, potentially sacrificing some degree of verification rigor for speed" (§6.1); "asynchronous verification, selective checking of only the most critical reasoning steps, or the use of faster but less complete proof methods" (§6.4) | Techniques named as questions. No cost model, design or estimate. |
| C2 | Brittleness: symbolic logic "struggles to handle the ambiguity, uncertainty, context-dependence, and incomplete knowledge" of biology ("heuristic, statistical, and riddled with exceptions") and materials science. | 6.2 | "extended beyond classical logic … probabilistic logics, fuzzy logic, or other formalisms for reasoning under uncertainty" | Question only. |
| C3 | Dependence on autoformalization: knowledge growth "is entirely contingent on the success of autoformalization … itself a grand challenge in AI research [16]". | 6.2 | "How can the autoformalization process be made more robust and reliable?" (§6.4); implicit gate "verified for consistency by the existing logic system" (§3.3) | No mechanism. |
| C4 | Axiom corruption and explosion: a translation error "could introduce a flawed axiom into the knowledge base. Because formal systems lack robustness to contradiction (from a single contradiction, anything can be proven—the principle of explosion), such an error could corrupt the entire logical foundation". | 6.2 | "human-in-the-loop oversight, auditing, and correction"; "resolve contradictions or retract faulty axioms" (§6.4) | Questions only. No provenance, dependency tracking or retraction mechanism. |
| C5 | Verifier bug exploited by RL: the verifier "might consistently approve an invalid but plausible-looking inference pattern. The LLM … would learn to exploit this flaw … generate more synthetic data embodying this flawed logic". | 6.3 | None. "a governance challenge of immense difficulty" | None. |
| C6 | Plausible but false lemmas: "a sufficiently advanced but subtly biased LLM might learn how to generate proposed lemmas that seem correct and are difficult for the verifier to disprove quickly, potentially introducing plausible but ultimately incorrect ”facts”". | 6.3 | None beyond the §6.4 governance questions. | None. |
| C7 | Bootstrapping: "highly sensitive to the quality and scope of the initial axiomatic base". | 6.4 | "What is the minimal viable set of axioms …? How can this initial knowledge base be constructed and validated?" | Question only. |
| C8 | Unreliable self-learning rewards: SEC is "an internal, model-dependent heuristic"; EvoCurr is "coarse, binary"; SEAL is "”black box” evaluation". Also "model collapse" [26]. | 2.3 | The RLS itself as "”Formal Reward Modeler.”" with "process-based reinforcement" | Central proposal, unspecified (h.1). |
| C9 | Hallucination and ungrounded claims. | 1, 3.1, 4.3 | Step verification "against the system’s axiomatic knowledge base"; an integrated "KnowHD-like capability" with a "formal knowledge graph" | Conceptual. |
| C10 | Cognitive biases such as "confirmation bias". | 3.2 | Formalized ACH as "a hard, computationally enforced reasoning protocol" | Conceptual. |
| C11 | Knowledge-acquisition bottleneck; "static symbolic component". | 3.3, 5.1 | Loop 2 (autoformalization and lemma discovery) | Conceptual. |
| C12 | Memorization inflates equation-discovery scores: "models can simply retrieve from their training data". | 4.2 | Benchmark design (LLM-SRBench) plus physics-constraint filtering | Conceptual. |
| C13 | Curricula "cannot explore beyond its borders". | 2.1 | Synthetic data generation (§2.2); logic-derived difficulty (§5.1) | Conceptual. |
| C14 | Mutual error amplification. | 6.3, Fig. 2 | None | Illustration only. |

## f. Roadmap, evaluation plan and results

- **Results.** None. The paper ran no experiment, built nothing and released no data or code. "We evaluate the potential impact" (Abstract) refers to the qualitative projections in §4.
- **Quantitative statements.** All come from external work: BFS-Prover-V2 at 95.08% (MiniF2F test) and 41.4% (ProofNet) in §4.1; the LLM-SRBench state of the art of 31.5% in §4.2. h.5 checks both.
- **Qualitative external evidence.** SEC "significantly improves reasoning capabilities" (§2.1). TruthHypo shows models "struggle to generate truthful hypotheses" (§1). The descriptions of SOAR, SEAL, Crescent, SynPO, AgentCDM and KnowHD are consistent with those papers (h.5).
- **Evaluation plan.** None. §4 names benchmarks (MiniF2F, ProofNet, LLM-SRBench, HypoGen, TruthHypo) without metrics, splits, baselines, budgets, ablations or contamination controls.
- **Roadmap.** §6.4 lists four question areas, quoted below. §7 calls the challenges "a clear and compelling research roadmap". There are no milestones, success criteria or ordering.

> • Efficiency and Scalability: What new algorithms and hardware architectures are needed to make the propose-verify-update loop computationally tractable? Can techniques like asynchronous verification, selective checking of only the most critical reasoning steps, or the use of faster but less complete proof methods be employed to manage the computational load without sacrificing too much rigor?
> • Handling Uncertainty and Hybrid Logic: How can the formal subsystem be extended beyond classical logic to handle the inherent uncertainty of empirical science? Could it incorporate probabilistic logics, fuzzy logic, or other formalisms for reasoning under uncertainty, making it applicable to domains like medicine and biology?
> • Robust Autoformalization and Governance: How can the autoformalization process be made more robust and reliable? What mechanisms are needed for human-in-the-loop oversight, auditing, and correction of the dynamically evolving knowledge base? How can a human expert intervene to resolve contradictions or retract faulty axioms that the system has learned?
> • Initialization and Bootstrapping: The performance of the entire system may be highly sensitive to the quality and scope of the initial axiomatic base provided to the logic subsystem. What is the minimal viable set of axioms required to bootstrap the learning process in a given scientific domain? How can this initial knowledge base be constructed and validated?

## g. Claims versus evidence

"None" means the paper offers no argument beyond assertion. The last column states what would settle the claim in Ananta.

| # | Claim (verbatim) | § | Evidence in paper | Status and what would test it |
| --- | --- | --- | --- | --- |
| 1 | "The logic subsystem provides a perfect, interpretable feedback signal for the self-learning loop" | 1.2 | None | Holds only for sound checking of frozen statements. §6.1 and §6.3 concede exceptions. Test: false-acceptance rate under mutation suites; agreement between two checkers. |
| 2 | "a perfect, non-learnable ”reward model” for any task that can be formalized" | 2.3 | None | The verifier stops being independent of the learner once Loop 2 grows its knowledge base. UNKNOWN outcomes give no reward. |
| 3 | Process feedback is "robust, reliable, and incorruptible" and will "prevent the model from learning to cheat" | 2.3 | None | Contradicted by §6.3. Test: process versus outcome-only labels at matched compute and data on held-out families (M7). |
| 4 | Verifier feedback lets the LLM "revise its attempt in an iterative loop until a valid proof is constructed [6]" | 3.1 | Citation | The current version of [6] supports inference-time repair only: whole-proof attempts, 10–44% rising to 68–96% on 50 FormalGeo-7k problems, no training (h.5). It does not test RL training from verifier feedback, which is what Loop 1 needs. |
| 5 | Loop 2 overcomes "the knowledge acquisition bottleneck" | 3.3, 5.1, 7 | None | §6.2 concedes it is "entirely contingent on the success of autoformalization". |
| 6 | The system will "discover its own novel mathematical truths" and is "learning to iteratively improve its own underlying reasoning framework" | 3.3 | None | Needs measured downstream reuse with removal ablations (M6). The logic and inference rules never change (h.1). |
| 7 | Lemma discovery "could not only close the remaining performance gap on challenging benchmarks like ProofNet but also achieve near-perfect reliability" | 4.1 | External numbers only | The 95.08% and 41.4% figures match BFS-Prover-V2's abstract, but its model card attributes them to different configurations (h.5). |
| 8 | Physics constraints "dramatically pruning the vast search space" and guiding the LLM "exclusively toward physically plausible hypotheses" | 4.2 | None | Requires formalizing units and conservation laws. Hard filters risk rejecting correct equations, especially LSR-Synth's deliberately non-standard terms. |
| 9 | "an intrinsic mechanism for filtering out hallucinated or scientifically unsupported hypotheses" | 4.3 | None | TruthHypo/KnowHD evidence concerns groundedness scoring against a biomedical knowledge graph, not formal verification. |
| 10 | RLS "is a key enabling technology for achieving Level 3 agency" | 4.4 | None | Not testable as stated. |
| 11 | Formal ACH gives "much stronger guarantees of analytical rigor" | 3.2, 5.1 | None | Any guarantee is relative to how the evidence was formalized (H12). |
| 12 | Logic-derived signals are "richer, more principled signals for guiding a curriculum than any empirical performance metric" | 5.1 | None | Test: logic-derived curriculum versus SEC and random at matched compute (M8). |
| 13 | "Most self-improving systems rely on external, often noisy, reward signals"; "Most neuro-symbolic systems employ a static symbolic component" | 1.2 | One citation each ([21], [6]) | No survey supports either. [21] is SELM, a preference-optimization method (h.5). |
| 14 | "General-purpose LLMs like GPT-4 tend to falter on these benchmarks" [29] | 4.1 | Citation | [29]'s title belongs to Minerva (2022), which does not evaluate GPT-4 on formal benchmarks. |
| 15 | LLM-SRBench "low state-of-the-art accuracy of only 31.5%" | 4.2 | Cited to [31, 32] | The figure matches LLM-SRBench itself (arXiv 2504.10415). [31] and [32] predate the benchmark. |
| 16 | SEC "significantly improves reasoning capabilities, enhances generalization to harder, out-of-distribution problems, and achieves better skill balance" | 2.1 | Citation [9] | Consistent with SEC's reported results. |

## h. Technical problems

### h.1 Specification gaps

- **H1. The analysed proposal is missing.** The paper critiques "’A Recursive Logic Subsystem for Self-Learning Large Language Models in Scientific Reasoning’" but neither cites nor reproduces it. Proposal and interpretation cannot be told apart. §3.1, for example, says the architecture "can be modeled on recent work". The analyst, not the proposal, chose the verifier design.
- **H2. No formal language.** The paper never fixes "the formal language of the logic subsystem" (§3.3). The sections assume incompatible substrates: SMT step checking (§3.1), Lean or Metamath through benchmarks (§4.1), a knowledge graph (§4.3), unit and conservation constraints (§4.2), predicates for ACH (§3.2), and possibly probabilistic or fuzzy logic (§6.4). No translation exists between them. A Lean theorem is not available to Z3, and probabilistic logic changes what "verified" means.
- **H3. No knowledge-base schema.** See d.3. Without record types, epistemic status, provenance, scope, versions or dependencies, §6.4's "retract faulty axioms" cannot be carried out, because nobody knows what depends on a faulty axiom.
- **H4. No reward definition.** Loop 1 says only "fine-tune the LLM via reinforcement learning". There is no reward function, no mapping from the "high-dimensional vector" to an update, no credit assignment, no treatment of steps that time out or return UNKNOWN, no algorithm and no regularization. A whole-proof checker such as Lean compilation gives one bit per attempt. Dense step feedback exists only where proofs are decomposed into separately checked steps.
- **H5. Admission rules are vague and inconsistent.** There are three write paths into the knowledge base with three different gates: autoformalized statements ("verified for consistency"), lemmas ("If the proof is successful") and experimental findings (§4.4 step 4, no gate at all).
- **H6. "Recursive" is a metaphor.** It names two feedback loops. It involves no recursion, fixed point or self-reference. The meta-learning claim (§3.3, §7) is unsupported because the logic and inference rules never change; only the axiom and lemma set and the LLM's weights grow.

### h.2 Logical and soundness problems

- **H7. Consistency is not fidelity, and it is not decidable in general.** A mistranslated statement can be consistent with the knowledge base and still mean the wrong thing, for example with a dropped hypothesis or a changed quantifier. In first-order theories, adding A to T is inconsistent exactly when T ⊢ ¬A. A contradiction, if one exists, can eventually be found, but its absence cannot in general be confirmed. By Gödel's second incompleteness theorem, a consistent, effectively axiomatized theory containing enough arithmetic cannot prove its own consistency. In practice, "verified for consistency" can only mean *no contradiction found within budget*, which is too weak to admit an axiom.
- **H8. Explosion only threatens axioms, and the paper misses this.** If the checker is sound and the admitted statement is the one that was checked, a lemma proved from the knowledge base adds no new consequences, so it cannot make a consistent base inconsistent. The risk in §6.2 comes only from statements admitted without proof (autoformalized "axioms", §4.4 findings) and from checker bugs. The paper never separates a trusted kernel from derived results. That separation is the main design lever, and the journal's rule "Never add an axiom from model output" applies it.
- **H9. Rigor and completeness are conflated.** The paper's "faster but less complete proof methods" (§6.4) reduce coverage but keep soundness. By contrast, "selective checking of only the most critical reasoning steps" gives up soundness. §6.1's "sacrificing some degree of verification rigor for speed" mixes the two. Ananta should trade completeness and never soundness: an unchecked step means UNKNOWN, never PROVED.
- **H10. The promised "specific axiom or theorem that was violated" is ill-defined.** An invalid inference fails to follow; it does not violate an axiom. When an SMT checker refutes a step (premises ∧ ¬conclusion is satisfiable), it returns a countermodel. Unsat cores identify premises used by *valid* steps. The general form of useful negative feedback is a checkable **counter-witness**. RLS v1 already returns one: the exact residual polynomial (`sos.identity_mismatch`) and a negative point value (`partial.negative_residual`, `target.negative_at_point`).
- **H11. A novel hypothesis cannot be "verifiably plausible" (§4.3–4.4).** If the knowledge graph entails a hypothesis, the hypothesis is not novel. If it is merely consistent with the graph, the check is weak, since almost anything is consistent with a sparse graph. The paper does not say which test it intends. A graph of facts with no inference rules can support lookup and path-finding, not verification of new claims.
- **H12. Formal ACH (§3.2) inherits formalization error and is too coarse.** Formal evidence is only as good as its extraction from natural-language agent responses. Binary logical consistency cannot express evidential support: most evidence neither entails nor contradicts a hypothesis. ACH's "fewest inconsistencies" is a count heuristic, not a logical consequence. So "reasoning-as-a-provable-computation" holds only relative to the formalization.
- **H13. The decidability claim is imprecise, and search cost is confused with checking cost.** Whether SMT is decidable depends on the theory. Quantifier-free linear real arithmetic is decidable, nonlinear integer arithmetic is not, and quantified formulas with uninterpreted functions are undecidable. For Ananta's fragment, the theory of real closed fields is decidable (Tarski–Seidenberg) but expensive in the worst case. By contrast, checking an SOS certificate is a cheap exact polynomial identity check. Not every nonnegative polynomial is a sum of squares (Hilbert 1888; Motzkin's example), so SOS search is sound but incomplete. Certificates move the cost from checking into search, which is the right answer to §6.1, and the paper does not mention it.

### h.3 Internal contradictions

- **H14.** "incorruptible" and "prevent the model from learning to cheat" (§2.3) conflict with "would learn to exploit this flaw" (§6.3). "perfect" and "near-perfect reliability" (§1.2, §4.1) conflict with "sacrificing some degree of verification rigor" (§6.1).
- **H15.** The "non-learnable" reward model (§2.3) is grown from model output (§3.3, §4.4). Once Loop 2 runs, the verifier's verdicts depend on what the learner proposed.
- **H16.** §6.3 fears lemmas that "are difficult for the verifier to disprove quickly", which presupposes admission by failure to refute. §3.3, however, admits lemmas only "If the proof is successful". With a sound checker, a hard-to-refute but unproved lemma could never enter the base. The risk is real only for the autoformalization and findings paths (H5).
- **H17.** The logic subsystem is a verifier in §3.1 and a prover in §3.3. The paper never names the prover's search procedure, budget or failure semantics.

### h.4 Unaddressed failure modes

- **H18. Misformalized goals.** Proving the wrong statement passes verification. The paper discusses autoformalization only for knowledge growth, never for the problem statement.
- **H19. Proof-system loopholes as reward hacking.** Placeholders, extra axioms and unsound tactics or extensions can turn "verified" into a hackable reward. Only an axiom and statement audit catches them.
- **H20. Diversity collapse.** Verification filters for correctness, not diversity. The self-consuming-loop risk the paper cites [26] persists without fresh problems or explicit pressure toward coverage.
- **H21. Evaluation leakage.** Benchmark statements are public, and a growing library can contain test theorems or their dependencies. The paper proposes no frozen library and no held-out protocol.
- **H22. UNKNOWN and timeouts.** The paper has no third verdict. Treating *not verified* as *false* would poison training labels and the library alike.
- **H23. Scope and world assumptions.** Scientific laws hold under conditions, such as energy conservation in closed systems. The paper has no scoped or conditional rules and takes no open-world or closed-world stance on missing facts, though §6.2 notes knowledge is "riddled with exceptions".
- **H24. Coupled-loop dynamics.** The paper gives no analysis of stability, convergence or recovery. Fig. 2 illustrates failure without modelling it.
- **H25. Cost is unquantified.** The paper's "thousands or millions of times" (§6.1) comes without any estimate.

### h.5 Citation integrity

The descriptions of cited systems are broadly accurate. The bibliography metadata often is not. The table records each title search on 2026-12-22; ✔ marks entries confirmed with an arXiv or proceedings record.

| Ref | As cited | Verified record | Problem |
| --- | --- | --- | --- |
| [2] | A. Das, M. Zaheer, J. Chen, arXiv:2508.14111 | ✔ J. Wei et al. (22 authors), "From AI for Science to Agentic Science: A Survey on Autonomous Scientific Discovery", arXiv 2508.14111 | Wrong authors. The survey has Levels 1–4; the paper lists 1–3. |
| [5] | Stilgoe, Owen, Macnaghten, "Developing a framework for responsible innovation", Research Policy 2013 | Not re-checked | Cited for AI-for-Science and Agentic Science levels (§1, §4.4), which are not its topic. |
| [6] | Y. Feng et al., arXiv:2505.14479 | ✔ O. Sultan, E. Stern, D. Shahaf, arXiv 2505.14479, retitled in later versions to emphasize Euclidean geometry. The current HTML version, read 2026-12-22 and newer than the paper, is described in the next column. | Wrong authors. The current version uses whole-proof attempts with feedback after each attempt, not "one step at a time". It uses Z3 for premise and goal checks. Its error tiers are "Theorem call syntax violation", "Premise violation" and "Goal not reached". It is inference-only, with no training, up to 5 retries × 3 runs on 50 FormalGeo-7k problems. |
| [7] | K. Wang et al., "KnowHD: A Benchmark for Hallucination Detection in Scientific Literature", arXiv:2405.09386 | KnowHD is the hallucination detector introduced in [8]. The cited ID was not checked. | Probably a spurious entry. |
| [8] | K. Wang et al., arXiv:2505.14599 | ✔ G. Xiong et al., IJCAI-25. TruthHypo is built on the PubTator 3.0 knowledge graph. | Wrong authors. |
| [9] | S. Chen et al., "Self-Evolving Curriculum for Large Language Models", 2505.14970 | ✔ X. Chen et al., "Self-Evolving Curriculum for LLM Reasoning", 2505.14970 | Minor. Content accurate. |
| [10] | Y. Li et al., "EvoCurr: A Curriculum Learning Framework for Complex Decision-Making", arXiv:2402.10237 (2024) | ✔ Y. Cheng et al., "EvoCurr: Self-evolving Curriculum with Behavior Code Generation for Complex Decision-making", arXiv 2508.09586 (2025) | Wrong authors, title, ID and year. Same ID as [21]. |
| [11] | J. Lehman et al., SOAR, arXiv:2403.01524 (2024) | ✔ J. Pourcel, C. Colas, P.-Y. Oudeyer, "Self-Improving Language Models for Evolutionary Program Synthesis: A Case Study on ARC-AGI", ICML 2025, arXiv 2507.14172 | Wrong authors, ID and year. |
| [12], [23] | Z. Luo et al., 2024, arXiv:2404.09827 and "MIT CSAIL" | ✔ SEAL is A. Zweiger et al., "Self-Adapting Language Models", arXiv 2506.10943, NeurIPS 2025 | Wrong authors, IDs and years. |
| [16] | "ProofNet: A Benchmark for Autoformalization and Formally-Grounded Language Modeling", 2302.12433 | ✔ "ProofNet: Autoformalizing and Formally Proving Undergraduate-Level Mathematics", 2302.12433. Lean 3; Lean 4 ports exist. | Title differs. ID correct. |
| [17] | P. Zheng et al., "miniF2F: A Cross-System Formal-to-Formal Verification Benchmark", 2109.05543 | ✔ K. Zheng, J. M. Han, S. Polu, "MiniF2F: a cross-system benchmark for formal Olympiad-level mathematics", arXiv 2109.00110, ICLR 2022 | Wrong title and ID. |
| [18] | Z. Liu et al., LLM-SRBench, 2502.04618 | ✔ P. Shojaee et al., ICML 2025, arXiv 2504.10415: 239 problems, best system 31.5% symbolic accuracy | Wrong authors and ID. |
| [19], [20] | "HypoGen: An Automated Hypothesis Generation Framework…" (H. Luo et al., 2504.12976); "Sparks of Science…" (T. Hope et al., 2407.12711) | ✔ One paper: C. O'Neill et al., "Sparks of Science: Hypothesis Generation Using Structured Paper Data", arXiv 2504.12976, which introduces the HypoGen dataset and the Bit-Flip-Spark schema | One work split into two entries with mixed metadata. |
| [21] | Z. Jiang et al., "Self-Exploring Language Models: The Power of Self-Generated Preference Data", 2402.10237 | ✔ SELM is S. Zhang et al., "Self-Exploring Language Models: Active Preference Elicitation for Online Alignment", arXiv 2405.19332 | Cited for SEAL's reward signal (§2.2–2.3), but it is a different method. Wrong ID. |
| [24] | W. Yu et al., "Crescent: Evolving a Fully Autonomous Reinforcement Learning Agent for Math Reasoning", 2406.10183 | ✔ Crescent comes from Y. Sun et al., "The Self-Improvement Paradox: Can Language Models Bootstrap Reasoning Capabilities without External Scaffolding?", arXiv 2502.13441, Findings of ACL 2025 | Wrong authors, title and ID. |
| [25] | L. Chen et al., SynPO, 2405.15842 (2024) | ✔ Q. Dong et al., "Self-Boosting Large Language Models with Synthetic Preference Data", arXiv 2410.06961, ICLR 2025 | Wrong authors and ID. Also cited in §2.3 for bias in RLHF reward models, which is not its subject. |
| [27] | Y. Wang et al., AgentCDM, 2508.11995 | ✔ X. Zhao et al., arXiv 2508.11995, AAAI 2026. Training has two stages: explicit ACH scaffolding, then progressive removal. | Wrong authors. |
| [29] | Trinh, Wu, Le, "Solving Quantitative Reasoning Problems with Language Models", 2401.07923 (2024) | ✔ That title is Minerva: A. Lewkowycz et al., arXiv 2206.14858, NeurIPS 2022 | Wrong authors and ID. Does not support the GPT-4 claim. |
| [30] | Y. Lai et al., "BFS-Prover-V2: A Hybrid Approach for Automated Theorem Proving", 2405.18240 (2024) | ✔ R. Xin et al. (ByteDance Seed), "BFS-Prover-V2: Scaling up Multi-Turn Off-Policy RL and Multi-Agent Tree Search for LLM Step-Provers", arXiv 2509.06493 | Wrong authors, title and ID. The abstract reports 95.08% and 41.4%, but the model card attributes 95.08% to the 32B model with a planner and 41.4% on ProofNet to the 32B model without one, contradicting "the same model". |
| [31], [32] | Cranmer et al. 2020; Kamienny et al. 2022 | Not re-checked; both real as far as known | Cited for LLM-SRBench's subsets and its 31.5% figure, but both predate the benchmark. |
| [1] | Bubeck et al. 2023 | Not re-checked | Also cited for ACH and AgentCDM (§3.2), which it does not cover. |
| [3], [4], [22], [33], [34] | as listed | Not checked | [4]'s title nearly duplicates [2]. |

### h.6 Presentation defects and attribution

- **Missing table.** §5.1 refers to a table that is absent.
- **Figure 1.** Misspellings: "Hypothisis", "Autonmous Scientfic", "Formal Logic Engic Base", "Fine-tuining". Its arrows contradict the text (d.1). It cannot serve as an architecture specification.
- **Figure 2.** Misspellings: "Misaligneed", "Corupted". "Distorted Data" appears twice.
- **LaTeX artifacts.** "-¿" for "->", stray "‘" characters, and `”` used as opening quotes.
- **Attribution in the journal.** ANANTA_RESEARCH.md says "RLS sections 5–6 motivate structured feedback, proof dependencies and growing knowledge". Structured feedback is in §2.3 and §3.1. Knowledge growth is in §3.3 and §5.1, and the corruption risk is in §6.2–6.3. Proof dependencies never appear in the paper. The dependency DAG, replay on admission, scoped rules and invalidation are the journal's own answers to §6.2–6.4.

## i. Implementable mechanisms for the ontology layer and recursive learning

### i.0 What the paper gives and what the repository has

The project's stated goal is to put ontologies inside the reasoning loop, not only to validate agent output, and to let verification refine the model's internal representations. This paper supports part of that goal:

- **In the loop:** verifier feedback drives revision during reasoning (§3.1), and the logic structures the reasoning itself (§3.2).
- **Training:** verification feedback becomes a training signal through RL fine-tuning (Loop 1, §3.3).
- **Knowledge growth:** the knowledge base grows from model proposals (Loop 2).

It says nothing about energy-based learning, representation-level objectives or ontology design. Those parts must come from the SLEB paper and from the mechanisms below.

| Paper element | Repository status (branch `codex/rls-exact-checker`) |
| --- | --- |
| Formal verifier with categorical feedback (§3.1) | RLS v1 (`src/rls/checker.py`, `src/rls/polynomial.py`) checks supplied evidence (a weighted SOS certificate, an append-only partial certificate, or a rational counterexample) for one fragment, ∀x∈ℝⁿ p(x) ≥ 0 with rational coefficients. It does not decide the fragment. Verdicts are PROVED, REFUTED and UNKNOWN. Statuses are CHECKED, INVALID, INCOMPLETE, MALFORMED and RESOURCE_LIMIT. Rule IDs: `sos.exact_identity`, `sos.identity_mismatch`, `sos.negative_weight`, `partial.negative_residual`, `partial.no_slots`, `partial.open`, `target.negative_at_point`, `target.nonnegative_at_point`, `request.format`, `request.limit`, and `request.json` from the CLI. |
| The "specific axiom or theorem that was violated" (§2.3) | v1 returns exact counter-witnesses (residual polynomial, negative point value), which is the well-defined version of the idea (H10). |
| Refutation versus failure to verify | The paper does not draw this distinction. v1 does: only a checked negative value of the original target refutes, and a blocked branch leaves the goal UNKNOWN. |
| Verification cost (§6.1) | Checking a certificate is an exact identity check, so the cost lies in search (SLEB). |
| Rules, lemma reuse, dependencies (§3.1 premises, §3.3 lemma discovery) | In progress, uncommitted, observed in the working tree on 2026-12-22 and not reviewed here. `src/rls/proof.py` adds an evidence kind `proof`: a typed proof tree over seven rules (`sq`, `const`, `scale`, `add`, `mul`, `lemma`, `cancel`) with strictness tracking. `src/rls/statement.py` gives lemmas content-addressed IDs (SHA-256 of the canonical statement). Lemma proofs are replayed inside each request, and a PROVED result returns the transitive dependency set. Rejections carry rule IDs and tree paths, for example `proof.negative_weight`, `proof.unknown_lemma`, `proof.bad_substitution`, `proof.multiplier_not_strict`, `proof.quotient_mismatch`, `proof.identity_mismatch`. This is the per-request core of M3, M4 and M6. |
| Persistent knowledge base, Loop 2 | Not implemented: no store, kernel/derived separation, invalidation or utility tracking. Journal step 5: `src/rls/library.py`, `src/rls/rules.py`. |
| Loop 1 training | Not implemented. A CPU pilot energy scorer was trained from exhaustive labels. SLEB steps 3–4. |
| Lean replay | Not implemented. An uncommitted Lake project `formal/AnantaFormal/` (toolchain `leanprover/lean4:v4.38.0-rc2`, template README) appeared during this session. The journal plans step 2A as `formal/Ananta/` with `src/rls/lean.py`. |

### i.1 Design principles taken from the paper, with repairs

1. **Asymmetric admission.** Loop 2 may add *checked, replayed theorems* and *quarantined conjectures*, never axioms. The kernel is human-curated and pinned. This confines §6.2's explosion risk to the kernel and the checker (H8).
2. **Trade completeness, never soundness.** Unchecked steps are UNKNOWN. Budgets bound search, not acceptance (H9).
3. **Typed feedback as both model input and training target.** Diagnostics carry rule IDs, obligation IDs and counter-witnesses, so they can condition the next proposal (reasoning-time integration, §3.1) and supervise learning (Loop 1, §2.3).
4. **Two independent checkers and a circuit breaker.** Answers §6.3's verifier-bug path. Disagreement halts admission and training.
5. **Scope and epistemic status on every record.** Uncertain or empirical knowledge may rank proposals but never accept them. Answers §6.2 and §6.4 without making the checker probabilistic.
6. **Treat every paper claim as a hypothesis.** Use matched-cost comparisons, frozen libraries and removal ablations (g, journal evaluation contract).

### i.2 Mechanisms

Each mechanism lists its paper anchor, target module, what it needs to be well-defined, how its signal feeds the model, and its first test. "Signal into the model" names the path by which verification changes what the model computes or learns, not only what is accepted.

**M1. Obligation-level diagnostics (the paper's "structured, high-dimensional vector")**

- *Anchor:* §2.3, §3.1, Fig. 1 ("Validity, Error Type").
- *Module:* `src/rls/checker.py`, with record types in `src/rls/ontology.py` once a second consumer exists.
- *Well-defined:*
  - Each candidate decomposes into obligations with stable IDs. For SOS, that is the identity plus one nonnegativity obligation per weight. For Lyapunov, positivity and decay.
  - Statuses and rule IDs form a closed, versioned enumeration, as in v1.
  - Every negative diagnostic carries a re-checkable witness.
  - RESOURCE_LIMIT is never a label.
- *Signal into the model:*
  - At reasoning time, the diagnostic is serialized into the next proposal step (journal SLEB step 5, repair under an edit budget).
  - In training, per-obligation outcomes become process labels.
  - An auxiliary head can predict the checker's rule ID or residual sign before the call. Whether that sharpens internal representations is a hypothesis; test it against a control without the head.
- *First test:* deterministic, replayable diagnostics on the 7,756 pilot witnesses and their corruptions.

**M2. Typed records with epistemic status: the "RSL ontology"**

- *Anchor:* §1.1 "set of axioms and rules", §3.1 "axiomatic knowledge base", §4.2 principles, §4.3 "knowledge graph", §5.1 "dictionary of theorems and axioms".
- *Module:* `src/rls/ontology.py` (new), extending the journal's Goal, Rule, Candidate, Certificate and Lemma with Obligation and Diagnostic.
- *Well-defined:*
  1. One statement language per record family: first the v1 fragment, later elaborated Lean declarations.
  2. A canonical form and content hash over statement, assumptions and checker version. Decide explicitly whether statements that differ only by variable renaming share an ID.
  3. A closed status set: `KERNEL_AXIOM` (curated), `THEOREM` (checked and replayed), `CONJECTURE`, `REFUTED` (checked counterexample), `OBSERVATION` (empirical, with provenance and uncertainty) and `HEURISTIC` (search advice). Only the first two may discharge obligations.
  4. Typed relations (`depends_on`, `instantiates`, `generalizes`, `refutes`, `scoped_by`) that stay advisory unless a checked record backs them. The journal: "A graph edge alone cannot discharge them."
- *Signal into the model:*
  - Records become the structured vocabulary the proposer reads and writes. One possible HMTT link is to tokenize typed records rather than LaTeX strings; measure that separately.
  - Relation prediction can serve as an auxiliary target.
  - Status transitions (CONJECTURE → THEOREM or REFUTED) yield labelled examples.
- *First test:* canonicalization round-trips, and hash stability under reordering of terms and factors.

**M3. Scoped rules with executable side conditions**

- *Anchor:* §3.1 (premises "established by the problem statement or previous proof steps"), §4.2 (hard physical constraints), §6.2 ("riddled with exceptions").
- *Module:* `src/rls/rules.py` (journal step 5). The uncommitted `src/rls/proof.py` already hard-codes seven rules with executable preconditions. `scale` requires a nonnegative weight. `cancel` requires a strictly positive multiplier and an exact quotient. `lemma` instantiates a proved statement by polynomial substitution, which is sound because a universally true inequality stays true under any substitution. All seven rules are sound over all real assignments, so they need no scope yet. Scope becomes necessary once domain assumptions or bounded pruning rules arrive.
- *Well-defined:*
  - A Rule is a record of id, version, input type, executable preconditions, transformation, generated obligations, soundness justification (a Lean lemma ID or a reviewed argument) and scope (grammar, bounds, domain assumptions).
  - Example: scaling an inequality by w generates the obligation w ≥ 0.
  - Example: v1's `partial.negative_residual` pruning is sound only for append-only branches. Further weighted squares sum to a nonnegative polynomial, so they can never equal a residual that is negative at some point.
  - Example: the pilot's bounded two-square filter holds only for the bounded integer factor dictionary (journal).
- *Signal into the model:*
  - Rules define the proposer's action space. The journal: "The internal model must choose mathematical operations itself."
  - Precondition checks provide step-level validity labels.
  - Per-rule success statistics feed M8.
- *First test:* applying a rule in scope never turns a non-theorem into PROVED, and out-of-scope use is rejected (the journal's assumption-mutation tests).

**M4. Two-tier store: pinned kernel plus append-only derived library**

- *Anchor:* §3.3 (lemmas added), §6.2 (flawed axiom, explosion), §6.3 (plausible false facts), §6.4 (retraction, minimal axiom set).
- *Module:* `src/rls/library.py` (journal step 5). The uncommitted `proof.py` already replays every lemma inside the request and returns the transitive dependency set, which is the per-request form of this admission rule. Still missing: the persistent store, kernel/derived separation, invalidation and utility tracking.
- *Well-defined:*
  - **Admission:** the statement is frozen and hashed; the proof is replayed by an independent checker (M10) in a pinned environment; all dependencies are already admitted; the dependency graph stays acyclic; the scope is recorded.
  - **Kernel changes** happen only through human review.
  - **Invalidation:** changing a premise, rule version or checker version marks all transitive dependents STALE until replay succeeds.
  - By H8, admitted theorems cannot introduce inconsistency.
- *Signal into the model:*
  - Admitted theorems become single-step actions and retrieval context (§3.3: "invoke this proven shortcut in a single step").
  - Proofs that use library entries become training traces.
  - Usage counts and removal ablations give each entry a utility score that drives retention and M6's reward.
- *First test:* revoke a premise, confirm its dependents go STALE, then confirm replay restores them. Evaluate against a frozen library with test-target dependencies excluded transitively (journal).

**M5. Autoformalization quarantine (later, when text input returns)**

- *Anchor:* §3.3 bullet 1, §6.2, §6.4.
- *Module:* CONJECTURE handling in `src/rls/library.py`; statement elaboration in `src/rls/lean.py`.
- *Well-defined:*
  - Model- or literature-derived statements enter as CONJECTURE or GOAL, never as an axiom. Promotion goes only through M4.
  - Evidence of fidelity is recorded separately from evidence of truth:
    - Independent re-formalizations agree in canonical form.
    - Mutation tests pass: dropping a hypothesis or flipping an inequality must change provability or produce a counterexample.
    - In the polynomial fragment, an exact rational counterexample search finds nothing.
    - A human signs off on any claim that a statement represents a source text.
- *Signal into the model:*
  - Proved and refuted conjectures become labels.
  - Disagreeing formalizations become contrastive pairs for the formalizer.
  - UNKNOWN never becomes a negative label (journal).
- *First test:* seeded mistranslations (dropped hypothesis, wrong quantifier, strengthened conclusion) never reach THEOREM.

**M6. Lemma proposal scored by measured utility (Loop 2, bullet 2)**

- *Anchor:* §3.3 bullet 2, §4.1.
- *Module:* proposal in `src/sleb/search.py`; mining and admission in `src/rls/library.py`; scoring in `src/evaluation/`.
- *Well-defined:*
  - Candidates come from recurring sub-certificates across solved problems, from constants abstracted into parameters, and from model proposals.
  - The "prover" role is a named search procedure with a budget. Failure means UNKNOWN.
  - Utility is defined causally as the change in verified solves and checker calls on unseen problems with versus without the lemma. Retrieval counts do not count (journal, LEGO-Prover audit).
- *Signal into the model:* a lemma-proposal policy rewarded by admission × measured utility. This turns the paper's "recursive" growth into a training objective rather than a store.
- *First test:* plant one useful and one useless lemma. The metric must rank them correctly, and removing the useful one must hurt held-out performance.

**M7. Process labels and rewards from obligations (Loop 1)**

- *Anchor:* §2.3, §3.3 Loop 1, §4.1.
- *Module:* `src/sleb/energy.py`, `src/sleb/search.py`, `src/training/train_sleb.py`.
- *Well-defined:*
  - Labels come only from CHECKED outcomes. Per-obligation discharged or failed flags are used, with UNKNOWN masked.
  - The terminal reward is whether the whole goal is PROVED.
  - Any shaping term, such as residual size, must be potential-based (Ng, Harada and Russell, 1999), so it cannot change the optimal policy. It must never decide acceptance.
  - The optimizer is fixed in advance. The journal's pairwise logistic energy loss over comparable states is the first instance.
- *Signal into the model:* this is the paper's only explicit weight-update path. With SLEB it trains the energy or value representation on checked labels, and at reasoning time the same energies rank edits.
- *First test:* process labels versus outcome-only labels at matched compute and data on held-out families. This is the paper's central untested claim.

**M8. Verifier-derived curriculum**

- *Anchor:* §2.1 (SEC: absolute advantage, TD(0)), §5.1 (logical complexity and number of steps).
- *Module:* generator families as arms in `src/data/sos.py`; a bandit in `src/training/curriculum.py` (new) or inside `train_sleb.py`.
- *Well-defined:*
  - Arms are generator families: variables, degree, factor count, cancellation-heavy cases.
  - Difficulty features come from checked certificates: square count, obligation count, certificate bit size, rule depth.
  - The arm reward is SEC's mean absolute advantage under policy gradient, otherwise the change in verified solve rate. Values update by TD(0), which SEC implements as an exponential moving average.
- *Signal into the model:* changes the training distribution.
- *First test:* SEC-style versus random versus fixed easy-to-hard ordering at matched compute.

**M9. Hypothesis–obligation ledger: formal ACH restricted to checkable evidence**

- *Anchor:* §3.2, §4.3, §4.4.
- *Module:* `src/data/lyapunov.py` and `src/evaluation/lyapunov.py` (journal step 6), with types in `ontology.py`.
- *Well-defined:*
  - Hypotheses are candidate certificates or invariants, for example V and ε.
  - Evidence is checked obligations, each PROVED, REFUTED or UNKNOWN with its witness.
  - ACH's "fewest inconsistencies" is replaced: one REFUTED obligation rejects the hypothesis, and UNKNOWN counts are reported, not scored.
  - Natural-language evidence stays OBSERVATION and decides nothing.
- *Signal into the model:* refuting counterexamples become constraints on the next proposal (a counterexample-guided loop) and stored negatives.
- *First test:* the existing v1 test `test_scientific_decay_obligations` already exercises the pattern. It proves the decay obligation for the original vector field and refutes the modified field's decay obligation at (2, 2), value −20. The ledger should reproduce both outcomes as records.

**M10. Independent replay and circuit breaker**

- *Anchor:* §6.3 (verifier bug exploited by RL).
- *Module:* `src/rls/lean.py`, `formal/Ananta/` (step 2A), a separate CI job.
- *Well-defined:*
  - Lean and Mathlib are pinned.
  - The generated statement is checked against the frozen challenge.
  - An axiom audit rejects placeholders and extra axioms.
  - Training positives and library admissions require agreement between the exact Python checker and Lean.
  - Any disagreement halts admission and training. The journal: "Any false acceptance … reopens step 1."
- *Signal into the model:* disagreements become adversarial regression data. Exploitation is limited to bugs that both checkers share.
- *First test:* the journal's mutation suite (sign changes, missing terms, altered binders, strengthened assumptions).

**M11. Exploitation and collapse monitors**

- *Anchor:* §2.3 (model collapse [26]), §6.3.
- *Module:* `src/evaluation/integrity.py` (new).
- *Well-defined:*
  - Canary false statements that must never be PROVED.
  - Drift in per-rule acceptance rates.
  - Distribution of accepted certificate shapes.
  - Coverage of problem families.
  - Cross-checker disagreement rate.
- *Signal into the model:* a breach quarantines the rule or library entry, replays recent training data through M10 and moves the curriculum (M8) toward under-covered families.
- *First test:* introduce a deliberately unsound rule in a sandbox and confirm the monitors catch it before anything is admitted.

**M12. Empirical and uncertain knowledge as priors only (later)**

- *Anchor:* §4.2, §4.3, §6.2, §6.4.
- *Module:* OBSERVATION and HEURISTIC statuses in `ontology.py`; `src/rls/units.py` once a physical domain is added.
- *Well-defined:*
  - Uncertain knowledge ranks or prunes heuristically and never yields PROVED.
  - Dimensional homogeneity is an exact check over rational exponent vectors of base units, applied only when every quantity has declared units.
  - Laws are stored with their conditions of validity.
- *Signal into the model:* priors on the proposal distribution and features for the energy model.
- *First test:* measure the false-rejection rate of hard filters on held-out known-correct equations.

### i.3 Suggested order

| Journal step | Mechanisms |
| --- | --- |
| Now (extends step 1) | M1 |
| 2A | M10 |
| 2B | M8 (arms and difficulty features), M11 (canaries) |
| 3–4 | M7 |
| 5 | M2, M3, M4, M6 |
| 6 | M9 |
| Later (text input, empirical domains) | M5, M12 |

Introduce `ontology.py` types only when a second consumer needs them, starting with Goal, Obligation, Diagnostic and Certificate. Do not build a general graph store before M4's admission and invalidation tests exist.

## j. Cited works worth following up

| Priority | Work (verified identifier) | Why |
| --- | --- | --- |
| High | [28] Polu et al., "Formal Mathematics Statement Curriculum Learning", arXiv 2202.01344 (not re-checked) | Expert iteration in Lean with a statement curriculum: the closest prior instance of Loop 1 combined with a curriculum. The paper cites it only for benchmarks. |
| High | [6] Sultan, Stern, Shahaf, arXiv 2505.14479 | A concrete verifier with typed error tiers and a Z3 backend. It shows inference-time repair gains without training, which is the baseline any Loop 1 training must beat. |
| High | [9] X. Chen et al., "Self-Evolving Curriculum for LLM Reasoning", arXiv 2505.14970 | Directly implementable bandit curriculum (M8). |
| High | [26] Alemohammad et al., "Self-Consuming Generative Models Go MAD", arXiv 2307.01850 (not re-checked) | Collapse dynamics that verification alone does not prevent (H20, M11). |
| High | [30] R. Xin et al., BFS-Prover-V2, arXiv 2509.06493 | A step prover plus a planner that decomposes theorems into subgoals, a working form of lemma-like decomposition. Check which configuration produced each reported number. |
| Medium | [11] Pourcel, Colas, Oudeyer, SOAR, arXiv 2507.14172 | Hindsight learning from successful and failed search traces; a template for the journal's rule "Store unsuccessful patterns as search experience." |
| Medium | [12]/[23] Zweiger et al., SEAL, arXiv 2506.10943 | Self-edits with RL on downstream performance. The contrast case for verifier-based reward. |
| Medium | [27] X. Zhao et al., AgentCDM, arXiv 2508.11995 | Scaffold-then-remove training is a pattern for moving symbolic structure into model representations while the checker stays the arbiter. |
| Medium | [16] ProofNet, arXiv 2302.12433; [17] MiniF2F, arXiv 2109.00110 | Autoformalization and formal-proof benchmarks for the Lean stage. Use the Lean 4 ports. |
| Low, for empirical extensions | [8] Xiong et al., TruthHypo/KnowHD, arXiv 2505.14599; [18] Shojaee et al., LLM-SRBench, arXiv 2504.10415; [19]/[20] O'Neill et al., HypoGen, arXiv 2504.12976; [2] Wei et al., Agentic Science survey, arXiv 2508.14111 | Benchmarks and taxonomies, relevant only once Ananta leaves exact mathematics. |
| Low | [24] Crescent, arXiv 2502.13441; [25] SynPO, arXiv 2410.06961; [10] EvoCurr, arXiv 2508.09586 | Self-labelling by majority vote or preference data, and threshold curricula: weaker signals that verifier labels should beat. |
| Skip | [5], [21] (SELM, cited as SEAL), [22], [3], [4], [33], [34] | Off-topic, mis-attributed or unverified. |

For ontology-specific prior work that the paper does not cite (SciLib, TheoremGraph, compiling description-logic constraints into circuits, MathAgent ablations, the LEGO-Prover audit), see the journal's "Closest prior work" list in ANANTA_RESEARCH.md.
