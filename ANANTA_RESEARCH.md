# Ananta research journal and implementation plan

Updated 19 December 2026 • ananta-oss • base revision `1031759` • local research

## Current verdict

**Start with exact certificates for sparse polynomial inequalities. Keep the tiny three-square problem as a regression test.** A direct symbolic solver recovered all 7,756 held-out certificates. A small neural energy scorer trained from scratch helped a weak heuristic after hard-negative mining. The strongest tested symbolic heuristic beat it. Scaling a neural model on this instance family has little justification.

**Implemented** — the [exact arithmetic RLS core](src/ananta/rls/checker.py) checks weighted rational sums of squares, rational counterexamples and append-only partial branches. Both arithmetic and interpolation checked all 7,756 pilot identities and rejected all 7,756 missing-square controls. [Interface and reproduction commands](docs/rls.md).

**Next engineering work** — steps 2A and 2B, independent Lean replay and a harder search benchmark measured against classical solvers. The first research question is whether energy-guided edits can repair a failed certificate more efficiently than equally informed alternatives on unseen structures. The first scientific application proposed here is stability of nonlinear dynamical systems.

**Scope** — the user put conference targets aside. Ananta should help a mathematician explore assumptions, constructs, counterexamples and unresolved questions. The internal model must choose mathematical operations itself. No existing LLM supplies proposals, proof traces, labels, or verdicts in this experiment. A deterministic generator, a symbolic search algorithm and a proof checker each contribute work that must be credited separately.

This file records decisions for future agents. Read the latest verdict first, then check code and evidence before relying on it. Append a dated entry after each material experiment, failed attempt or change in direction. Update this summary when a decision changes. Preserve older results and explicitly mark superseded entries. See the dated implementation entries below for progress against the proposed sequence.

## Decision history

### 2025 to November 2026 · Design and initial audit

The original Ananta design joins mathematical representation (HMTT), a Recursive Logic Subsystem (RLS), and an energy-based learner (SLEB). We reviewed the author's 2025 papers and the local code. The November discussion proposed an ICML experiment and a larger private research programme. Neither the schedule nor the tentative GPU allowance is a current commitment.

- HMTT handles text partitioning and tokenization. Exact polynomial objects can enter the checker directly. Introducing a text parser now would confound translation and reasoning errors. [HMTT paper](https://www.researchgate.net/publication/393773297_Bridging_the_Semantic_Gap_A_Hybrid_Math-Text_Tokenizer_for_Enhanced_Logical_Reasoning_in_Large_Language_Models)
- RLS sections 5–6 motivate structured feedback, proof dependencies and growing knowledge. A fixed trusted kernel and a growing library of replayable derived facts address the paper's concern about an incorrect axiom corrupting later work. [RLS paper](https://www.researchgate.net/publication/395473790_A_Critical_Analysis_of_the_Proposed_Recursive_Logic_Subsystem_for_Self-Learning_LLMs_in_Scientific_Discovery)
- SLEB sections 3–6 and Appendix B motivate candidate generation, a verifier interface, energy, memory and recurring updates. The verified pilot below addresses only a small subset. Treat the original results tables as unreplicated. [SLEB paper](https://www.researchgate.net/publication/397885858_An_Energy-Based_Self-Learning_Engine_for_Neuro-Symbolic_Scientific_Reasoning)

### 19 December 2026 · Repository and scope reset

The local HMTT branch and live public master had identical tracked content at audit time. The working tree included a pre-existing untracked HMTT note. The directories `RSL/` and `EBSL-Engine/` were empty local placeholders. Git omits empty directories. The paper uses RLS, the user and existing folder use RSL. This journal uses **RLS** for the subsystem and proposes `src/rls/` and `src/sleb/` for importable implementations. Never create two independent verifier packages.

The current [trainer](archive/lora-pipeline/src/training/train_ananta.py) uses a pretrained causal model, its tokenizer and LoRA. It cannot test the proposed model. The HMTT suite previously ran with 23 passes and two failures. The keyword heuristic recognizes “hello” and the [fidelity metric](archive/hmtt-v1/evaluation/tfs_metric.py) gives a split number full credit. The [answer extractor](archive/lora-pipeline/src/evaluation/evaluate_model.py) reduced both “The answer is 1/2” and “The answer is 1/3” to 1 in isolation. Use exact arithmetic for this work. No old training metrics support the pilot.

### 19 December 2026 · Domain choice and literature review

This is a targeted review of available primary papers, preprints and tools through the date above. Reported external results belong to their authors. None of their benchmarks was reproduced here.

| Candidate domain | What a machine can check | Decision |
| --- | --- | --- |
| Sparse polynomial inequalities | A short algebraic witness and an exact coefficient identity over the reals | First. We can isolate the quality of each edit and construct deliberately misleading partial proofs. |
| Equational implication over magmas | A rewrite proof or an operation table falsifying the conclusion while satisfying the premise | Best second domain for testing generality and reusable lemmas. Requires two different search spaces and strong ATP baselines. |
| General Lean theorem proving | A proof of a frozen statement in an approved environment | Use Lean for replay now. Defer open-ended tactic search until representation and premise retrieval can be measured independently. |
| Nonlinear stability | A candidate Lyapunov function and proofs for positivity and decay under explicit assumptions | First application after generalizing the certificate grammar. It adds a meaningful choice of representation and coupled obligations. |

**Closest prior work and what changes in the experiment**

1. **Polynomial certificates.** Neural Sum-of-Squares predicts compact monomial bases and uses an SDP to finish the task. NSPI combines LLM conjectures with numerical repair, rational recovery and Lean. Another 2026 study trains an LLM with symbolic tools and coefficient residuals, and explicitly discusses sharing generator families between splits. Credit basis selection, repair and exact reconstruction separately. A successful SOS demonstration alone cannot establish novelty. [Neural SOS, ICLR 2026](https://arxiv.org/abs/2510.13444) · [NSPI, ICML 2026](https://proceedings.mlr.press/v306/zuo26f.html) · [Learning to Coordinate Symbolic Tools](https://arxiv.org/abs/2608.00326)
2. **Energy and iterative reasoning.** EBT refines candidate outputs through energy gradients. November's EBR optimizes latent states and explicitly reports second-order training costs. December's EMS separates fixed-energy training from inference search and reports a tradeoff between more starting points and more optimization steps. Their algorithmic tasks do not establish polynomial proof performance. Compare discrete scoring, learned recurrence and true gradient refinement at matched cost. [EBT](https://arxiv.org/abs/2507.02092) · [EBR](https://arxiv.org/abs/2611.08977) · [EMS](https://arxiv.org/abs/2612.07853)
3. **Ontologies and proof dependencies.** SciLib represents Mathlib declarations as typed RDF. TheoremGraph connects formal and informal statements for retrieval. Compiling description-logic constraints into circuits shows how explicit semantics can constrain neural predictions. The MathAgent study found modest aggregate gains from graph or retrieval context in its Lean experiments, with some configurations getting worse. Start with scoped mathematical relations, executable conditions and provenance. Test the graph separately from the effect of adding mathematically valid pruning rules. [SciLib data](https://zenodo.org/records/20034395) · [TheoremGraph](https://arxiv.org/abs/2606.25363) · [Ontology compilation](https://arxiv.org/abs/2601.14894) · [MathAgent ablations](https://arxiv.org/abs/2609.34460)
4. **Formal proof search.** AlphaGeometry used synthetic training and symbolic deduction. AlphaProof and NanoProof illustrate explicit proof states and search. A December Lean study found that training recipes can rank differently at intermediate and full budgets. Its recipe comparisons used single runs. Measure complete certificates over several budgets and seeds. [AlphaGeometry](https://www.nature.com/articles/s41586-023-06747-5) · [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y) · [NanoProof](https://arxiv.org/abs/2610.11605) · [Matched-budget study](https://arxiv.org/abs/2612.08936)
5. **Strong symbolic competition.** The Equational Theories Project checked more than 22 million implications in Lean. Rózsa searches for both proofs and countermodels. Twitch learns term patterns from successful or failed equational proofs. A separate LEGO-Prover audit found no direct reuse of purportedly learned lemmas in that system. Require proof traces and a removal experiment for any memory claim. [ETP](https://arxiv.org/abs/2512.07087) · [Rózsa](https://arxiv.org/abs/2610.26467) · [Twitch](https://arxiv.org/abs/2603.06849) · [LEGO-Prover audit](https://arxiv.org/abs/2504.03048)
6. **Scientific use.** Existing work already learns symbolic Lyapunov functions from synthetic problems or reinforcement learning. Recent work routes certificate obligations to SMT and Lean and explores exact certification for particular control systems. The payoff for Ananta would be a checkable, useful change to a proposed invariant or bound, plus evidence about which assumptions matter. [Global Lyapunov code and benchmarks](https://github.com/facebookresearch/Lyapunov) · [Analytical Lyapunov discovery, ICML 2025](https://proceedings.mlr.press/v267/zou25a.html) · [LLM2Cert](https://arxiv.org/abs/2610.30524) · [December control study](https://arxiv.org/abs/2612.02656)

### 19 December 2026 · Reproducible CPU pilot

**Question.** Can learned energy choose a first square that leaves a solvable residual? Does that choice lead to a complete proof when a fixed cheap algorithm handles the other two squares?

For a homogeneous quartic $p(x,y,z)$, construct $p = q_1^2 + q_2^2 + q_3^2$. Each quadratic uses at most three of $(x^2,xy,xz,y^2,yz,z^2)$ with coefficients in $\{-1,0,1\}$. Normalize global sign and permit repeated factors. Over the reals any exact witness proves nonnegativity. A failed decomposition rejects that witness. Only an explicitly checked negative evaluation refutes the inequality. Restricting the factor dictionary can exclude valid proofs.

A simple example is $p=2y^2z^2+z^4$. A tempting first square $(y^2+z^2)^2$ leaves $-y^4$, which is negative at $(y,z)=(1,0)$. The checker can eliminate this branch immediately. A valid witness is $(yz)^2+(yz)^2+(z^2)^2$. Counting repeated factors matters. Allowing rational weights would change the task again.

**Census and correction.** The initial census required exactly three nonzero factors, yielding 261,346 targets and 46,121 unavoidable first-step L1 failures. This accidentally penalized some shorter solutions. Superseded. The corrected census includes a zero padding factor, enumerates 273,819 unordered triples from 117 choices and produces 268,087 unique coefficient vectors. Of these, 261,217 require three nonzero factors in this dictionary. The last group is the denominator below. The count is independent of tie-breaking because a failure here means *every* minimizing choice is impossible to complete.

| First-choice objective | All minimizers fail | All minimizers fail after 13-point filter |
| --- | ---: | ---: |
| Absolute coefficient error (L1) | 46,019 | 17,331 |
| Squared coefficient error | 60,177 | 23,386 |

At a small integer point $a$, a valid remaining pair must have $r(a)=u^2+v^2$ for values the allowed quadratics can attain there. The 13-point census checks a safe bound $|u|,|v|\leq3$. Across 30,301,172 first moves it retained 3,128,314, including all 782,964 completable moves. The learning script uses the exact per-point allowed values. The 49-point version uses primitive integer triples in $[-2,2]^3$ up to global sign. Pointwise feasibility does not ensure one pair works at every point. These filters depend on the bounded dictionary. They need a new derivation for rational or larger factors.

**Independent verification.** Search expands coefficient vectors with integer arithmetic. [The checker](experiments/sos_pilot/sos_probe.py) evaluates both sides at $z=1$ on $\{0,1,2,3,4\}^2$ with Python integers. The difference has degree at most four in each variable. Five roots first in one variable and then the other force the difference to vanish identically. Homogeneity uniquely restores the power of $z$. This proof covers precisely the stated representation. Sampling arbitrary points would give weaker evidence. The check shares basis ordering with the generator, so an independent statement encoder remains useful. A local check accepted all 117 single-factor identities and rejected 1,755 one-coefficient perturbations. Lean replay is pending. Elan was present with no installed Lean toolchain.

**Model.** A randomly initialized 56 → 48 → 1 tanh network scores each surviving residual. Inputs are 15 scaled absolute coefficients, 13 scaled point evaluations and their coordinatewise squares. The network has 2,784 trainable parameters. Lower energy is preferred. A deterministic enumerator supplies 116 choices. The neural model selects one, a shared second step filters possible final squares at 13 points and minimizes L1, and an exact single-square lookup attempts to close the identity. Dictionary order resolves ties. The separate pair index measures whether the first move could have succeeded and also supplies a full exact baseline. The learned search never gets the answer from that index.

**Data and leakage audit.** Test generators use 36 three-term factors with exactly one pure square monomial and two mixed monomials. Training generators use the other 80. Delete targets with shorter proofs and remove exact test targets from the training pool. Sample 16,000 distinct training targets with seed 2026. Withhold all 41,348 unique feature vectors that the model scores on the test split from both training classes. Exhaustive pair membership supplies positive and negative labels within the finite grammar. There are 14,480 usable comparisons after filtering. Alternative factorizations can cross generator families, and train and test share arithmetic, the factor dictionary and label-generation machinery. This is a controlled exploratory split. The test inputs informed exclusions, and the same split was examined during development. Use a fresh blinded split for any confirmatory claim.

**Training journal.** Fixed training pairs a relatively large-residual viable move with a minimum-L1 impossible move. Adam uses 12 epochs, batches of 256, learning rate 0.005 and initialization/shuffle seeds 11, 23, 47. In the mined variant, at epochs 5 and 9 the model reselects its lowest-energy known impossible alternative for each comparison. This is hard-negative mining with an exhaustive teacher. It costs additional scoring passes. It establishes neither autonomous knowledge growth nor a test-time gradient loop. An earlier exploratory run excluded only viable residual duplicates and reported 82.93–87.03% first-move viability for the fixed model with 13 points. The stricter split and complete-proof metric below supersede it.

**Final measurements.** Each row covers the same 7,756 unique test targets. Triples give counts in seed order. Viability means an exact pair exists after the chosen first move. Completion counts independently checked full witnesses. The direct pair solver returns its own pair. All other rows use the same greedy second step.

| First choice | Viable | Completed | Mean completed |
| --- | ---: | ---: | ---: |
| L1, unrestricted | 5,096 | 4,856 | 62.61% |
| L1, 13 points | 6,544 | 6,204 | 79.99% |
| L2 squared, 13 points | 6,584 | 6,060 | 78.13% |
| Fixed energy, 13 points | 6,577 / 6,621 / 6,494 | 6,016 / 6,080 / 5,938 | 77.51% |
| Mined energy, 13 points | 7,007 / 6,982 / 6,901 | 6,344 / 6,320 / 6,248 | 81.28% |
| L1, 49 points | 7,728 | 7,108 | 91.65% |
| L2 squared, 49 points | 7,688 | 6,856 | 88.40% |
| Fixed energy, 49 points | 7,669 / 7,694 / 7,684 | 6,966 / 6,997 / 6,990 | 90.05% |
| Mined energy, 49 points | 7,706 / 7,715 / 7,704 | 6,955 / 6,943 / 6,962 | 89.65% |
| First viable move from index, greedy completion | 7,756 | 7,258 | 93.58% |
| Direct pair lookup with its witness | 7,756 | 7,756 | 100% |

**Interpretation.** The 49-point L1 method left a solvable branch on 7,728 targets. Of its 648 total failures, just 28 came from an impossible first choice. The remaining 620 came from completion. Ranking the first move has very little headroom for improving viability here. A choice of another feasible branch could still improve completion. Returning the exact pair solves the whole set using a small index. This supports testing repairs and joint choices on harder tasks. There was no matched runtime or training-cost evaluation. These numbers cannot support speed, general theorem-proving, ontology, recurrence or scientific discovery claims.

**Reproduce from the repository root** with Python 3.12.16 and NumPy 2.3.5, as run on arm64 CPU. Both scripts generate all data in memory. Leave Python assertions enabled. Exact counts should match. Floating-point optimizer trajectories may vary across BLAS implementations.

```sh
python3 -B experiments/sos_pilot/sos_probe.py
python3 -B experiments/sos_pilot/sos_pilot.py
```

| Artifact | SHA-256 at this run |
| --- | --- |
| [Census and interpolation checker](experiments/sos_pilot/sos_probe.py) | `21ef6e596473e46c03f3ebbe1afd0f4db61a48e0bc9d96e9165425412e2c0b1d` |
| [Learning and evaluation](experiments/sos_pilot/sos_pilot.py) | `d650118003d35590b2a5e3b41e89e044511c15ee0738a2b00fca542427f66cb1` |

## Proposed implementation in ananta-oss

### Mathematical contract

**RLS owns truth conditions.** A problem states the coefficient ring, ordered variables, quantifiers, domain assumptions, polynomial, direction and any strictness. Search bounds and the permitted proof language live in a separate search configuration. Changing a search bound cannot change the proposition. The first supported theorem is $\forall x\in\mathbb R^n,\ p(x)\ge0$ for a rational polynomial. Reject unsupported hypotheses at the boundary. Never drop them.

A certificate is a finite list of pairs $(w_i,q_i)$ with rational $w_i\ge0$ and rational polynomial $q_i$. The checker reconstructs $\sum_i w_i q_i^2$ and compares every coefficient with the original target. Canonical sparse polynomial records consist of sorted exponent tuples and reduced numerator/positive denominator pairs. Reject floats, noninteger or negative powers, wrong arity, undeclared variables, duplicate serialized terms and invalid denominators. Arithmetic inside the implementation combines like terms and drops zeros. Bound input size explicitly and report resource exhaustion separately.

| Call | Returned evidence | Who may use it |
| --- | --- | --- |
| `check_candidate(problem, witness)` | Verified identity, invalid witness with a concrete discrepancy, or unresolved with reason | Replay, supervision and reporting |
| `check_counterexample(problem, point)` | Exact negative value and checked domain membership, or a rejected point | Only a checked counterexample can refute the universal goal |
| `inspect_partial(problem, state, bounds)` | Exact residual, missing assumptions, necessary-condition violations and rule IDs | Search and learning |
| `replay(problem, evidence, environment)` | Independently reconstructed statement, proof check, dependencies and environment version | Admission to the verified library |

At problem level use **PROVED**, **REFUTED** and **UNKNOWN**. At candidate level distinguish malformed, invalid, incomplete, checked and resource-limited. Exhausting a bounded search only rules out that certificate family. A numerical SDP failure, missing premise or timeout leaves the original problem open. Never use an unresolved theorem as a negative example. In a proof with assumptions, reject a counterexample unless it satisfies all of them.

**Formal replay.** Generate a closed Lean declaration from a frozen statement and a supplied witness. Use exact rational constants and a structural proof by nonnegative squares, nonnegative products and sums, with polynomial normalization for equality. Allow an independent solver to search only in a named baseline. Pin Lean, Mathlib, imports and accepted axioms. Check the elaborated statement against a trusted challenge, audit dependencies and reject placeholder proofs or extra axioms. Record arithmetic verification and Lean replay separately. Test sign changes, missing terms, altered binders and strengthened assumptions. [Lean validation guidance](https://lean-lang.org/doc/reference/latest/ValidatingProofs/) · [Lean SOS search and witness replay](https://github.com/leanprover/sos)

### Ontology and recursive knowledge

Model a small typed set of objects first. A `Goal` has variables and assumptions. A `Rule` has an input type, prerequisites, justified transformation and generated obligations. A `Candidate` proposes an application under a particular goal. A `Certificate` discharges one or more obligations. A `Lemma` carries its statement, proof, premises, dependency IDs and checker version. Derived conclusions must retain all undischarged hypotheses. Search suggestions, informal analogies and empirical observations stay tagged with their evidence.

For example, multiplying a valid inequality by a weight requires proving the weight is nonnegative. A negative weight invalidates that use of the rule. A missing sign leaves an obligation. A pruning rule based on a residual being the sum of two bounded integer squares has a scope that includes the factor grammar and slots remaining. Applying it to rational factors without a fresh derivation would be unsound. These are executable conditions. A graph edge alone cannot discharge them.

Use immutable source facts and append-only derived records. Index a verified lemma by normalized statement and assumptions. Require acyclic dependency references, scope checks and replay on admission. Invalidate dependent records after a changed premise or checker until replay succeeds. Store unsuccessful patterns as search experience. Never add an axiom from model output. Freeze the library before evaluation and exclude transitive target dependencies. Compare a flat collection of identical facts, typed relations with matching information, and shuffled advisory relations under identical hard constraints. Disable each reused lemma and measure the impact on new problems. Retrieval counts alone cannot establish reuse.

### SLEB objective and smallest complete loop

**Repair to the paper.** With $p_\theta(s)\propto e^{-E_\theta(s)}$ on fixed finite support, differentiating the expected energy gives

$$
\nabla_\theta\mathbb E_p E_\theta
=\mathbb E_p[\nabla_\theta E_\theta]
-\operatorname{Cov}_p(E_\theta,\nabla_\theta E_\theta).
$$

The derivative of an expectation has a plus sign on the score-function term before substituting $\nabla\log p$. The positive-minus-negative likelihood gradient in SLEB §6.3 requires a different objective. An embedding of a discrete verifier result trains the embedding weights, while the symbolic computation still has no ordinary derivative through a discrete edit. Appendix B also assigns the negative label to the endpoint of descent without checking correctness. Use checked labels independently of energy.

For the first discrete model, minimize the pairwise logistic loss below over comparable states of one problem and remaining budget. A positive has a checked completion. A negative has a proved obstruction within the declared search language or is an explicitly invalid complete witness. Train separately on partial viability and complete validity. A legal partial object may still be hopeless for this budget.

$$
\ell(\theta)=\log(1+\exp(E_\theta(s^+)-E_\theta(s^-))).
$$

1. Encode the original target, factor slots, remaining budget, exact residual, assumptions and previous diagnostics. Supply only information available before the proposed edit. Keep oracle labels and planted witnesses outside the model inputs.
2. Initialize an empty certificate or a corrupted candidate. Enumerate admissible factor insertions, deletions, replacements and coefficient changes. Canonicalize signs and order, deduplicate states and keep multiple competing branches. Give every baseline the same moves.
3. Train a small Transformer from random weights to assign one scalar energy to a whole candidate. Use typed monomial, coefficient and factor records. Pool across unordered factors and test permutation invariance. Start with the pilot MLP and a matched policy/value network as controls.
4. Score edits, retain low-energy candidates and reserve some exploration budget. Keep a visited set and support backtracking. A temporary residual increase can be necessary. Immediately check proposed completions. A low score is never acceptance.
5. If verification fails, attach the discrepancy to that branch and revise it under a fixed edit budget. Return a verified witness, a checked counterexample, or an unresolved report with rejected approaches and the next useful question.
6. On training problems only, mine confidently wrong candidates, replay checked positives and update the weights. Compare frozen weights, repeated training on fixed data, online replay, and library growth separately. Log searches as well as training passes.

**Distinct energy experiment.** The current pilot is a discrete ranking model and can also be interpreted as a value function. To demonstrate gradient-based SLEB, represent a fixed set of candidate coefficient choices by logits $z$, form continuous features from their softmax, and optimize a scalar $E_\theta(p,z)$ for a fixed step budget. Decode deterministic discrete proposals, canonicalize and check each one. Keep exact rational arithmetic outside autograd. Train on corrupted solutions at multiple distances and validate the direction of the gradient by finite differences and actual decoded improvement. A loss fitted only at discrete vertices leaves the interior unconstrained. Compare zero steps, random steps, explicit residual descent, learned recurrent updates, discrete ranking and energy descent with equivalent initialization, decoding and verification. Report backpropagation, restarts and failed checks in the cost. A win confined to ranking supports ranking alone.

### Implementation order and decision criteria

Each row describes a proposed reviewable change. The legacy training and deployment command is unnecessary for these experiments. Keep the checker importable in a CPU environment without Torch, network access or a model checkpoint. Pin versions and use the existing Python packaging convention.

| Step | Proposed paths and deliverable | Evidence needed to advance |
| --- | --- | --- |
| 1. Exact core | `src/rls/polynomial.py`, `src/rls/checker.py`, `tests/test_rls.py`. Define canonical rational arithmetic, candidate and goal outcomes, and diagnostic evidence. | Replay the pilot witnesses, accept reordered factors and equivalent rational forms, reject coefficient corruptions and negative weights, distinguish an invalid proof from a false claim. Test zero, malformed and resource-limited cases. |
| 2A. Formal verification | `formal/Ananta/`, `src/rls/lean.py`. Pin Lean and Mathlib. Generate a deterministic proof from a supplied certificate. | Cross-check a frozen suite with an independently generated theorem statement. Report rejections and timeouts. Every formal success passes statement and axiom checks. |
| 2B. Search and data | `src/data/sos.py`, `src/evaluation/sos.py`, `configs/sos.json`. Version the generator, task splits, corruptions, counters and classical solvers. | Reproduce the census. Establish easy and genuinely difficult slices and record preprocessing costs. Include false and out-of-grammar cases. Freeze the next test set before tuning. |
| 3. Discrete learner | `src/sleb/state.py`, `src/sleb/energy.py`, `src/sleb/search.py`, `src/training/train_sleb.py`. Implement the edit loop, replay buffer, seed control and checkpoint resume. | Tiny-batch memorization, held-out checked repairs, verified changes to trained parameters, repeatable restart, no oracle calls during inference. Compare beam search, a policy/value scorer and energy with identical edit menus. |
| 4. Gradient refinement | `src/sleb/refine.py`, `tests/test_sleb.py`. Add relaxed variables, gradient steps, decoding and explicit budgets. | Gradients agree with finite differences away from discontinuities. More refinement yields better verified outcomes than equal-cost controls on fresh structure families. Report failures as well as gains. |
| 5. Recursive knowledge | `src/rls/library.py`, `src/rls/rules.py`. Track scoped rules, proof dependencies, versions, invalidation and retrieval. | Independent replay, assumption mutation and revocation tests. Show actual downstream use and a matched removal experiment. |
| 6. Scientific task | `src/data/lyapunov.py`, `src/evaluation/lyapunov.py`. Couple one candidate function to multiple exact obligations. | Recover independently checked known examples and identify which assumption or parameter variation breaks a certificate. Have a domain expert assess whether the output advances the investigation. |

Steps 2A and 2B can proceed together once the contract is fixed. In CI, give the arithmetic and model checks independent jobs. Keep the existing HMTT failures visible. Add a small pinned formal replay suite when its toolchain is available. The full census can run outside the fast test suite.

**First harder experiment.** Use quartics in four and five variables with four to six factors, then sparse sextics. Vary one axis at a time. Include cancellation-heavy expansions and withheld interaction patterns. Create repair inputs by deleting a term, flipping a sign, replacing a factor or perturbing two coefficients whose effects interact. Evaluate empty-start and repair separately. Always provide identical initial damage to competitors. Accept any verified witness. Group variable renamings, sign symmetries, scaled duplicates, related source problems and all corruptions of one target into a single split. Preserve an unseen generator and an independently sourced set. Use exact negative evaluations for false controls. Include a known nonnegative example outside the chosen grammar to test abstention.

Before training, measure direct enumeration, meet-in-the-middle lookup, filtered greedy and beam search, backtracking with constraint propagation, and an SDP solver with exact rational reconstruction. Report an unrestricted SOS solver separately if its witness language is broader. Charge index creation, memory and amortization at the actual query volume. Increase difficulty only where valid examples remain checkable and the strongest appropriate baseline leaves meaningful room. If exact methods dominate, keep them as the solver and move the learned choice upstream to candidate invariants.

**Evaluation contract.** Save revision and dirty diff, dependency versions, split and library hashes, hardware, seeds, candidate traces, decisions, proof objects, counters and timings. Measure complete verified solves under time caps and separately under fixed checker-call caps. Report scope, training and indexing cost, peak memory, latency, coverage, invalid witnesses, false acceptances, unknowns, and proof size. Use paired comparisons by problem family and across multiple training seeds, with uncertainty intervals. Predeclare budgets on development data. A false acceptance blocks a correctness claim. A higher viability score alone cannot justify scaling. Require a reproducible improvement over the strongest applicable comparator on independent held-out families at matched cost before increasing model size.

### First scientific extension

For a polynomial vector field $\dot x=f(x)$ with $f(0)=0$, ask a researcher to specify the region and stability or decay claim. For a first global sufficient condition, propose a polynomial $V$ with $V(0)=0$ and a rational $\epsilon>0$. Search for exact SOS proofs of both

$$
V(x)-\epsilon\lVert x\rVert^2\ge 0,\qquad
-\nabla V(x)\cdot f(x)-\epsilon\lVert x\rVert^2\ge 0.
$$

The first witness supplies positivity and radial growth. The second proves strict decrease away from the origin. Return the actual conditions verified. A claim of exponential decay would require an appropriate stronger bound, for example $-\dot V\ge cV$ with $c>0$. Record any theorem connecting the inequalities to dynamical conclusions as a separate proof obligation. Region-specific certificates need explicit constraints and multiplier rules.

A smoke test is $f(x,y)=(-x+y^3,-y-xy^2)$ and $V=x^2+y^2$. The mixed terms cancel so $-\dot V=2(x^2+y^2)$. At $\epsilon=1/2$ both required polynomials are positive rational multiples of $x^2+y^2$. Changing $y^3$ to $2y^3$ gives $-\dot V=2(x^2+y^2)-2xy^3$, negative at $(2,2)$. This refutes that choice of $V$ for global decrease. It leaves the system's actual stability open. A useful research instrument shows the cancellation, the violated condition and the exact counterexample, then lets the researcher constrain the next candidate.

## Handoff and next journal entry

### 19 December 2026 · Verification record

Both scripts exited successfully from the repository root. Recomputed the displayed percentages and checked per-seed counts against stdout, rehashed both scripts, resolved the local links, and checked the modified vector-field example at $(2,2)$, where the proposed decay polynomial equals $-16$. The independent arithmetic checker accepted all 7,756 direct-lookup witnesses. The earlier HMTT test findings come from the separate repository audit. This run exercised the pilot and documentation only. Future engine work starts here.

The existing scripts are local research probes. No production engine, trained Transformer, general autoprover, Lean replay, graph benefit or matched-compute win has been demonstrated. The pilot is deterministic data plus a seeded CPU training run. Its checker is intentionally restricted to the homogeneous quartic format. Begin with step 1 above. Keep these small fixtures as regression evidence even if later domains change.

For each new entry record the date, commit or file hashes, question, hypotheses, exact code and commands, data and exclusions, budgets, results by seed, known confounds, decision, and the observation that would reverse it. Clearly mark exploratory, replicated, superseded and rejected claims. Link large artifacts and proofs from this file.

### 19 December 2026 · RLS exact core started

Base `1031759`, branch `codex/rls-exact-checker`. The first implementation covers universally quantified non-strict polynomial nonnegativity over real variables with rational coefficients. Python and JSON callers share a checker. A partial certificate describes an append-only branch. A negative residual at a point can rule out extending the branch, while only a negative value of the original target can refute the theorem. Keep these evidence paths distinct.

Acceptance requires replaying the 7,756 pilot witnesses against the original independent interpolation check, rejecting corrupted proofs, exact rational and counterexample controls, and safe outcomes on unsupported or oversized requests. No training data, weights, or learned verdicts are needed for this stage.

**First smoke checks.** The JSON command proved $x^2/2-x+1/2=(x-1)^2/2$. The partial API returned residual $-y^4$ for the misleading square in the census example. At $(1,0)$ the residual was $-1$ and the original target was zero. The branch was blocked and the counterexample was rejected. Both left the problem UNKNOWN. The probes are optional caller-supplied rational points. Passing them leaves a branch open.

**API and replay checks.** Twelve tests passed with Python 3.14.7. They include a one-part-in-$10^{50}$ identity discrepancy, repeated factors, exact cross terms, negative weights, malformed JSON, extra assumptions and resource limits. For the modified vector field, the check at $(2,2)$ gives $-20$ for the decay obligation after subtracting $\epsilon\lVert x\rVert^2$, consistent with $-16$ before subtracting that margin. The test supplies the polynomial directly. Differentiation is outside the checker.

The [replay driver](experiments/sos_pilot/replay_rls.py) independently regenerated the deterministic direct-lookup choices in the original factor order. It used no saved learned model or original output files. Every valid witness passed both checks. Zeroing its first nonzero square produced 7,756 invalid witnesses and zero false acceptances. This shows agreement for the bounded pilot, including corruption of a needed factor. Both paths share the generator and ordering conventions. The interpolation check applies only to ternary homogeneous quartics, and formal Lean replay is still open.

### 19 December 2026 · Step 1 complete, arithmetic verdict only

The public [Python API](src/ananta/rls/__init__.py) and [JSON command](src/ananta/rls/__main__.py) share protocol `ananta.rls.v1`. See the [executable examples and limits](docs/rls.md). An extra field on the statement, even a plausible hypothesis, invalidates the request. A resource limit yields UNKNOWN. The serialized verdict is meaningful alongside its original input. A future library must bind that input and independently replay it before admission.

| Reproduction command from repository root | Local result |
| --- | --- |
| `python3 -B -m unittest discover -s tests -p test_rls.py -v` | 12 passed with standard-library Python 3.14.7 |
| `python3 -B -m experiments.sos_pilot.replay_rls` | 7,756 witnesses and 7,756 corrupted controls as expected with Python 3.12 and NumPy |
| `ruff check --no-cache src/rls tests/test_rls.py experiments/sos_pilot/replay_rls.py` | Clean |
| `git diff --check` | Clean tracked changes |

Both README examples ran locally. A separate local differential check with seed 2718 drew 100 bivariate targets and three rationally weighted factors each, using powers 0 through 2 in each variable. Direct evaluation on the 25-point integer grid from −2 through 2 matched the computed residuals and all 2,500 counterexample decisions. This was an exploratory cross-check. The local CI configuration uses the standard-library suite on Python 3.11. Remote CI and the unrelated model training pipeline have not been exercised in this step.

| Local source snapshot | SHA-256 |
| --- | --- |
| [Package](src/ananta/rls/__init__.py) | `aa2ee40cbb4e646a5338eb8c185780c17656808148a41ee5312c644b449e318e` |
| [CLI](src/ananta/rls/__main__.py) | `be0949c7583d7a3e37372458c40db4ff758510291a557dde7de049bb08ebbae2` |
| [Checker](src/ananta/rls/checker.py) | `ef8b775d603fb8a2835b01bf371f424693e3ad49bc9278f7c93b438cc4936445` |
| [Arithmetic](src/ananta/rls/polynomial.py) | `e27459ccb9449172a9ca0fe2cc4bdce403fdc99b1006e5c80da02e23928e7b08` |
| [Tests](tests/rls/test_checker.py) | `d85373ab7ea5ab61978e2c9f5114302dae7a2d62dd0ab2135791e9d2a41f3734` |
| [Replay](experiments/sos_pilot/replay_rls.py) | `dc110b3c8722e3f14c91c089c2548498d6aa0982df3f4e126871c807da457c4c` |

**Decision.** Use this checker for the supported fragment in the next search benchmark. Any false acceptance, exact-arithmetic disagreement, or proof replay against a different statement reopens step 1. Keep learned search, formal proof replay and derived-lemma admission independently measurable.

### 22 December 2026 · Paper audit, literature refresh, RLS v2 and the end-to-end design

**Scope.** Re-read the four Ananta papers against the code, refreshed the literature to December 2026 and wrote the end-to-end design: [design](docs/design/2026-12-22-ananta-end-to-end-design.md). Digests are in [docs/research/papers](docs/research/papers/) and surveys in [docs/research/literature](docs/research/literature/). A network outage interrupted the first round of agents; the surviving self-learning survey was complete and the rest were rerun.

**Paper audit.**
- None of the four papers' result tables come from experiments. Treat every reported number as hypothetical. The SLEB "46/50 vs o3 28/50" claim is one sentence about the author's own SciChain-50 benchmark, judged by the system's own RLS, with no task definition.
- SLEB: the §6.3 gradient is wrong. The correct gradient of the stated objective is E_p[∇E] − Cov_p(E, ∇E), and the objective is degenerate under a learnable energy offset. Appendix B labels negatives by chain position, and gradient descent makes the "negative" the lowest-energy point. The §6.6 PDE has a sign error (backward heat equation). The verifier contributes no real gradient. A finite-difference script confirms the corrected formula: [sleb digest](docs/research/papers/sleb.md).
- HMTT: Eq. (1) is false, since BPE is invertible. Figure 2's axes exceed TFS's own [0, 1] bound. The v1 code was lossy: five distinct input pairs produced identical ids. [hmtt digest](docs/research/papers/hmtt.md).
- RLS: a critical analysis of a hypothetical proposal, with no schema or experiments. Correction to the 2025–November 2026 entry above: the RLS paper does not discuss proof dependencies; that idea entered from the later design work. [rls digest](docs/research/papers/rls.md).
- About 30 citations across the papers have wrong arXiv IDs or authors.

**Literature verification.** All journal arXiv IDs checked by the surveys resolve to the papers described: EBR 2611.08977, EMS 2612.07853, 2608.00326, TheoremGraph 2606.25363, 2601.14894, MathAgent 2609.34460, NanoProof 2610.11605, 2612.08936, ETP 2512.07087, Rózsa 2610.26467, Twitch 2603.06849, LEGO-Prover audit 2504.03048, LLM2Cert 2610.30524, 2612.02656, Neural SOS 2510.13444. NSPI is 2605.15445 (ICML 2026, PMLR v306 zuo26f). Two corrections: EMS sweeps starting points and optimization steps separately and does not report a matched-cost tradeoff; Neural SOS's ICLR 2026 venue is not shown on arXiv and is unconfirmed.

**Findings that change the plan.**
- The pilot cannot be made hard by scaling: every nonnegative ternary quartic is SOS (Hilbert). The benchmark moves to non-SOS forms that need multipliers, exactness traps, held-out families and false statements.
- The checker must accept Gram-matrix evidence with an exact PSD check. An exact LDLᵀ certificate from a rounded 21×21 Gram matrix has 277-bit entries and hits `MAX_INPUT_BITS = 256`.
- The closest prior art to the lead's thesis is Lean World Models (2612.34760, 21 December 2026). The novel parts are the single rule object, status-aware labels and counterexample pairs. The headline experiment compares in-loop symbolic training with filter-only use of the same checker at matched compute.
- UNKNOWN is never a negative label. Expert iteration on exact labels is the core learning rule; the energy is trained with a contrastive loss and scores candidates before verification.
- HMTT v2: single-digit numbers, a 16k vocabulary, byte-level BPE whose merges respect lexer atoms, and a structured channel for RLS. TFS is retired.

**Implemented and measured.**

| Change | Command | Result |
| --- | --- | --- |
| RLS v2: recursive proof trees with rules `sq`, `const`, `scale`, `add`, `mul`, `lemma`, `cancel`; content-addressed lemmas; per-request product budget | `.venv/bin/python -B -m unittest discover -s tests -p 'test_rls*.py'` | 28 passed, including 150 seeded random trees checked against an independent evaluator and Motzkin via `cancel` |
| Pilot replay against v2 | `.venv/bin/python -B -m experiments.sos_pilot.replay_rls` | 7,756 witnesses and 7,756 corrupted controls as expected |
| Lean 4 + Mathlib project `formal/AnantaFormal` (Lean v4.38.0-rc2) | `lake env lean` on a smoke file | README example and Motzkin checked; axioms only propext, Classical.choice, Quot.sound |
| HMTT lossless pipeline, byte-level BPE, `tokenizers` pinned below 1.0 | `.venv/bin/python -m pytest -q tests/test_hmtt.py` | 47 passed; `decode(encode(s)) == s` on 300 generated cases |
| Lean replay `src/rls/lean.py`: structural proofs (`sq_nonneg`, `mul_nonneg`, `add_nonneg`, `nonneg_of_mul_nonneg_right`, `ring` for identities only), axiom audit | `.venv/bin/python -m unittest tests.test_rls_lean -v`; `python -m src.rls.lean --selfcheck` | Lean accepted 503/503 kernel-proved requests (3 examples, 250 random trees, 250 pilot witnesses) and rejected 63/63 tampered statements; allowed axioms only. One run, 772 s. A first run rejected 16 large statements on Lean's `maxRecDepth`, a resource limit, fixed in the generated header; no kernel disagreement |
| Lint configuration `ruff.toml` | `ruff check` on touched files | Clean; 32 pre-existing findings remain in untouched `HMTT/utils/logging.py` and two `__init__.py` files |
| CI runs every RLS test file | `.github/workflows/ci.yml` | Not run remotely |

M4 throughput, measured under load from parallel Lean builds: about 19.9k tokens/s at 11M parameters and 1.7k at 114M in fp32 on MPS. Half precision is not faster per FLOP.

**Decision.** Adopt the end-to-end design as the working plan, pending the lead's choices in its §14. Next: Lean replay agreement, Gram/PSD evidence in the kernel, the ontology store, and RLS-Hard with classical baselines. No learning experiment starts before Phase 2 identifies tiers where the classical baselines fail.

### 22 December 2026 · Gram evidence and the kernel branch

**Change.** The kernel accepts Gram evidence: a monomial basis z and a rational matrix Q. It checks zᵀQz equals the target exactly, then decides PSD by fraction-free symmetric elimination. A failure returns `gram.not_psd` with a rational witness v and vᵀQv < 0, which callers can re-check. A `gram` node also works inside proof trees, including under `cancel`. The protocol version stays `ananta.rls.v2`, because every earlier request is judged exactly as before.

| Check | Result |
| --- | --- |
| 21×21 Gram matrix from Clarabel with Peyrl–Parrilo rounding at 2⁻¹⁰ | Flat `sos` evidence: UNKNOWN, since the LDLᵀ squares need 287-bit coefficients. As `gram`: PROVED in about 12 ms (median of 7, 5–47 ms under load). Lean replay about 64 s |
| Random matrices | 300 PSD (over 100 singular) accepted; 300 indefinite rejected, each witness re-checked independently |
| Kernel suite on Python 3.11, standard library only, no Lean | 43 tests pass at the kernel commit; 70 pass with 5 Lean tests skipped at the branch tip; every commit passes on its own |
| Lean selfcheck after removing the lake template library | PASSED in 20 to 47 s over three runs |
| Full RLS suite with Lean at the branch tip, Python 3.11, standard library only | 70 tests OK, none skipped, 624 s. Lean accepted 546/546 kernel-proved requests (4 examples, 250 random trees, 250 pilot witnesses, 42 Gram certificates) with the three allowed axioms; both checkers rejected 106/106 tampered statements |

**Fixes found while assembling the branch.** The package root re-exported the ontology store, which imports the Lean runner, so `python -m src.rls.lean` executed `lean.py` twice. Importing `src.rls` now loads only the kernel. With `lake` installed but no Mathlib build, the Lean tests started cloning Mathlib and then failed; `lake_path()` now raises a clear error naming `lake exe cache get`, and a test covers it. The Lean suite built its pilot requests by importing the NumPy-based pilot, so with Lean but no NumPy its main agreement class never ran; the 250 witnesses now come from a fixture, and the requests built from it are identical.

**Decision.** The pilot scripts are committed byte-identical to the SHA-256 recorded on 19 December, so their lint findings stay until the next rerun records new hashes. The kernel is PR #5 and the HMTT lexing fixes are PR #6. Next: independent Lean statement generation (K2) and wider tamper classes (K3), then the hard benchmark on top of the kernel branch.

### 22 December 2026 · RLS-Hard Phase 2: classical baselines

**Change.** RLS-Hard exists (PR #7, stacked on #5). It has three parts:
- 13 seeded families in tiers A–E whose ground truth the kernel checks;
- four classical baselines that the kernel re-judges;
- a harness that runs each attempt in a worker killed at the cap.

The runs used seeds 0–2, 8 items per family, a 20 s cap and `OMP_NUM_THREADS=1`, on Python 3.12 with the pinned stack. The M4 was shared with other jobs (load average 10–25).

| Check | Result |
| --- | --- |
| Solved by any baseline at the cap, mean over 3 seeds | A 0.12, B 0.06, C 0.44, D 0.60, E 1.00. At 0.1 s: A 0.12, B 0.04, C 0.26, D 0.58, E 1.00 |
| Families the baselines fail | A.affine 0/24; A.proj 0/18 at heights 1–3; each B family 1–2/24; C.robinson_proj 0/14 at heights 2–3; C.robinson_affine 0/24; D.rational_weights 7/24 (0/12 with 3 variables); D.real_zeros 12/24 |
| Families that are too easy | E.false_shift 24/24, down to δ = 10⁻⁵; D.near_boundary 24/24, with ε = ε*/2 solved through the k = 1 multiplier; C.planted_sparse 24/24 |
| Soundness | 0 wrong verdicts in 1,536 attempts. The kernel reproduces the recorded result for all 312 items, including 24/24 broken trees rejected with the named rule |
| Reproducibility | Seeds regenerate byte-identical. An independent recount of the curves matches `results.json`, which regenerates byte-identical from the runs |
| Time | No solve took over 1.7 s. 148 attempts were killed at the cap, and 54 of the 179 unsolved items had a baseline cut off |

**Review findings.** I checked the agent's report before committing it.
- **No baseline uses lemmas.** Every A, B and C.robinson item is a base-form lemma applied with a substitution, which the kernel's `lemma` rule checks in one step.
  - The top-degree form of every A.affine, B.product and C.robinson_affine item factors over Q into the substitution's own linear forms: 72 of 72, at most 14 ms each with sympy.
  - A classical solver could factor, recover the substitution, and prove the base form by SDP. It would likely solve those families.
  - So these tiers are hard for lemma-free SDP; they are not yet shown hard for classical methods.
- **The A.affine proof has a narrower scope than reported.** The agent's proof that no uniform multiplier solves A.affine is correct, but it needs a kernel direction. It covers the 18 items with 3 or more variables, not the 6 with two.
- **"More time would not change the picture" is only partly supported.** It holds for the solves (none over 1.7 s), but not for the 148 attempts killed at the cap.
- **The multiplier probe was overstated.**
  - Its general-multiplier margins run from −5·10⁻¹⁰ to −4·10⁻⁴, not "about −10⁻⁷".
  - Facial reduction reaches +0.75 only on the untransformed Motzkin and Choi–Lam items, not on Robinson.
  - Its documented command could not run and named the wrong `--per-family`. Both are fixed, and the current generator rebuilds its 21 items.
- **The harness had no test.** Three aggregation tests now cover it, and each of three planted bugs makes them fail.

**Decision.** The Phase 2 gate passes provisionally. The baselines fail on:
- the rational-weight and real-zero traps, where rounding rather than lemma recovery is the obstacle;
- projective images at heights ≥ 2, which the factorization test does not cover.

Next steps:
- Build the lemma-aware baseline (B2) before any C5 claim on tiers A–C.
- Replay the items in Lean once K2 lands (B3).
- Add harder variants and the multiplier-degree holdout (B4).

### 22 December 2026 · K2 and K3: Lean statements independent of the kernel

**Change.** Every Lean theorem statement and lemma name now comes from `src/rls/lean_statement.py` (PR #8, stacked on #5). That module reads the raw request and imports only the standard library. Proofs are still rendered from the kernel's parse, so Lean checks a proof built from the kernel's view against a statement built without it. A request with no Lean statement is rejected before Lean runs. The tamper controls grow from one coefficient bump to six classes.

| Check | Result |
| --- | --- |
| Full RLS suite with Lean at the branch tip, Python 3.11, standard library only | 83 tests OK, none skipped, 554 s [one run]; `--selfcheck` PASSED |
| Two injected kernel bugs (`terms_of` drops the last term; `encode` flips the sign), each making the kernel PROVE 4 requests, one a forged lemma | Old replay: Lean accepts 3 of 4 under each bug. New replay: 0 of 4 [reproduced side by side] |
| Six tamper classes over 23 requests: drop a term, add a term, change an exponent, swap two variables, scale by −3/2, claim 0 < P | 128/128 tampered blocks fail inside Lean; 23/23 honest blocks pass; Python returns UNKNOWN on all 105 request tampers |
| Planted bugs in `lean_statement.py` | 5/5 caught by its tests (kernel import, unsorted canonical JSON, zero terms kept, duplicate variables, id check removed) |
| CI-equivalent run per commit | 70, 79 and 83 tests OK, Lean tests skipped as on CI |

**Review findings.**
- **Our errata misdescribed the old code.** `lean.py` already rendered goal and lemma polynomials from the raw JSON. The kernel dependence was elsewhere:
  - lemma theorems were named by the claimed id, which only the kernel checked;
  - one renderer wrote both statement and proof;
  - nothing independent validated the request.

  Errata `rls.md` §C now says so.
- **Header and proof still share one generated Lean file.** The proof renderer emits only fixed tactic names, integers and `v{i}`. Lean 4.38.0-rc2 ships `con-leche`, whose `--module --compare` mode checked statements between a challenge and a solution in a prototype. It accepted the honest pair, refused a changed coefficient, and refused a challenge on the untrusted path, at about 31 s per batch [one run]. It is not integrated.

**Decision.** K2 and K3 are done pending review of PR #8. Merge order: #3, #6, #5, #8, #7, then #4. B3 (Lean replay of every RLS-Hard item) is unblocked.

### 22 December 2026 · B2: a lemma-aware classical baseline

**Change.** `src/baselines/lemma.py` (PR #9, stacked on #7) reads an affine substitution off the target by exact factoring, proves a degree-0 or degree-2 cofactor by its unique Gram matrix, and answers only after the kernel PROVES the proof. `lemma` cites the training forms (Motzkin, Choi–Lam); `lemma_all` adds Robinson. It ran on the Phase 2 items: seeds 0–2, 8 per family, 20 s cap, Python 3.12, pinned stack plus sympy 1.14.0.

| Check | Result |
| --- | --- |
| Prediction: solves A.affine, B.product and C.robinson_affine | Held. `lemma`: A.affine 24/24, B.product 24/24. `lemma_all`: also C.robinson_affine 24/24; without Robinson's lemma it stays 0/24 |
| Still hard for all six baselines at the cap | B.sum 2/24, B.substitution 1/24, projective images at heights 2–3 (A.proj 0/12, C.robinson_proj 0/14), D.rational_weights 7/24, D.real_zeros 12/24 |
| Soundness | 0 wrong verdicts in 768 attempts; recounted from the raw rows |
| Time | Every attempt ended within 54 ms |
| Reproducibility | Split manifests byte-identical to the Phase 2 runs; the pooled report regenerates byte-identical |
| Planted bugs | Two of mine (the training library citing Robinson; the product cofactor dropped) and five of the agent's each fail the new tests |

**Review findings.**
- **The Phase 2 run commands no longer reproduced.** `run` defaults to every registered baseline, so after B2 they would have run six baselines and not four. They now name their four.
- **B2 does not prove a Robinson lemma itself.** Robinson's top form has Motzkin's factor pattern, so the matcher anchors and then finds no training form that fits.

**Decision.** A.affine, B.product and C.robinson_affine are hard only for lemma-free solvers. The families left for a learner to win are B.sum, B.substitution and projective images at heights 2–3, plus the D traps. C.robinson_affine separates a learner from B2 only through the library.

### 22 December 2026 · K4: an anchored ontology log and a contradiction alarm

**Change.** Each line of the ontology log stores the chain head after it, and `Store(..., anchor=h)` refuses a log whose chain does not pass through `h` (PR #10, stacked on #5). A statement that would be both an active THEOREM and REFUTED raises `Contradiction` inside admission, so nothing is written.

| Check | Result |
| --- | --- |
| Before the change | Dropping the last line of a test log, an invalidation, made a STALE theorem active again, and the log loaded silently. Swapped, deleted and inserted lines also loaded. Both contradiction orders were admitted |
| New tests on the old module | 7 failures and 1 error for the intended reasons; 28 OK after |
| Planted bugs | 9/9 caught (the agent's), plus two of mine: no head check, and anchor must equal the final head |
| CI-equivalent run; with Lean | 76 OK (5 Lean skips); `tests.test_rls_ontology` with Lean 28 OK in 43 s. Merged with #8: OK |

**Limits.**
- The chain has no key. A rewrite with fresh heads, or a cut at a line boundary, is caught only with an anchor, and no caller records one yet.
- The alarm fires before Lean replay, so it does not tell a kernel bug from a statement bug.

### 22 December 2026 · Repository restructure (PR #11)

**Change.** The eight stacked PRs were merged in their recorded order (#3, #6, #5, #8, #10, #7, #9, #4) into `refactor/repo-structure`, and the repository was restructured on top (PR #11):
- One installable `ananta` package under `src/ananta/` (`rls`, `domains`, `baselines`, `evaluation`, `hmtt`) replaces the `src.*` imports and the separate `HMTT/` package. One `pyproject.toml` replaces two `setup.py` files, three requirements files and `ruff.toml`. The kernel and generators keep zero dependencies.
- Tests mirror the package under `tests/<package>/`, with the kernel fixtures in `tests/rls/fixtures/`.
- Retired code moved to `archive/`: the LoRA fine-tuning pipeline, which never produced a checkpoint, and HMTT v1 material (the TFS metric the design retired, untested demos and stale notes).
- One CI workflow runs lint, kernel, baselines and hmtt. A Lean replay workflow runs the kernel suite with Lean when the kernel, its tests or `formal/` change. The Claude review workflow failed on every PR (no app, no API key, an input the action ignores), auto-merge let one approval squash-merge a PR, and the conflict check repeated GitHub's own; all three are deleted.
- The README is now a landing page; the kernel reference is in `docs/rls.md` and the HMTT reference in `docs/hmtt.md`.

**Reading older entries.** Entries before this one name the old layout in their commands (`src.rls`, `HMTT`, `tests/test_rls*.py`). Their links point to where the files live now. The paper digests in `docs/research/papers/` are dated the same way; the errata follow the new paths.

| Check | Result |
| --- | --- |
| Suites | Kernel 89, generators 14, baselines and harness 21, HMTT 116: all pass. Kernel and generators run on an install with no dependencies |
| Lean from the new layout | `--selfcheck` PASSED; the kernel suite with Lean ran all 89 tests with none skipped, in 641 s |
| RLS-Hard regeneration | All 312 items for seeds 0–2 byte-identical to the Phase 2 copies. The six committed manifests differ only in the generator's module name, now `__name__`. Both `results.json` files regenerate byte-identical |
| Fixtures | The two fixture writers regenerate `tests/rls/fixtures/` byte-identical at the new path |
| Packaging | The editable install imports from another directory; the wheel carries `multiplier_grams.json` |
| Docs | The README quick start, the `docs/rls.md` examples and the HMTT walkthroughs run as written; a link check finds 0 broken local links |
| Lint | `ruff check .` is clean, outside `archive/` and the two hash-pinned pilot scripts |

**Incident.** B3's first Lean replay of RLS-Hard items ran a single `lean` process that pushed this machine to 29 GB of swap and 157 MiB of free disk. I stopped it and the agent running it. B3 will restart in small batches with `lean --memory` and a free-disk check.

**Decision.** PR #11 is the one integration point for review. Phase 3 is built on this layout.

### 22 December 2026 · Phase 3 S0: the action language round-trips every v0 certificate

**Question.** The v0 action language has three actions on one open goal: `use`, `use_cancel` and `divide`. Can it express every generator certificate in the seven families it serves, through tokens and back to a proof the kernel PROVES? Design §11 stops Phase 3 if it cannot.

**Change.** The new package `ananta.sleb` (PR #12, stacked on #11) needs only the standard library. It holds:
- the lemma library, with exact division;
- `apply` and proof assembly;
- a 63-token vocabulary with a structured channel computed left to right;
- reading certificates as action paths.

The [plan](docs/design/2026-12-22-phase3-s0-plan.md) fixes seven choices the design left open. Among them, `use_cancel` leaves a residual as `use` does, and numbers are written least significant digit first.

| Check | Result |
| --- | --- |
| S0 gate: seeds 0–2 and 1000–1009, 8 items per family ([result](experiments/sleb_v0/README.md)) | 728 of 728 round trips |
| Tests | 38, on a bare Python 3.11. Seven of eight planted bugs caught; the eighth cannot change behaviour |
| Context | First states take at most 1,839 of 2,048 tokens; the library takes 361 and an action at most 28 |
| Cost, single-threaded, two runs | `apply` 0.75–1.7 ms per action at the median; final kernel check 1.5–3.6 ms |

**Findings.**
- 20 of 80 A.proj training items from seeds 1000–1009 repeat an evaluation item, because height-0 maps are the identity. Dropping repeats by content id (§7) is required.
- Showing the residual under `[DIAG]` repeats the goal, and cut the diagnostic in 29 later states. S2 should show it once.

**Decision.** S0 passes. S1 builds the model and round-0 imitation on these tokens.

### 23 December 2026 · Phase 3 S0 review: the step code defers to the kernel at its limits

**Question.** Does the S0 step code agree with the kernel on adversarial actions, and not only on generator certificates? A model's actions are untrusted, so a step called closed must be a proof the kernel accepts.

**Method.** A reviewer that did not write the code attacked it with fuzzing and crafted actions. It reproduced each defect with a script.

**Findings** [measured]. The algebra held: with the limit involved raised, the kernel proved every path it had refused. All six defects were limits that the step code checked differently from the kernel:
1. A step could close while its node broke the 256-bit input limit.
2. Each step had its own product budget, but the kernel has one per proof, so six valid steps closed a path the kernel refused.
3. `divide` cost the remainder's size per step, over 100 s on x0¹² in 8 variables.
4. A 34-step path broke the depth limit of 32.
5. Like terms could merge past 77 digits, but only in actions longer than the 64-token room.
6. One overflow at the edge of the context had no stated rule.

**Change** (PR #12, three commits):
- `extend(claim, steps, action, library)` replaces `apply`. The kernel's own parser and rules conclude each step's node. A closing step stands only when the kernel proves the whole path. The copy of the kernel's strictness rule is gone.
- `divide` keeps its remainder in a heap, so a step costs what it charges to the budget.
- Actions are capped at their 64-token room, and merged coefficients are checked.

| Check | Result |
| --- | --- |
| The review's scripts, rerun on the fix | Findings 1–4 end in `limit`; the 33-step path proves. The kernel proved all 7,657 large-number steps that closed and all 3,667 random paths that closed |
| Decoder fuzz | 889,215 random sequences, each decoded or refused cleanly |
| S0 gate, then seeds 3–50 | 728 of 728; then 2,688 more items, 0 failures |
| Same results | Old and new code give identical nodes and residuals on the gate's 663 steps |
| Cost, the same steps timed back to back | An open step costs 0.93× its old time; a closing step 3.9×, for the whole-path check |
| Tests | 45; all 12 planted bugs caught |

**Second review** [measured]. The same reviewer checked the fixes and found two more defects, each reproduced:
- **Dead check.** The dead check at probe points used the kernel's 2,048-bit arithmetic limit, which no proof depends on, so a nine-step path that the kernel proves ended in `limit`. Now a probe value past the limit decides nothing.
- **Spelling.** The decoder read several spellings of one action, and the encoder's spelling of a 49-token action took 70 tokens. Now each action has one spelling: the decoder refuses any other, and the encoder refuses any action the decoder would not read back as itself.

After the fixes, both dead-check paths close and are proved. The reviewer's fuzzers decoded 1,095 spellings, each re-encoding to the same tokens, and closed 1,105 paths, all proved. The gate gives the same results apart from timings. Tests: 49; all 15 planted bugs caught.

**Decision.** S0 stands under the stronger contract. S1 builds on `extend` and on one spelling per action.

### 24 December 2026 · Phase 3 S1: imitation fails the stop rule

**Question.** Can a 15.3M-parameter model trained from scratch read a lemma application off a goal polynomial? The [S1 plan](docs/design/2026-12-23-phase3-s1-plan.md) fixed the run and the rule before training.

**Result** [measured, one seed; [record](experiments/sleb_v0/README.md)]. Policy-only search at checker budget 64 solved **6 of 145** held-in A.affine items of height 2: 4.1%, 95% interval 1.9% to 8.7%. The rule asked for more than 10%. A fixed list of guesses that never sees the goal solves 4. At budgets 1 and 4 the model solved none.

**What it learned** [measured, exploratory]. It spells valid actions: 2% of its steps are `syntax`. It reads part of the maps' linear coefficients. It picks the lemma at chance among the three, and reads almost nothing of the offsets. Fresh problems from its own training distribution go little better.

**What this does and does not say.**
- It refutes this representation, model size, action format and amount of training together. It does not say which of them is at fault.
- It says nothing about SLEB's energy, value or diagnostic heads, or about claims C1 to C3. None of them was trained.
- The kernel, the data stream and the scoring held: no checker disagreement, no crash, and the verdict recomputes from the committed searches.

**Decision.** Phase 3 stops at S1, as its design says. Design §4 (representation) and §5 (model) are rethought before any search work. Any new attempt gets its own plan and rule, fixed before it trains.

### 27 December 2026 · The Phase 3 targets are not hard, and a redesign around obligations

**Question.** Before S1's successor gets a rule: would small checked steps make the task solvable without any learning?

**Method** [measured; [`slice_probe.py`](experiments/rls_hard/slice_probe.py), [record](experiments/rls_hard/slice_probe.json)]. With all variables but one set to zero, a goal p = f(m) and its lemma application still agree. So small integer maps can be enumerated one variable at a time and tested exactly on each slice. The kernel then proves the whole answer.

| Result | Value |
| --- | --- |
| Committed items solved, no family hint, integer maps up to height 3 | 144 of 144: A.proj, A.affine, B.sum, B.substitution, C.robinson_proj, C.robinson_affine |
| Slowest item | under 0.2 s |
| S1's 145 gate items at budget 64, slices checked, goal never read (estimated upper bound) | 69 |
| The same at budget 8 | 2 |
| A policy that reads each slice perfectly, budget 8 | 143 |

**What this corrects.** The entry on B2 said that B.sum, B.substitution and projective images at heights 2–3 were left for a learner to win. They are not: they were unsolved by the baselines we had, not hard. The Phase 3 gate against the classical portfolio could never have been passed.

**What it says about small steps.** They would have passed S1's 10% rule at budget 64 with no learning at all. A fair rule reads a budget where guessing fails, so the redesign reads budget 8.

**Ontology.** An audit found that no code outside its own tests uses the ontology store, and that S1's lemmas came from a fixed list. So S1 says nothing for or against ontologies in the reasoning loop.

**Decision, pending the lead.** The [redesign](docs/design/2026-12-27-phase3-redesign.md) makes a typed rule turn each goal into obligations that the model sees and the checker tests, reads lemmas from the store, and compares the model with a copy that takes the same steps without seeing the obligations. C5 leaves Phase 3 until a benchmark exists that enumeration does not solve.

### 27 December 2026 · Redesign R0: enumeration by slices is a registered baseline

**What was built** [measured; [record](experiments/rls_hard/slice_baseline/README.md)]. The search inside the slice probe is now two baselines: `slices`, which may cite only the training lemmas, and `slices_all`, which adds Robinson's. The harness ran both on the Phase 2 items of 12 families (E.broken only tests the kernel), seeds 0–2, at the 20 s cap. The probe keeps its bounds for a policy, which did not change, and takes its solves from the baseline.

| Result | Value |
| --- | --- |
| `slices_all` on the six families that only apply lemmas | 144 of 144 |
| `slices` on the four of them that need only the training lemmas | 96 of 96 |
| Wrong verdicts | 0 in 768 attempts |
| Slowest solve, slowest attempt | 58 ms, 1.3 s |
| All eight baselines together at the cap | 1.00 on every family except D.rational_weights (0.29) and D.real_zeros (0.50) |

**What it says.** Given the lemmas, nothing in tiers A to C is hard for classical search. With the training library only, C.robinson_affine stays at 0 and C.robinson_proj at 0.33, so these two test whether a learner can find a lemma. The search's shapes and height limit are the generator's own, so the result measures the benchmark, not the method's reach.

**Independent review.** It reran all 288 items with the same verdicts, and found no wrong answer and no match lost, against its own enumeration of about 25,600 small goals and 8,133 random ones. The record had overstated the reach: projective maps that vanish together, some slow goals inside the shapes, and quadratic maps with a linear term all end without an answer, and it now says so. Of 75 planted bugs the first tests missed 22; the tests now miss 3, all of which leave the answers as they are.

**Effect.** The harness now runs B5 by default, so any new family is measured against it too.

### 27 December 2026 · Redesign approved; rules and the standing lemma log (R1)

The lead approved the [redesign](docs/design/2026-12-27-phase3-redesign.md) with its three rules and its training time.

**Built.** `rls/rules.py` holds typed rules, the axis and face obligations they set, and the diagnostic for a partly filled lemma application. The store logs rules beside lemmas, so one snapshot id names both. The six standing lemmas were admitted through the kernel and Lean into a committed log, and SLEB's scoring library is read from that log. It is the same library S1 was scored with. The training stream still draws its named lemmas from the generator.

**Checked** [measured].

| Check | Result |
| --- | --- |
| Slices of the 208 S0 certificates in A.affine and A.proj | every one `met`, on axis and face |
| One wrong coefficient planted in a slice | never `met` unless the slice is unchanged; 95–96% `dead` on an axis and 98% on a face over three draws, the rest `open` |
| Completions of a `dead` fill | negative at its witness every time |
| Lean on the six committed lemmas and a tampered copy of each | 6 accepted, 6 rejected |

**Choice.** Obligations try 64 probe points. With S1's 8, 90–91% of the wrong slices are `dead` on an axis and 93–94% on a face, and 64 cost about twice the evaluations, because judging stops at the first negative point. S1's own dead check keeps its 8, so its searches still replay.

**Independent review.** Separate polynomial code found no completion of a `dead` fill that leaves a nonnegative residual, over 74,245 `dead` verdicts and 296,980 random completions. The review found no change in how the store treats records, and seven faults worth fixing here, all fixed: the text of the second rule did not say that `f` is the base form, and following it rejected every correct fill; hiding an unknown id hid nothing and said nothing; an exported lemma could be edited in the shared view; a log line of an unknown type loaded as a record; a rule took its obligations in any container; Lean could start four capped processes at once; and three sentences claimed more than the code does.

**A limit of the rules.** `dead` rules out this step, not every proof. If the goal is half of a lemma's image, the right maps are `dead`, though a proof that scales the lemma exists. No SLEB action scales a lemma, so nothing it can express is lost.

**Also.** Lean now runs with a memory cap set in the code: 6 GB on macOS, and 13 GB on Linux, which counts Mathlib's 6.3 GB of mapped files as Lean's own. With 6 GB there, the CI job failed before any proof. One uncapped process had taken the machine's memory and disk on 22 December.

**Planted bugs.** Of 110 bugs planted in this code by a separate tester, the first tests caught 79. The tests were extended until all 110 were caught, and replanted after the review fixes.

**Next.** R2: steps, transcripts, data and search. Nothing has trained.

### 27 December 2026 · Small steps, their data and the frozen sets (R2)

**Built.** The model can now fill a lemma's maps one variable at a time (`sleb/steps.py`), and every step is judged and costs one check. The search that ran S1's whole actions runs these steps too. One item stream feeds the three arms: T sees each obligation, H sees only the variable's name, F writes the whole action. Sets K and N are frozen, and N's eight new lemmas are proved by the kernel and Lean in a log that the training stream never reads. `experiments/sleb_v1/run.py` trains and scores an arm, and `verdict.py` reads the three rules from its searches.

**Measured before any training.**

| At 8 checks | K, 145 items | N, 144 items |
| --- | --- | --- |
| A policy that never reads the goal, estimated | 2 | 2 |
| A perfect reader through the real search, 20 runs | 133.1 | 143.8 |
| A perfect reader, depth first | 142.7 | 144.0 |

The plan had quoted the depth-first figure for K. The real search starts over after a refused step, so its ceiling is lower. The pass marks, 73 and 36, stay. The blind figure is an estimate, not a bound: the reviewer's policy with exact chances solves 3 of K and 2 of N.

**Checked.** 20,000 training items gave no label that fails to replay and none too long. T and H differ only in the obligation's polynomial. No item of N follows from a Motzkin or Choi–Lam lemma in one step with maps up to height 2. After the training loop was shared between S1 and the arms, a small S1 run gives the same losses, searches and result as before.

**Independent review.** Its own arithmetic, search and sampler agreed with the code: 3,000 searches in small steps, every state of all 289 items in all three arms, and a tiny run killed at every chunk, which always resumed to the same record. It found no fault that would spoil a run. It did find that the verdict trusted folder names: six 12,000-token runs passed all three rules. The verdict now checks each run's arm, seed, tokens, settings and ontology. The wrong-obligation check took most of N's donors from the same lemma, so it now takes another lemma's. A 2M-token pilot ends before a second checkpoint, so resuming is tested by stopping seed 0's first run once.

**Planted bugs.** A separate tester planted 193 bugs in the training loop, the arms' run, the verdict and the seams between the parts. The first tests caught 124. With the tester's additions 4 stay uncaught, and none of them changes a result. It found no fault in the code.

**Pilot** [measured], arm T, 2M tokens, not evidence: 6,233 tokens/s, 6.0 GB of memory at most, loss from 3.60 to 0.94. The end scoring, five sets of searches, took about two minutes. It solved nothing, and three quarters of its samples did not yet spell a step.

**Next.** R3: a pilot, then seed 0 of the three arms.

### 28 December 2026 · Small steps with obligations fail G1 and G2 (R3)

**Question.** Can the model fill a lemma's maps one variable at a time when the ontology's rule tells it what each step must satisfy? The [redesign](docs/design/2026-12-27-phase3-redesign.md) fixed the runs and the rules before training.

**Result** [measured, one seed; [record](experiments/sleb_v1/README.md)]. No. At 8 checks arm T solved **0 of 145** items on known lemmas, where G1 asks for 73, and **0 of 144** on new lemmas, where G2 asks for 36. H, which does not see the obligation, also solved none. F, which writes the whole action as S1 did, solved 3 and 0, and guessing solves an estimated 2 of the first set. Seeds 1 and 2 were not run, and G3 is not read.

**What it learned** [measured, exploratory]. Almost only the spelling of a step. It gives the three lemmas the same chances whatever the goal is. The right goal saves it 3.0 nats on the first action, of the 8.3 it pays with another goal. On 300 fresh items of its own training stream it solves all 35 whose maps are the identity, 4 of the other 265, and none of the 78 of the kind that is scored. H and F do the same. So the task was not learned at all, and the zeros are no gap between training and test.

**What this does and does not say.**
- Two action formats have now failed at the same place: no model matches the goal to a lemma. All of them name the lemma before they write any map, so the whole match has to happen unseen. That this order is the cause is a guess, and nothing here tests it.
- Showing the obligation made the labels of known lemmas cheaper, by 1.04 nats an item (95% interval 0.84 to 1.25, one seed), and those of new lemmas not clearly (0.14, −0.12 to 0.38). No solve came of it. With both arms at zero, the runs do not settle whether it helps.
- It refutes this format, model size and amount of training together, not any one of them.
- It says nothing about learning from the checker's failures (C1 to C3), which was never trained.
- The rules, the lemma log, the kernel and the scoring held. The verdict recomputes from the committed searches.

**Independent review.** It recomputed the verdict and every number, and had the kernel prove F's three solves. It found the first version of the exploratory analysis misleading in three places, all fixed above: the control with another goal often asked for another variable, which made the maps look read far more than they are; the fresh solves were not split by kind, which hid that nearly all were the identity map; and the saving from the obligation was left out.

**Decision.** The redesign stops here, as its §7 says. Any new attempt gets its own plan and rule, approved before it trains.

### 28 December 2026 · The lemma matching question, its data and its scoring (L0)

**Built.** The [lemma matching plan](docs/design/2026-12-28-lemma-matching-plan.md) is approved. `sleb/matching.py` holds its question (a lemma and the goal on one axis), the training stream, sets K and U, and rules M1 to M3. `sleb/matcher.py` trains an arm and asks it the questions, and `experiments/matching/verdict.py` reads the rules from the answers and names the next step. Nothing has trained beyond tiny test models.

**Measured before any training.**

| Check | Result |
| --- | --- |
| Training items of seed 0 drawn ahead, for both arms | 506,880, more than either run reads; each has exactly one lemma that fits |
| Tokens for each item | 233 in arm P, 155 in arm C; the longest row has 237 |
| The probe's best fixed slice for each lemma, and naming by the t⁶ coefficient, through the real scoring | the probe's own figures on U: 13 of 144, and 78% |
| Small models taught 66 questions, one for each arm | every slice met, every lemma named |

**Choices.** An item is drawn again when a second lemma fits its axis or when the axis is constant, so each question has one answer. The axis variable is always written x0. Because of the redraws, the right lemma is a named one on 43% of items and not half.

**Independent review.** Its own parser and arithmetic agreed with every label of 491,520 items, and its own scorer with the score of all 625 slices on all 289 items. It found no fault that would spoil a run. What it changed: the verdict gave a false reason for stopping when only M3 is missed; it read one arm without the other; it accepted answers that do not belong to their record; K's lemmas stood in one fixed order. It also showed that `none` is a harsher miss for arm P than anything arm C can say. Two tiny models said `none` to all 145 right lemmas of K, and wrote 49 and 41 good slices when told that the lemma fits. The rule stays as approved, and that second count is now recorded beside it.

**Planted bugs.** A separate tester planted 242 bugs. The first tests caught 176, and 60 of the others mattered: arm C could be shown the same lemma three times, the stream could show a banned lemma, sets K and U could be swapped. With its tests all but six are caught, and those six change nothing. After the review fixes, 260 bugs were planted again, the ones for changed code rewritten and new ones added for new code, and all were caught.

**Next.** L1: a pilot, then seed 0 of both arms.

### 28 December 2026 · The arms remember two lemmas and do not read a new one (L1)

**Question.** Can a 3.9M model learn one lemma match when it is asked for nothing else? The [lemma matching plan](docs/design/2026-12-28-lemma-matching-plan.md) fixed the runs and the rules before training.

**Result** [measured, one seed; [record](experiments/matching/README.md)]. Not for a lemma it does not know. After 75M tokens each, both arms write the right first slice on all **145 of 145** items of the two trained lemmas (M1 asks for 116). With a new lemma P gets **17 of 144** and C **14.3**, where M2 asks for 87 and one fixed slice for each lemma would get 13. P names a fitting new lemma on 95 of 144 and C on 59.7, where M3 asks for 90%. The plan's rule for this case is to stop, without the larger model.

**What it learned** [measured, exploratory]. Two lemmas by heart. Over every slice that training draws, Motzkin's lemma has 75 distinct axes and Choi–Lam's 149, and one of the two is the right lemma on 43% of the items. On 1,304 fresh items of the arms' own stream with one of them, P is right every time and C on all but a few. With a synthetic lemma as the right one, P writes a met slice on 12% if training had shown it that lemma and on 10% if not. C gets 8% and 9%. So the match was not learned in training either, and U's scores are no gap between training and test.

**What this does and does not say.**
- The two earlier designs solved almost nothing on K, and a short question with one step does not. That shows only that the first step of these two lemmas can be memorised once it is asked for alone.
- P reads a little of the lemma and C hardly any: with another lemma shown in its place, P's met slices on synthetic items fall from 11.2% to 5.4% and C's from 8.4% to 6.9%. A policy that sees only the axis would meet 18.5%, more than either arm.
- Asking for one lemma at a time (P) names lemmas better than choosing first (C), in one seed. Told the right lemma, both arms still write few right maps for a lemma that is not one of the two.
- It does not say whether more training, a larger model or another way to write the question would teach the match. The loss was still falling slowly. P's score on U rose from 6 to 17 in the last fifth of the run, or from 12 to 20 when told that the lemma fits, which may be noise.
- A stream in which 43% of the items ask about two lemmas rewards memory. Any next plan should count what a memory of the training set would score, on every set.

**Independent review.** Its own scorer gave the same marks and the same scores for each lemma, and the checkpoints gave all 3,468 answers again. It corrected the first version of this entry: the evidence that something is read rested on too weak a comparison, now replaced by the swap of lemmas and the policy that sees only the axis; the count of axes included a constant one that training never draws; and one sentence drew a cause from one seed.

**Decision.** The plan stops here, as its §7 says. The next plan is about reading lemmas, and nothing trains before it is approved.

### 28 December 2026 · Harder lemma goals, probed before planning on them

**Question.** The next direction leaves a lemma's maps to the ontology's rule and trains a model only to choose what to try. Is there a kind of goal where that choice is the hard part?

**Result** [measured; [record](experiments/rls_hard/choice_probe.json)]. Not among the eight kinds tried. An extra square stops B5, and the eight registered baselines prove 0 of the 72 goals they were given. But methods we did not have prove most of them. With whole-number maps, an SDP with lemma images as columns and a search that keeps only images below the goal prove 93 of 96 between them within 20 seconds a goal, and all 96 on a quieter machine. Fraction maps times an unknown factor beat those attacks, 0 of 24, and looked hard.

**A mistake caught in review.** I first wrote the plan around that last kind. The independent reviewer then proved all 24 of its goals, each in under 3 seconds. Where the factor is zero, the goal is exactly the extra square, and that gives the rest away. With three extra squares that attack proves 0 of 12, but slices that tolerate a few wrong coefficients prove 8 of 12 (9 on a quieter machine).

**Why.** For a fixed degree, "lemma images times squares, plus squares" is a convex cone, and the dual of the failed SDP scores every listed image at once, for any lemma. And a planted goal leaks its image wherever the extra terms do not touch it.

**What it does not show.** The kinds have 12 to 24 goals each, and "not a sum of squares" is numeric. That these eight fell does not prove that every kind will.

**Next.** The [choice plan](docs/design/2026-12-28-choice-plan.md) is proposed: keep the attacks as baselines, try at most three more kinds of goals, each attacked by someone who did not build it, and train nothing unless one survives.

### 29 December 2026 · Python and Lean agree on RLS-Hard

**Question.** Does Lean accept exactly the proofs that the kernel accepts, over everything the classical runs recorded?

**Result** [measured; [record](experiments/rls_hard/lean_replay.json)]. Yes. Of 549 distinct requests, the kernel proved 525 and Lean accepts all of them. The other 24 are the benchmark's own broken proofs, and Lean accepts none. Counterexamples have no Lean replay, so the 48 answers with one rest on the kernel alone.

**What went wrong on the way.** The first run seemed to show 48 disagreements. Three requests are too large on purpose, and Lean ran out of memory on them, which failed every request in the same file. Each request of such a file now runs again alone. The first run also solved the items again on another processor, where 78 answers came out slightly different. The requests are now collected once, on the machine that made the runs, and committed.

**What it does not show.** Both checkers could share a wrong idea of the problem. The Lean statements are built without kernel code to make that less likely.

### 30 December 2026 · Five more classical baselines

**Question.** Do the attacks that broke the choice probe's goals still work when they see only the goal, and do they reach anything new on RLS-Hard?

**Result** [measured; [write-up](experiments/rls_hard/attack_baseline/README.md)]. They work, and they do not. As baselines they prove all 120 of the probe's goals that fit the kernel's 256 terms, where the earlier eight prove none of the 72 they were given. On RLS-Hard they prove 97 of 288 items, all of which the earlier eight had solved. 29 items stay open to all 13.

**What the review caught.** On small goals of high degree, `below` ran far past its budget and took over 3 GB. Its tests had not looked there. It now declines what is too large, and a test holds it to that.

**What it does not show.** The attacks are tuned to our own generators. One changed constant can hide a goal from them, so a new kind of goal counts as hard only after they have been retuned to it.

### 30 December 2026 · Three rounds, no benchmark where choosing is hard

**Question.** Is there a kind of goal that classical solvers leave open, and where picking the right lemma image is what is missing?

**Result** [measured; [outcome](docs/design/2026-12-28-choice-plan.md#10-outcome-of-h1), [write-up](experiments/rls_hard/README.md)]. Not in three rounds. Lemma images under dense squares fall 104 of 104, goals that need a lemma proved first 128 of 128, and published polynomials 61 of 72. By the plan's own rule this direction stops, and C5 is withdrawn for polynomial certificates.

**Why.** Both training lemmas become sums of squares once multiplied by 1 + a² + b². So a goal built from their images has a multiplier too, and one SDP finds it without any lemma. Zeros block that SDP, but they also say which squares are allowed.

**What nearly misled us.** The 13 registered baselines prove 21 of 104 and 4 of 128. By them alone, both kinds would have looked hard. Only the attack built during the round showed otherwise.

**A fault found on the way.** The sampler in `multiplier_sdp.py` can draw the same points again and again when a goal's zeros fill planes. On one goal of round 3 it gave 363 of 462 equations and a false margin. The margins of the attack `zeros` on the biquadratic form of Choi and Lam are false for that reason. Proofs are not affected, because the kernel checks each one. `faces.py` has its own sampler.

**What it does not show.** The rounds used tuning goals only, and three published polynomials resist everything here. That a small checker has no such benchmark says nothing about richer domains.
