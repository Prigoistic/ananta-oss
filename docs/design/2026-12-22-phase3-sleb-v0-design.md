# Phase 3 design: SLEB v0 on RLS-Hard

| | |
|---|---|
| Date | 2026-12-22 |
| Status | Approved by the project lead on 2026-12-22. **Stopped at S1 on 2026-12-24** ([result](../../experiments/sleb_v0/README.md)): §4–§5 are to be rethought, and the proposed [redesign](2026-12-27-phase3-redesign.md) replaces §1, §3–§5 and §11 once approved. S0: [implementation plan](2026-12-22-phase3-s0-plan.md) |
| Parent | [End-to-end design](2026-12-22-ananta-end-to-end-design.md) §6, §7, §10–§12 |
| Inputs | RLS-Hard Phase 2 results (`experiments/rls_hard/README.md`, PR #7); B2 lemma-aware baseline (`experiments/rls_hard/lemma_baseline/README.md`, PR #9) |

## 1. Question and gate

Phase 3 asks one question. Does a small model, trained from scratch by expert iteration on exact kernel labels, solve held-out RLS-Hard items that two comparators do not, at matched compute? The model has an energy head that ranks candidates before they are checked, and the kernel's typed diagnostics are fed back to it. The comparators are:
- the same model trained as expert iteration plus an exact output filter;
- the strongest classical baseline.

The end-to-end design states the gate as "beats expert iteration + filter and the symbolic baseline on some held-out tier at matched compute, 3 seeds". It is fixed here, before any run:

- **Arms.**
  - SLEB v0 (§5–§7).
  - EI+filter (§8).
  - The classical portfolio: the four Phase 2 baselines plus both B2 configurations.
- **Library at test time.** Every arm gets the same library: the Motzkin, Choi–Lam and Robinson lemmas. No learned arm ever trains on Robinson, so the C families test a lemma the model sees for the first time.
- **Held-out tiers.**
  - `test_family`: C.robinson_proj, C.robinson_affine, C.planted_sparse.
  - `test_knob`: at least 4 variables, which means A.affine at 4–5 and B.sum at 4.
- **Pass.** On at least one held-out tier, both of these must hold:
  - SLEB's solve rate exceeds EI+filter's at a checker budget of 1024. It also exceeds the classical portfolio's at the same 20 s wall-clock cap per item. Training cost is reported, not charged per item, as end-to-end claim C5 specifies.
  - For each difference, the paired-bootstrap 95% CI over items, pooled over 3 training seeds × 3 item seeds, lies above 0. The point difference is positive in every training seed.
- **Fail.** Any other outcome. A failure is reported with its curves. It ends Phase 3 for this action language, not the project.

## 2. Where learning can win

Two sets of baselines have run on the same items: seeds 0–2, 8 per family, a 20 s cap.

- **The four lemma-free Phase 2 baselines** [measured, PR #7] fail every family that applies a lemma under a substitution. They also fail the D rational-weight and real-zero traps in part.
- **B2** [measured, PR #9] reads affine substitutions by factoring.
  - Citing only the training lemmas, it solves A.affine and B.product, 24/24 each.
  - With Robinson's lemma added, it solves C.robinson_affine, 24/24.
  - Every attempt ends within 54 ms.

**Corrected on 2026-12-27:** the first four rows below are not hard. Enumeration one variable at a time solves all of them, each in under 0.2 s ([redesign](2026-12-27-phase3-redesign.md) §2), so the gate in §1 cannot be passed.

Over the first six baselines, these families stay hard [measured]:

| Family | Solved at the cap | Why the classical methods stop |
|---|---|---|
| B.sum | 2/24 | Two or three images add up, so neither the target nor its top form factors into a single image |
| B.substitution | 1/24 | The maps are quadratic, so the target has degree 12 |
| A.proj, heights 2–3 | 0/12 | Projective images need the multiplied lemma and a `cancel` by the map's squared norm |
| C.robinson_proj, heights 2–3 | 0/14 | Same as A.proj |
| D.rational_weights, D.real_zeros | 7/24, 12/24 | Exact rounding, not lemma recovery |

So SLEB v0 can pass the gate only through the following held-out tiers:
- `test_family`, through C.robinson_proj at heights 2–3. This needs projective map recovery for a lemma never seen in training.
- `test_knob`, through B.sum at 4 variables. This needs a decomposition into images, which residual feedback serves directly.

Three held-out families cannot be won:
- C.planted_sparse: SDP solves it, 24/24.
- C.robinson_affine: B2 with the full library solves it, 24/24.
- A.affine at 4–5 variables: B2 solves it.

**Risk stated up front.** Projective and quadratic map recovery are also open to symbolic equation solving: unknown map coefficients, coefficient matching, then a Gröbner basis or integer search. Before claiming C5 on a tier, we build that solver as a classical arm (B5, §11). If it solves the tier quickly, only the comparison against EI+filter (a C1 precursor) is informative there.

## 3. Action language

A state is one open goal: a polynomial p over x0…x(n−1), together with the frozen library and the diagnostics received so far. Every action maps onto existing kernel rules, so a finished search assembles an ordinary `proof` request.

| Action | Arguments | Effect | Kernel rules | Families it serves |
|---|---|---|---|---|
| `use` | lemma id; one polynomial per lemma variable | Subgoal r = p − lemma∘map; closes when r = 0. B.sum needs two or three in sequence | `lemma`, `add` | A.affine, B.sum, B.substitution, C.robinson_affine |
| `use_cancel` | multiplied-lemma id; a map whose squared norm is the multiplier | Subgoal r = p − f∘map, where the lemma states (u² + v² + w²)·f; closes when r = 0, which is when ‖map‖²·p = lemma∘map. The action code computes the multiplier's certificate | `cancel`, `lemma`, `add`, weighted squares for the multiplier | A.proj, C.robinson_proj |
| `divide` | weight-1 factor 1 + Σ squares; p = m·q exactly | Subgoal q | `mul`, `add`, `sq` | B.product |

- **Cost and diagnostics.** Each application costs one unit of checker budget. It returns a typed diagnostic:
  - `closed`;
  - `residual`, with the exact residual and a probe flag when the residual is negative at a probe point, which makes the branch dead. A probe value past the kernel's 2,048-bit arithmetic limit decides nothing;
  - `invalid`, with the rule and the reason.
- **Step check.** The kernel's own parser and rules conclude each step's node on a fresh kernel budget. A node the kernel could not read or afford is `invalid` with code `limit`, before any search builds on it.
- **Final check.** A step that closes the goal stands only when the kernel proves the whole assembled path, as in Phase 2's `attempt()`, and only that verdict counts. This check also enforces the limits no single step sees: one budget of term products, 2,048 nodes and depth 32 per proof. A path that breaks one ends in `limit`.
- **Out of scope for v0.** Squares, Gram closing and refutation are not actions here. SLEB v0 scores 0 on D, E and C.planted_sparse, and the results say so. These tiers are not targets.

## 4. Representation

A fixed vocabulary of about 64 tokens:
- single digits, the minus sign and `/`;
- variable tokens x0–x7 and lemma variables;
- one separator per term;
- structure tokens: `[LIB]`, `[GOAL]`, `[DIAG]`, `[ACT]`, action names and diagnostic codes.

A parallel structured channel gives each token its type, term index and digit position from the right, as in end-to-end §8. This is the RLS half of the HMTT v2 contract. HMTT's BPE and region routing are left out, because RLS-Hard inputs contain no prose or code.

- **Numbers** are written least significant digit first. A digit's place value is then its offset in its number, so the channel is known for generated tokens too.
- **Lengths** [measured in S0, seeds 0–2 and 1000–1009, 104 items per family; [result](../../experiments/sleb_v0/README.md)]:
  - The six lemma statements take 25–80 tokens each, and the library takes 361.
  - A first state, library included, takes 522–862 tokens at the family median and at most 1,839. An action takes at most 26 of the 64 tokens it may use. The decoder refuses a longer one, and any spelling other than the one the encoder writes, so each action has one spelling.
  - A later state that also shows its residual under `[DIAG]` can hit the cap: 24 of B.sum's 130 later states were cut. That residual is already the goal, so S2 decides what `[DIAG]` shows.
- **Layout.** `[LIB] lemmas [GOAL] p [DIAG] last diagnostic [ACT] action`, with a 2,048-token context.
- **Long residuals.** A residual over 512 tokens is cut to its top-degree part, with a truncation marker.

## 5. Model

- **Backbone.** A decoder-only transformer with d = 384, 8 layers and 6 heads: about 15M parameters with its position and channel embeddings, under the 30M cap. It uses PyTorch MPS in fp32 (end-to-end §11).
- **Heads.** Each is small and reads the backbone's hidden states.
  - **Policy:** a tied LM head over action tokens.
  - **Energy:** E(s, a) from the hidden state at the action's end token. It is computed before the action is checked and sees only diagnostics already received.
  - **Value:** the logit of P(solve within b) at `[ACT]`, from the state plus an embedding of the remaining-budget bucket. It is used only to stop.
  - **Auxiliary:** the diagnostic code of a checked action, plus two witness features: a bucket for the residual's term count, and the probe sign.

## 6. Search

The search is best-first over open goals, with a checker budget B in {1, 4, 16, 64, 256, 1024}:
1. Sample K = 8 actions from the policy at temperature 1. Deduplicate them after canonicalizing the maps.
2. Order them by energy. Apply them in that order, one budget unit each.
3. A `residual` that is not dead becomes a new goal. Its priority is the value head's estimate.
4. Stop at the first assembled proof the kernel PROVES, when the budget runs out, or when every open goal has a value below τ. τ is set on training items only.

## 7. Learning loop

- **Data separation.**
  - Training items come from fresh generator seeds (1000 and up), restricted to `train`-split families and knobs.
  - Any item whose problem statement equals that of an item used for scoring is dropped: the evaluation seeds 0–2 and the held-in validation items. The [S1 plan](2026-12-23-phase3-s1-plan.md) made this stricter than a content id, which also hashes the evidence.
  - Held-out families and knobs are never trained on.
- **Lemma diversity.** Two base forms (Motzkin, Choi–Lam) are too few to learn "recover the map for the lemma in context". Training also uses synthetic lemmas: random nonnegative ternary sextics with a checked Gram certificate. Each comes in both shapes the base forms have, homogeneous with the multiplier u² + v² + w² and dehomogenized, so `use` and `use_cancel` both see new lemmas. They are composed with random maps of the shapes the families use. Robinson is never used. Distractor lemmas fill the library so that choosing a lemma is part of the task.
- **Round 0.** Imitation on generator certificates, converted to action sequences. Equivalent maps under the lemma's symmetries are all positives.
- **Rounds 1–R.** Search fresh training problems without their certificates. Label every checked action; UNKNOWN stays unlabelled. Then continue training:
  - policy imitation on proved paths;
  - energy by multi-positive InfoNCE over sibling actions from one state, with hard negatives taken from the model's own lowest-energy failures;
  - the value head by binary cross-entropy on solved-within-b;
  - the auxiliary heads by cross-entropy.
- **Canaries.** E.false_shift items join every search round. Any canary reaching PROVED halts the loop. The loop also halts on any disagreement between Lean and the kernel in the per-round replay sample.

## 8. Control: expert iteration + exact filter

The control shares SLEB's tokenizer, model size, training data, round count and number of search problems per round. It differs in four ways:
- it uses only the policy head;
- it samples complete action sequences without seeing any diagnostic;
- it ranks its samples by policy log-likelihood, not by energy;
- the kernel checks each sample once, for one budget unit.

At checker budget B it may sample as many tokens as SLEB spent at budget B, then check its B most likely distinct sequences. Matching inference tokens this way separates the energy head's ranking from sheer sample count.

It trains on its proved samples. This is end-to-end §10's C1 control at v0 scale.

## 9. Evaluation and matched compute

- **Items.** The committed Phase 2 items (seeds 0–2, 8 per family). Every tier is reported; the gate reads only the held-out tiers.
- **Curves.**
  - Solve rate against checker budget, from 1 to 1024, for SLEB against EI+filter.
  - Solve rate against wall-clock (0.1, 1, 10 and 20 s), for SLEB against the classical portfolio. These use the Phase 2 harness: one spawned worker per attempt, and the kernel re-judges every answer.
- **Matched compute.** Both learned arms get the same:
  - parameter count, training tokens and rounds;
  - search problems per round;
  - evaluation budget.
- **Goal-blind control.** Small items can be solved by guessing: a policy that ignores the goal is expected to solve 34% of held-in A.affine at budget 64 ([computed](../../experiments/sleb_v0/blind_control.py)). So every solve rate is reported beside the best goal-blind rate at the same budget, and a tier counts as won only above it.
- **Reported cost.** Training FLOPs (≈ 6·N·D), inference tokens and checker calls.
- **Statistics.** Paired bootstrap over items with 10,000 resamples, over 3 training seeds. No arm is chosen on a cheap proxy.

## 10. Compute

| Step | Estimate |
|---|---|
| Training | Measured for S1 at 14.2M parameters in fp32, load average 5–7: 7.4k tok/s at 8 × 768 tokens, 4.5–5.0k at 8 × 1,024 and 3.1–4.0k at 4 × 2,048. Half precision gives no gain. That is 15–25M tokens/hour on these contexts, a third of the 60M first assumed from 19.9k tok/s at 11M |
| Round 0 | 75M tokens of fresh examples, each about 800 tokens: about 94k examples and 3–4 hours ([S1 plan](2026-12-23-phase3-s1-plan.md) §6) |
| One search round | 5k problems × K = 8 × ≤64 checks. Kernel checks run in a CPU process pool. S0 measured single-threaded costs on v0 certificates. An open step takes 0.75–4.0 ms at the median, depending on machine load; timed back to back on the same steps, it costs what the step code did before the S0 review. A closing step adds the kernel's check of the whole path: 7.9 ms at the median and at most 76 ms at a load average near 21. A wrong `divide` can spend the whole product budget: x0¹² in 8 variables takes 5.2 s before it is refused |
| One arm, one seed | Not re-estimated yet. Round 0 alone takes 3–4 hours at the measured rate, so the first figure (a few hours per arm, two days for 2 arms × 3 seeds) is too low. S2's plan re-estimates it from S1's run |

Training throughput and step costs are measured. The search-round and per-arm figures are still inferred. Rent no GPU unless a model exceeds 50M parameters (lead's decision, 2026-12-22).

## 11. Milestones

| ID | Deliverable | Refuted / stop if |
|---|---|---|
| S0 | Serializer and action language (`extend`). Generator certificates round-trip to action sequences and back to proofs the kernel PROVES, on every train family | Any certificate fails the round trip |
| S1 | Model and heads; round-0 imitation; policy-only sampling on held-in validation items (fresh seeds, train-split knobs) | After round 0, policy-only sampling at budget 64 solves ≤ 10% of held-in A.affine validation items of height 2, so the representation cannot read maps. (Height 1 is left out because a policy that ignores the goal passes there by luck: [S1 plan](2026-12-23-phase3-s1-plan.md) §1.) Stop and rethink §4–§5 before any search work |
| S2 | Search with energy, value and diagnostics; expert-iteration rounds; the control arm | — |
| S3 | Evaluation: 3 seeds, curves, the gate answer recorded in the journal and the planner | — |
| B5 | Symbolic map solver as a classical arm, for every tier SLEB wins | It solves the tier at equal wall-clock (then C5 is not claimed there) |

## 12. Out of scope

- Library mining, the sleep phase and residual-driven curriculum (Phase 5).
- The C2/C3 ablations (Phase 4).
- The Lyapunov domain and continuous refinement (Phase 6).
- Any pretrained model (Track B).
