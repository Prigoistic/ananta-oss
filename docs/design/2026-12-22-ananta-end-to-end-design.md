# Ananta: end-to-end design

Date: 2026-12-22. Status: proposal for review. Sources: the four paper digests in
`docs/research/papers/`, the six surveys in `docs/research/literature/`, and the code on branch
`codex/rls-exact-checker`. Tags: **[measured]** run in this repo, **[verified]** checked against a
primary source by a survey, **[inferred]** design reasoning.

## 1. Thesis

Formal symbolic knowledge should sit inside the model's reasoning loop rather than only after it.
A typed rule ontology defines what the model may do. An exact checker returns typed outcomes.
Those outcomes train the model's representations, not just filter its outputs. Only checked
knowledge grows the library the model reasons with.

Prior work already shapes weights with symbolic feedback (semantic loss, KG-path rewards,
Hidden-Align, Lean World Models 2612.34760) [verified, `ontology-neurosymbolic.md` §2]. The slogan
is therefore not the contribution. What survives as novel [inferred, ibid. §6]:

1. **One rule object, four jobs.** The rule is the action, its precondition is the action mask, its
   diagnostic codes are the auxiliary head's classes, and its epistemic status decides what may
   become a training label.
2. **Status-aware learning.** Only records that two independent checkers agree are THEOREM or
   REFUTED become labels. UNKNOWN is unlabelled data, never a negative.
3. **Counterexample pairs against reasoning shortcuts.** Exact counterexamples become contrastive
   pairs.

No study found compares in-loop symbolic training with the same checker used only as an output
filter at equal total compute [absence claim, most likely to be wrong]. That comparison is
Ananta's headline experiment.

## 2. Falsifiable claims

Each claim names the result that would refute it. All comparisons are at matched total compute
(training FLOPs + inference tokens + checker calls), on held-out generator families, with ≥3 seeds,
paired bootstrap CIs, and solve rate reported as a curve over checker budgets 1…1024.

| ID | Claim | Refuted if |
|---|---|---|
| C1 | The typed-diagnostic, rule-scoped, status-aware proposer beats expert iteration + exact output filter. | The CI on the difference includes 0 at every budget. |
| C2 | The gain comes from the diagnostics' content. | Training on wrong-but-well-formed or shuffled diagnostics keeps the gain. |
| C3 | The gain lives in the representations, not only in inference-time repair. | Inference-only repair (no training on diagnostics) matches C1's arm, or ablating the probe subspace leaves performance unchanged. |
| C4 | A checked, recursive lemma library raises solve rate on held-out families. | Removing lemmas one at a time at matched budget changes nothing, or reuse counted from proof-dependency IDs is ≈0. |
| C5 | Learned search beats the strongest classical baseline on the hard tier. | SDP + exact rounding, or symbolic enumeration, matches it at equal wall-clock. |

C5 failing on easy tiers is expected and is not a refutation: classical SDP solves the multiplier
families in <0.1 s [measured, `compute-and-domains.md` §4].

## 3. Components and ownership

```
          ┌──────────────── ontology store (records, statuses, rules) ───────────────┐
          │                                                                          │
 problem ─▶ HMTT v2 ─▶ proposer/SLEB ─▶ action (rule + args) ─▶ RLS kernel ─▶ outcome ┤
              ▲          policy · energy · aux heads              │  Lean replay      │
              │                     ▲                             ▼                   │
              └── structured channel│◀──── typed diagnostics ◀── verdict + witness ───┘
                                    └──── training: expert iteration, InfoNCE, aux losses
```

| Unit | Path | Owns | Status |
|---|---|---|---|
| RLS kernel | `src/ananta/rls/{polynomial,statement,proof,checker}.py` | Exact verdicts for one domain. Trusted. | v2 done: 28 tests, 7,756/7,756 pilot replay [measured] |
| Lean replay | `src/ananta/rls/lean.py`, `formal/AnantaFormal` | Independent second check, axiom audit. | done: Lean accepted 503/503 kernel-proved requests and rejected 63/63 tampered statements [measured, one run] |
| Ontology store | `src/ananta/rls/ontology.py` | Records, statuses, rules, provenance, use policy. | done: records, statuses, policy, admission through both checkers, freeze, invalidation, removal views; 22 tests [measured]. Since 2026-12-27 also typed rules with the obligations and diagnostics they produce (`rules.py`), and a committed log of rules and lemmas (`standing.py`). `Relation` and `CheckerRun` are not built |
| Domain environments | `src/ananta/domains/{sos,lyapunov}.py` | Generators, action sets, splits. | to build |
| Baselines | `src/ananta/baselines/` | SDP + rounding, enumeration, symbolic filter. | prototypes in survey scratch [measured] |
| HMTT v2 | `src/ananta/hmtt/` | Lossless text ↔ ids, structured channel. | P0 lossless done: 47 tests [measured] |
| SLEB model | `src/ananta/sleb/` | Policy, energy, value and diagnostic heads. | to build |
| Search | `src/ananta/sleb/search.py` | Energy-ordered search under a checker budget. | to build |
| Learning loop | `src/ananta/sleb/loop.py` | Expert iteration, curriculum, library, sleep. | to build |
| Evaluation | `src/ananta/evaluation/` | Benchmarks, budget curves, statistics. | to build |

The kernel is the only trusted unit. Every other unit may be wrong without making Ananta unsound.

## 4. Domain protocol

A domain is a typed interface, so SOS, Lyapunov and later domains plug into the same loop.

```python
class Domain(Protocol):
    name: str
    def statement(self, record: dict) -> Statement: ...              # parse once at the boundary
    def actions(self, state: State, library: Library) -> list[Action]: ...  # rule preconditions hold
    def apply(self, state: State, action: Action) -> State: ...
    def check(self, statement: Statement, evidence: dict) -> Outcome: ...    # the kernel
    def replay(self, statement: Statement, evidence: dict) -> Outcome: ...   # independent checker
```

`Outcome` is a discriminated union, not a set of flags:

- `Proved(dependencies, strict)`
- `Refuted(counterexample)` — an exact rational point where the target is negative
- `Invalid(rule, path, diagnostic)` — the evidence is wrong; the statement's truth is unknown
- `Unknown(reason)` — resource limit, timeout, or out of scope
- `Malformed(field)`

Diagnostics come from a closed code set per rule (today: `proof.negative_weight`,
`proof.identity_mismatch` with residual, `proof.multiplier_not_strict`, ...). Each carries a
re-checkable witness, such as a residual polynomial or a counterexample point, and an `actionable`
flag. Exact counterexamples are the feedback that helped in the literature; error strings did not
beat resampling at equal tokens [verified, `ontology-neurosymbolic.md` §4].

## 5. Ontology

A typed, content-addressed record store, not OWL [inferred, `ontology-neurosymbolic.md` §6.5].

Records: `Statement`, `Rule` (executable precondition, generated obligations, scope, soundness
reference), `Action`, `Obligation`, `Evidence`, `CheckerRun`, `Diagnostic`, `Record`, `Relation`.
Ids are SHA-256 of canonical JSON, as `src/ananta/rls/statement.py` already does.

Statuses and what each may do:

| Status | Discharges obligations | Training label | Offered as action | Prior for search |
|---|---|---|---|---|
| AXIOM (pinned kernel rules) | yes | n/a | yes | yes |
| THEOREM (both checkers agree) | yes | positive | yes, as lemma | yes |
| REFUTED (checked counterexample) | no | negative | no | yes |
| CONJECTURE (model-proposed) | no | unlabelled | no | yes |
| OBSERVATION (numeric evidence only) | no | unlabelled | no | yes |
| HEURISTIC (unchecked rule of thumb) | no | no | no | yes |
| STALE (dependency changed) | no | no | no | no |

Admission rules:

- Model output never becomes an AXIOM. Autoformalized text never expands the axiom base; this was
  unsound in the SLEB paper [`sleb.md`].
- A lemma is admitted only after the kernel and Lean replay both accept it. A disagreement halts
  the loop and is logged as a finding.
- The library is append-only and frozen per learning round. Lemmas may cite only earlier lemmas;
  `proof.py` already enforces this. A lemma's usefulness is measured by removal, not by counts of
  retrieval.
- Relations without backing evidence are advisory and never discharge anything.

## 6. Reasoning loop (inference)

1. Parse the problem into a `Statement` and an HMTT v2 token stream with a structured channel.
2. Enumerate legal actions: rule applications whose preconditions hold, plus lemma instances from
   the frozen library.
3. The policy proposes actions; the energy head ranks them. The energy scores a candidate before it
   is checked and may condition only on diagnostics already received. An energy that needs the
   current verdict can never be cheaper than the checker and can be gamed [`sleb.md` §d].
4. Best-first or beam search, checking eagerly. Each check spends one unit of the checker budget.
5. A typed diagnostic feeds back into the next proposal as context: residual polynomial, failing
   node path, counterexample point.
6. Stop on PROVED or REFUTED, or when the value head's estimate of P(solve within remaining budget)
   falls below a threshold, which yields UNKNOWN with the best partial certificate.
7. Optional, after the discrete learner wins (Phase 4): continuous refinement of coefficients, then
   rational rounding, then an exact check. It must beat plain first-order descent on the exact
   residual, which needs no learned energy [verified, `energy-reasoning.md` §5]. Decoding from
   refined states needs a decoder trained on such states; one paper dropped from 95% to 56%
   without it [verified, ibid.].

## 7. Learning loop

Expert iteration on exact labels is the core. At matched budgets, GRPO beat it by +0.5 points with
a CI spanning 0 [verified, `self-learning.md` bottom line].

Round k:

1. **Search** on the current curriculum with the current model and a frozen library.
2. **Label** every checked node with its outcome. UNKNOWN is unlabelled.
3. **Train** from scratch or by weight averaging (decided by ablation):
   - policy: imitation on proved paths;
   - energy: multi-positive InfoNCE over sibling actions from one state, grouped by (problem, state,
     remaining budget), with hard negatives from the model's own lowest-energy checked failures.
     Pairwise logistic loss is the ablation. Removing the contrastive term broke EMS: 0/100 on
     3-SAT [verified, `energy-reasoning.md` §4];
   - value head: P(solve within b), calibrated, used only for stopping;
   - auxiliary heads: predict the diagnostic code and witness features of each checked action.
     This is the route by which verification refines representations (C3);
   - symmetry consistency: equal energy under variable permutations and scalings that preserve the
     statement.
4. **Curriculum.** Add near-frontier problems from exact residuals (p = certified part + r) and from
   hindsight relabelling of the sums a failed search built. Reject trivial combinations of solved
   targets: they are valid, larger, and teach nothing [`self-learning.md` §9.5].
5. **Library.** Mine candidate lemmas from proof-dependency reuse, admit them through both
   checkers, cap the library's size, and freeze it for the next round.
6. **Sleep phase** (ablated separately): library consolidation, retrain-from-init or averaging, and
   "dreaming" on self-generated problems kept only if they measurably improve held-out solve rate.

Monitors halt the loop on: checker disagreement, any canary (a known-false statement) reaching
PROVED, collapse of action diversity, or a curriculum drifting toward trivial sums.

## 8. HMTT v2

P0 is done: a lossless span pipeline, byte-level BPE, `decode(encode(s)) == s` as a property test,
47 tests passing [measured]. Remaining work, each gated on an experiment
[`tokenization.md` §8]:

- **Numbers:** single digits on input and output, plus digit-position-from-right embeddings.
  Right-to-left 3-digit chunks are the fallback arm. HMTT v1's whole-number tokens run against the
  evidence for from-scratch models [verified].
- **Merges** never cross a lexer atom. A one-pass partitioner with pandoc's dollar rule and a
  language-aware code lexer fixed `$5 and $10` being read as math, `//` always being a comment, and
  `**` being split (PR #6). A real LaTeX lexer is still to come (P1).
- **Structured channel:** per token, region, atom kind, bracket depth and digit position; per span,
  exact rationals `[num, den]` and the parsed RLS request. This is the defined HMTT ↔ RLS contract
  the papers lacked.
- **Vocabulary** 8k–32k, starting at 16k, not 256k.
- **TFS is retired.** Metrics: exact round trip (gate), per-domain bits per byte with bootstrap CIs,
  atom split rate, over-merge rate, boundary F1, digit alignment, and the rate of model outputs RLS
  can check.
- **Core thesis test (E3):** region routing vs a plain regex BPE at matched bytes and FLOPs. If
  routing does not win, drop it.

## 9. Domains and benchmark

The current pilot cannot become hard: every nonnegative ternary quartic is SOS (Hilbert), so
symbolic filters win by construction [`compute-and-domains.md` §1]. The benchmark, "RLS-Hard"
[`formal-verification.md` §7]:

| Tier | Content | Exercises |
|---|---|---|
| A | Nonnegative non-SOS forms needing a multiplier: Motzkin, Choi–Lam, Robinson and linear images | `cancel` |
| B | Compositional variants (Ineq-Comp-style) | lemma reuse |
| C | Held-out generator families and knob ranges | generalization |
| D | Exactness traps: near-boundary f + εg, rational weights, real zeros needing facial reduction | rounding |
| E | False statements with counterexamples; deliberately broken proof trees | REFUTED / INVALID |

Splits hold out whole families, knob ranges and multiplier degrees. Python and Lean must agree on
100% of items.

**Kernel change, done 2026-12-22 [measured]:** an exact LDLᵀ certificate from a rounded 21×21 Gram
matrix has 277-bit entries (287 in the regenerated test fixture), beyond `MAX_INPUT_BITS = 256`, so RLS returns UNKNOWN. Gram-matrix
evidence with an exact rational PSD check now removes this wall: the same 21×21 certificate is
PROVED as `gram` evidence in about 12 ms, and Lean replays it in about 64 s.

Second domain: polynomial Lyapunov certificates, as two SOS obligations sharing V. Globally stable
fields with no polynomial V serve as must-stay-UNKNOWN controls. Some benchmark data are
CC BY-NC 4.0 [verified].

## 10. Baselines and evaluation

Baselines, all run by us at matched wall-clock:

- SDP (cvxpy + Clarabel) with Peyrl–Parrilo exact rounding: <0.1 s on ×Motzkin-type targets;
  2–18 s on 55–84-monomial dense bases [measured, 1–3 runs each].
- Sparsity-exploiting SDP (TSSOS-style).
- Symbolic enumeration and filters (the pilot's winners).
- Expert iteration + exact output filter (the C1 control).

Reporting: solve rate vs checker-call budget out to 1024, ≥3 seeds, paired bootstrap, curves rather
than points. Rankings flipped between half and full budget in the literature, and re-evaluating
one checkpoint disagreed on 303 of 2,000 problems [verified, `self-learning.md`]. Never select arms
on a cheap proxy.

## 11. Compute plan

Measured on this M4 under load, so treat these as lower bounds [measured, `compute-and-domains.md`
§3]:

| Params | MPS fp32 tok/s | Memory |
|---|---|---|
| 1M | 130k | small |
| 11M | 19.9k | small |
| 50M | 3.4k | — |
| 114M | 1.73k (2.04k bf16) | 6.8 GiB (5.3 bf16) |

- Half precision is not faster per FLOP (~2.4 TFLOP/s either way). Use fp32. Keep exact rationals
  out of autograd.
- PyTorch MPS over MLX: MLX is 10–30% faster at ≤50M but slower at 114M.
- Routine models ≤30M parameters; ≤100–150M at most.
- RLS checks run in a CPU process pool. v1 checked ~7.4k certificates/s single-threaded on
  pilot-size quartics [measured]; time it again on RLS-Hard before scaling data.
- Rent GPUs for runs over 1B tokens, models over 50M, or sweeps beyond about a week of M4 time.

## 12. Roadmap and decision gates

| Phase | Deliverable | Gate to proceed |
|---|---|---|
| 0 (done) | RLS v2 proof trees, Lean toolchain, HMTT lossless, literature | 28 + 47 tests; pilot replay exact |
| 1 | Lean replay; Gram/PSD evidence in the kernel; ontology store | Python and Lean agree on 100% of the replay sets and of 50+ tampered controls |
| 2 | RLS-Hard generators, splits, classical baselines | Baseline curves computed; the tiers where baselines fail are identified. If none exist at M4 scale, rework the benchmark before any learning |
| 3 | SLEB v0: ≤30M transformer, policy + energy + value + aux heads; expert iteration | Beats expert iteration + filter and the symbolic baseline on some held-out tier at matched compute, 3 seeds |
| 4 | C1–C3 experiment (8 arms: F0, F1, R1, T1, T2, T2+R, C-wrong, C-shuffle) | Pre-registered decision rules in §2 |
| 5 | Library and sleep phase; C4 by removal | Per-lemma removal effect with CIs |
| 6 | Lyapunov domain; continuous refinement | Transfer without domain-specific changes to the loop |
| 7 (Track B, gated) | Pretrained LM as proposer through the same `Domain` interface | Only if Tracks 3–6 show the mechanism and the lead chooses to spend the compute |

Track A (from-scratch small models on the M4) is the default. It keeps credit attributable: no
existing LLM supplies proposals, labels or verdicts, as the project lead set in earlier sessions.

## 13. Risks

| Risk | Guard |
|---|---|
| Kernel bug admits a false proof | Lean replay with axiom audit; canaries; `native_decide` forbidden; Lean statements generated by code sharing nothing with the Python encoder |
| Lean replay shares the kernel's mistake | Separate encoder; `lake check` (comparator) for statement/axiom matching |
| Benchmark too easy at M4 scale | Phase 2 gate; tiers D and A exist to stay hard |
| Reasoning shortcuts: constraints met, concepts wrong | C2 and C3 controls; ablation and held-out transfer instead of probe accuracy |
| Curriculum collapse to trivial sums | Novelty filter; monitors halt the loop |
| UNKNOWN counted as false | Outcome union makes it unrepresentable as a negative label |
| Library adds cost but no value | Removal ablations; library size cap; mining cost charged to the budget |
| Measurements confounded by machine load | Benchmarks rerun on an idle machine, with run counts and spread |
| Paper numbers reused as results | All four papers' results are treated as hypothetical; none are cited as evidence |

## 14. Decisions (made 2026-12-22 by the project lead)

1. **Proposer:** Track A only. Small models trained from scratch on the M4. No pretrained LM for now.
2. **Compute:** rent GPUs once models exceed 50M parameters. Until then everything runs locally.
3. **Papers:** review all four end to end, verify each error against current literature, and
   propose fixes. Errata live in `docs/research/errata/`; the planner is `directions.md`.
