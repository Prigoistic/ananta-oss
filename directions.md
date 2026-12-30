# Ananta directions

The planner. It says what is fixed in the papers, what we are testing beyond them, and where each
piece stands today. Update it whenever an experiment starts, finishes or changes its decision.

Last updated: 2026-12-30 (the [lemma matching plan](docs/design/2026-12-28-lemma-matching-plan.md) has run and stopped by its own rule: asked for one match alone, both arms get all 145 items of two trained lemmas right and at most 17 of 144 with a new lemma, where 87 were needed ([result](experiments/matching/README.md)). They remember those two lemmas and hardly read any. The plan after it, a [harder benchmark, then a model that only chooses what to try](docs/design/2026-12-28-choice-plan.md), has also stopped by its own rule: three rounds found no such benchmark, and no model was trained. Both follow the [redesign](docs/design/2026-12-27-phase3-redesign.md), whose arm T solved 0 of 145 and 0 of 144. PRs #11, #12, #20 and #23 to #30 were merged on 2026-12-29). Design: [end-to-end design](docs/design/2026-12-22-ananta-end-to-end-design.md).
Journal of record: [ANANTA_RESEARCH.md](ANANTA_RESEARCH.md). Tags: **[measured]** run in this
repo, **[verified]** checked against a primary source, **[planned]** not started.

## Standing decisions

| Decision | Date | Effect |
|---|---|---|
| Small models trained from scratch on the M4 Mac; no pretrained LM proposer | 2026-12-22 | Credit for any gain belongs to the loop, not to an existing LLM |
| Rent GPUs only once models exceed 50M parameters | 2026-12-22 | Local runs stay ≤50M; flag any plan that crosses it |
| No conference target; work in parallel tracks | 2026-12 | Quality gates, not deadlines, decide progress |
| No existing LLM supplies proposals, labels or verdicts in experiments | 2026-12 | Exact checkers are the only source of labels |

## 1. Current account

| Component | State | Evidence | Branch / PR |
|---|---|---|---|
| HMTT lossless pipeline (`src/ananta/hmtt/`) | P0 done | 47 tests; `decode(encode(s)) == s` on 300 generated cases [measured] | `fix/hmtt-lossless`, PR #3 |
| RLS v2 kernel (`src/ananta/rls/`) | Done | 43 tests on Python 3.11, standard library only; pilot replay 7,756/7,756 [measured] | `feat/rls-exact-kernel`, PR #5 |
| Lean replay (`src/ananta/rls/lean.py`) | Done; statements independent of the kernel (PR #8) | Lean accepted 546/546 kernel-proved requests (4 examples, 250 random trees, 250 pilot witnesses, 42 Gram certificates) and both checkers rejected 106/106 tampered statements, allowed axioms only; Python 3.11, standard library only, 70 tests in 624 s [measured, one run]. Reports a missing Mathlib build instead of starting a download. With PR #8, statements and lemma names come from a standard-library-only module. Lean rejects every proof that two injected kernel bugs PROVE (the old replay accepted 3 of 4) and all 128 tampers in 6 classes [measured] | `feat/rls-exact-kernel`, PR #5; `fix/lean-statement-independence`, PR #8 |
| Ontology record store (`src/ananta/rls/ontology.py`) | Done; log anchored (PR #10) | 22 tests incl. a real Lean admission; 9/9 mutants caught [measured]. PR #10: a chained log rejects moved, dropped and inserted lines, `anchor=` catches truncation and rewrites, and a THEOREM/REFUTED conflict raises `Contradiction`; 28 tests, 9/9 mutants caught [measured]. Redesign R1: typed rules set axis and face obligations; on the 208 S0 certificates of A.affine and A.proj every slice is `met`, and of the wrong slices planted in them over 94% are `dead`, the rest `open`, none `met` [measured]. The six standing lemmas are in a committed log that the kernel and Lean admitted, and SLEB's scoring library is read from it | `feat/rls-exact-kernel`, PR #5; `feat/ontology-anchor`, PR #10; `feat/rls-rules`, PR #25 |
| Gram/PSD evidence in the kernel | Done | 15 tests incl. 300 random PSD and 300 indefinite matrices with re-checked witnesses; the 21×21 SDP certificate (287-bit LDLᵀ squares, UNKNOWN as flat `sos`) is PROVED as `gram` in ~12 ms and replays in Lean in ~64 s [measured] | `feat/rls-exact-kernel`, PR #5 |
| RLS-Hard benchmark + classical baselines | Phase 2 measured | 13 families in tiers A–E, 3 seeds; four classical baselines together solve A 0.12, B 0.06, C 0.44, D 0.60, E 1.00 at a 20 s cap; 0 wrong verdicts in 1,536 attempts; all 312 items' ground truth re-checked by the kernel [measured]. The lemma-aware B2 (PR #9) solves A.affine and B.product 24/24 with the training lemmas, and C.robinson_affine 24/24 only with Robinson's; all six baselines fail B.sum (2/24), B.substitution (1/24) and projective images at heights 2–3 (A.proj 0/12, C.robinson_proj 0/14) [measured]. **B5, an enumeration by slices, solves all of these, 24/24 per family in under 0.1 s an item**; all eight baselines together leave only D.rational_weights (0.29) and D.real_zeros (0.50) open, with 0 wrong verdicts in B5's 768 attempts [measured, 2026-12-27, [record](experiments/rls_hard/slice_baseline/README.md)]. Not yet replayed in Lean (B3) | `feat/rls-hard-benchmark`, PR #7 (stacked on #5); `feat/lemma-baseline`, PR #9; `feat/slice-baseline`, PR #24 |
| Paper errata (`docs/research/errata/`) | Done, all four papers | See §2 | `docs/research-design`, PR #4 |
| SLEB model, search, learning loop | Phase 3 approved 2026-12-22. S0 done and independently reviewed (PR #12): action language, library and tokens (`src/ananta/sleb/`); **S1 failed its stop rule on 2026-12-24 (PR #20): the design's representation and model are to be rethought**. **The redesign failed G1 and G2 on 2026-12-28, and the lemma matching plan failed M2 and M3 the same day** | Lemma matching: 145 of 145 first slices on two trained lemmas, at most 17 of 144 with a new one [measured, one seed, [record](experiments/matching/README.md)]. Redesign: 0 of 145 on known lemmas and 0 of 144 on new ones at budget 8, with or without the obligation shown; the lemma does not depend on the goal, and fresh training items of the scored kind are not solved either [measured, one seed, [record](experiments/sleb_v1/README.md)]. S1: after 75M tokens of imitation, 6 of 145 gate items solved at budget 64 (4.1%, interval 1.9–8.7%) against more than 10% required; a fixed list of guesses solves 4. The policy picks the lemma at chance and barely reads the maps' offsets [measured, one seed, [record](experiments/sleb_v0/README.md)]. S0: 728/728 generator certificates round-trip through actions and tokens to kernel proofs; two independent reviews' eight defects are fixed: a closing step stands only when the kernel proves the whole path, and each action has one spelling; first states ≤ 1,839 of 2,048 tokens; 20 of 80 A.proj training items repeat an evaluation item [measured]. [Phase 3 design](docs/design/2026-12-22-phase3-sleb-v0-design.md): a ≈14M model with policy, energy, value and auxiliary heads; EI+filter control at matched inference tokens; gate on C.robinson_proj (heights 2–3) or B.sum (4 variables) | `feat/sleb-s0`, PR #12; `feat/sleb-s1`, PR #20 |
| HMTT lexing fixes (`$5 and $10`, language-aware comments, multi-char operators) | Done | 121 tests on Python 3.11 in the CI job's setup; 72 fail on the old code; 0 differences against reference implementations over 200,000 random inputs; code lexing 9.5 s → 0.19 s on 1.34 MB [measured] | `fix/hmtt-lexing`, PR #6 (stacked on #3) |
| HMTT v2 (digits, 16k vocab, structured channel) | Not started | — | — |
| Lyapunov domain | Not started | — | — |

## 2. Paper fixes

Each errata file lists every error in paper order with the quoted original, an independent check,
the current literature, paste-ready corrected text and a severity, then the claims to withdraw, the
claims reframed as hypotheses, and what the paper can honestly claim today with a replacement
abstract.

| Paper | Entries | Critical | Headline problems | Errata |
|---|---|---|---|---|
| SLEB | 56 | 18 invalidate a claim | §6.3 gradient wrong (correct: E_p[∇E] − Cov_p(E, ∇E), checked to 1.3e-10); objective unbounded below; partition function diverges over an infinite language; verifier term has zero gradient, and the learnable penalty can be driven to −45.67, so "immune to reward hacking" is false; Appendix B negatives are the lowest-energy points; PDE sign (blows up to 3.6e+43); §7 numbers and "46/50" withdrawn | [sleb](docs/research/errata/sleb.md) |
| HMTT | 55 | 9 | Eq. (1) false for any lossless tokenizer; Table 1 doesn't match the named tokenizers' real output; GPT-4o uses o200k, The Pile is 825 GiB, HumanEval has no training split; Table 3 values impossible from single runs; TFS correlation rests on one point; 28 of 44 references need changes | [hmtt](docs/research/errata/hmtt.md) |
| RLS | 41 + bibliography | 5 | Novelty overstated (verifier reward + lemma library already combined by Polu 2022, LEGO-Prover, STP, Seed-Prover); no formal language or schema; "perfect reward" and "incorruptible" contradict §6.3; autoformalized axioms admitted on a consistency check; 30 of 34 references defective | [rls](docs/research/errata/rls.md) |
| Overview | 59 | 7 | All results simulated; GPT-4 baselines misreported (GSM8K 92.0% not 70%; MATH 42.5% not 28%); MATH and DeepMind Mathematics conflated; "1053 problems" matches neither; repo leaks test splits into training data | [overview](docs/research/errata/ananta-overview.md) |

Common fix for every bibliography: regenerate each entry from arXiv or Crossref BibTeX.

## 3. What we are testing beyond the papers

Each line is a claim with the result that would refute it. All comparisons run at matched total
compute, on held-out families, with ≥3 seeds and curves over checker budgets 1…1024.

| ID | Direction | Refuted if | Status |
|---|---|---|---|
| C1 | Typed diagnostics + rule-scoped actions + status-aware labels beat expert iteration with an exact output filter | CI on the difference includes 0 at every budget | [planned] Phase 4 |
| C2 | The gain comes from the diagnostics' content | Wrong or shuffled diagnostics keep the gain | [planned] Phase 4 |
| C3 | Verification refines representations, not only inference-time repair | Inference-only repair matches, or ablating the probe subspace changes nothing | [planned] Phase 4 |
| C4 | A checked, recursive lemma library helps on held-out families | Per-lemma removal at matched budget changes nothing | [planned] Phase 5 |
| C5 | Learned search beats SDP + exact rounding on the hard tier | Classical baselines match it at equal wall-clock | **Withdrawn on 2026-12-30** for polynomial certificates. Enumeration by slices solves RLS-Hard tiers A–C, and three rounds of the [choice plan](docs/design/2026-12-28-choice-plan.md#10-outcome-of-h1) found no harder kind of goal that classical solvers leave open and a lemma choice can prove [measured] |
| D1 | Energy trained by multi-positive InfoNCE on checked siblings, scoring before verification; UNKNOWN never a negative | Pairwise logistic or no energy does as well | [planned] Phase 3 |
| D2 | Continuous refinement → rational rounding → exact check | Plain descent on the exact residual does as well | [planned] Phase 6 |
| D3 | Residual and hindsight curriculum keeps expert iteration from plateauing | Solve rate flat after round 2 | [planned] Phase 3 |
| D4 | Sleep phase (consolidation, retrain or averaging, dreaming) | Ablation shows no held-out gain | [planned] Phase 5 |
| H1 | Single-digit numbers + digit-position embeddings beat whole-number tokens | Bits per byte and task accuracy no better | [planned] HMTT E1 |
| H2 | Region routing beats plain regex BPE (HMTT's core thesis) | No win at matched bytes and FLOPs | [planned] HMTT E3 |
| H3 | 8k–32k vocabulary is enough for a ≤30M model | Larger vocab wins on bits per byte | [planned] HMTT E2 |
| K1 | Gram evidence with an exact PSD check removes the 256-bit wall | 21×21 certificates still return UNKNOWN | Done: PROVED in ~12 ms [measured] |
| K2 | Lean statements generated by code that shares nothing with the Python kernel (independent second check) | A kernel encoding bug passes both checkers | Done, PR #8: under two injected kernel bugs Lean rejects all 4 buggy proofs; the old replay accepted 3 [measured] |
| K3 | Tamper controls cover statement drift beyond one coefficient: dropped terms, swapped variables, changed degree, flipped inequality | A tamper class passes Lean | Done, PR #8: 128/128 tampers in 6 classes rejected inside Lean, 23/23 honest accepted [measured] |
| K4 | Ontology log anchored outside the file; THEOREM/REFUTED conflicts raise an alarm | A truncated or reordered log loads silently | Done, PR #10: truncated, reordered and inserted lines raise `Tampered`, and both THEOREM/REFUTED directions raise `Contradiction` [measured]. The standing log is opened at an anchor committed in the code (`rls/standing.py`) |
| B1 | RLS-Hard has tiers where classical baselines fail at M4 budgets | Baselines solve every tier quickly | Measured, PR #7: fail on A and C.robinson images, B compositions and D traps; too easy on E, near-boundary and planted sparse [measured]. Lemma-free baselines only (B2) |
| B2 | A lemma-aware classical baseline (factor the leading form, recover the substitution, prove the base form by SDP, apply the lemma) solves A.affine, B.product and C.robinson_affine | It fails on those families | Held, PR #9: A.affine 24/24 and B.product 24/24 citing only the training lemmas; C.robinson_affine 24/24 only with Robinson's lemma, 0/24 without; every attempt under 54 ms [measured] |
| B3 | Python and Lean agree on every RLS-Hard item | Any item where they disagree | Held on 2026-12-29: Lean accepts all 525 distinct requests that the kernel proved and none of the 24 broken ones. Three of those are past the limits of both [measured, [record](experiments/rls_hard/lean_replay.json)] |
| B5 | A classical solver that recovers lemma maps solves the families Phase 3 targets | It fails on them | Held, 2026-12-27, as the registered baselines `slices` and `slices_all` (redesign R0): 96/96 items of four families citing only the training lemmas, and 144/144 of six with Robinson's; 0 wrong verdicts in 768 attempts [measured, [record](experiments/rls_hard/slice_baseline/README.md)] |
| B4 | Harder variants keep classical baselines failing: refutations needing high-height rational points, near-boundary images, rational-weight planted items, a multiplier-degree holdout | The new variants fall like the old | Eight kinds of lemma goals probed on 2026-12-28: none holds up as hard. The baselines `columns`, `below`, `descent`, `plane` and `outliers` prove all 120 goals of up to 256 terms between them [measured, [record](experiments/rls_hard/choice_probe.json)]. **Failed on 2026-12-30:** three more rounds fell as well, 104 of 104, 128 of 128 and 61 of 72 goals, mostly to an SDP that finds a multiplier [measured, [write-up](experiments/rls_hard/README.md)] |
| L1 | Lyapunov certificates reuse the same loop unchanged | Domain-specific changes are needed | [planned] Phase 6 |

## 4. Next gates

1. **Phase 1:** Gram evidence and the ontology store pass their tests, and Python/Lean agreement
   stays at 100%.
2. **Phase 2:** baseline curves show where classical methods fail. If they fail nowhere at M4
   scale, rework the benchmark before any learning starts. **Passed provisionally (PR #7):** the
   baselines fail on the rational-weight and real-zero traps, where rounding is the obstacle, and
   on projective images at heights ≥ 2, which the factorization test does not cover.
   B2 (PR #9) solves A.affine, B.product and, given Robinson's lemma, C.robinson_affine, so
   those are hard only for lemma-free solvers. **Reopened on 2026-12-27:** B.sum, B.substitution and
   projective images at heights 2–3 looked hard to all six baselines, but enumeration by slices,
   now the registered baseline B5, solves them. No lemma family is known to be hard, so C5 needs a
   harder benchmark.
3. **Phase 3:** the first SLEB model (≤30M) beats both baselines on some held-out tier, with 3
   seeds. **Stopped at S1 (PR #20).** Before any search work, design §4–§5 need a new answer to
   what S1 showed: the policy does not match the goal to a lemma, and writes the maps without
   working them out. Open question: representation, action format or amount of training. The
   [redesign](docs/design/2026-12-27-phase3-redesign.md) answers with small checked steps, each
   driven by an obligation from the ontology, lemmas read from the store, and three rules read at
   checker budget 8. It drops the comparison with classical baselines. **Approved by the
   lead on 2026-12-27.** Order: R0 baseline, R1 rules and store (both train nothing), R2 steps,
   data and search, R3 the runs. **Stopped at R3 on 2026-12-28:** T solved nothing, so G1 and G2
   fail. Two action formats have now failed to match a goal to a lemma. **Then, approved
   on 2026-12-28:** the [lemma matching plan](docs/design/2026-12-28-lemma-matching-plan.md).
   On one axis of the goal the right lemma is the only one that fits on 135 of K's 145 items and on
   all of the new-lemma items [measured, [record](experiments/sleb_v1/axis_probe.json)], and T saw
   only 39,168 items. So the plan asks for that one match alone, about a million times, before any
   search is rebuilt. **Stopped the same day:** both arms get 145 of 145 items on the two trained
   lemmas and at most 17 of 144 with a new one ([result](experiments/matching/README.md)). On fresh
   items of their own training stream they write a right slice for about 10% of synthetic lemmas.
   **Then, approved on 2026-12-29:** the
   [choice plan](docs/design/2026-12-28-choice-plan.md) leaves the maps to the ontology's rule. It
   first looks for a benchmark where choosing what to try is the hard part (H0, H1; nothing trains),
   in at most three rounds, and stops if there is none. **Stopped on 2026-12-30:** all three
   rounds fell ([outcome](docs/design/2026-12-28-choice-plan.md#10-outcome-of-h1)). C1 to C3 stay
   open. They need a model that can take a step, so simpler skills come first.

## 5. Branches and pull requests

Conventional Commits for every commit and PR title. One topic branch per logical change, cut from
`origin/master`, each in its own worktree under `../ananta-worktrees/`. PRs merge only after the
lead approves. A merged branch is deleted at once, with its worktree and its remote copy.

On 2026-12-29 the stack was merged into `master` in its order, one merge commit each, after every
suite passed on its tip: #11, #12, #20, #23, #24, #25, #26, #27, #28, #29, #30. After each merge
`master` held exactly the files that were tested. The table lists what each one brought.

On 2026-12-22 the eight stacked PRs were merged into one branch in their recorded order
(#3, #6, #5, #8, #10, #7, #9, #4), one merge commit each, and the repository restructure was built
on top. That branch is PR #11. PRs #3–#10 are closed as superseded, and every commit they held is
in the history of #11.

| PR | Branch, deleted | Contents |
|---|---|---|
| #35 | `feat/attack-baselines` | Choice plan H0: the five attacks as registered baselines |
| #34 | `chore/apache-license` | The Apache-2.0 license |
| #33 | `feat/lean-replay-records` | Lean replay of every recorded RLS-Hard answer |
| #32 | `docs/choice-plan` | The choice plan, approved, with the probe it rests on |
| #31 | `fix/review-leftovers` | Small faults left over from the reviews |
| #30 | `feat/lemma-matching-runs` | Lemma matching L1: the runs of seed 0, their verdict and whether the arms read a lemma |
| #29 | `feat/lemma-matching` | Lemma matching L0: the question, its stream, its scoring, the runner and the verdict |
| #28 | `docs/lemma-matching-plan` | The lemma matching plan for approval, with the axis probe it rests on |
| #27 | `feat/sleb-v1-runs` | Redesign R3: the runs of seed 0, their verdict and what the arms read |
| #26 | `feat/sleb-steps` | Redesign R2: small steps with obligations, their search, the stream of arms T, H and F, frozen sets K and N, the runner and the verdict on G1 to G3 |
| #25 | `feat/rls-rules` | Redesign R1: typed rules, obligations and diagnostics; rules in the store; the committed lemma log, read by SLEB's scoring |
| #24 | `feat/slice-baseline` | Redesign R0: enumeration by slices as the registered baselines `slices` and `slices_all`, run on every RLS-Hard family but the kernel's own controls |
| #23 | `docs/phase3-redesign` | Phase 3 redesign for approval, with the slice probe it rests on |
| #20 | `feat/sleb-s1` | Phase 3 S1: training stream, blind control, search, model, training loop, the registered run and its result |
| #12 | `feat/sleb-s0` | Phase 3 S0: action language, library, tokens, certificate paths and the S0 run |
| #11 | `refactor/repo-structure` | PRs #3–#10; one installable `ananta` package; tests per package; one CI workflow plus Lean replay; README and reference docs rewritten; LoRA pipeline and HMTT v1 material archived |
