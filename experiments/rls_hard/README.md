# RLS-Hard Phase 2: classical baselines

Phase 2 asks where classical methods fail on RLS-Hard at M4 scale. Four baselines
(`src/ananta/baselines`) ran on the 13 generator families in `src/ananta/domains/sos.py`, and the RLS kernel
judged every answer.

## Reproduce

Python 3.12 with the pinned solver stack: `pip install -e '.[baselines]'`. The runs name their four
baselines, because `run` defaults to every registered baseline, which now includes B2's `lemma`
and `lemma_all`, B5's `slices` and `slices_all`, and the choice probe's `columns`, `below`,
`descent`, `plane` and `outliers`.

```bash
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 0 --per-family 8 --cap 20 \
    --repeat-timing 1 --baselines sdp_full sdp_newton enumerate refute \
    --out experiments/rls_hard/runs/seed0
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 1 --per-family 8 --cap 20 \
    --baselines sdp_full sdp_newton enumerate refute --out experiments/rls_hard/runs/seed1
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 2 --per-family 8 --cap 20 \
    --baselines sdp_full sdp_newton enumerate refute --out experiments/rls_hard/runs/seed2
python -m ananta.evaluation.sos_bench report --cap 20 --out experiments/rls_hard \
    experiments/rls_hard/runs/seed0 experiments/rls_hard/runs/seed1 experiments/rls_hard/runs/seed2
```

`run` also writes `items_seed*.jsonl`. Those files are not committed: the generator rebuilds
them byte for byte, and the item ids in `runs/seed*/splits_seed*.json` hash their content.
The committed manifests name their generator `src.domains.sos`, its module path when they were
written; runs made since the 22 December 2026 restructure write `ananta.domains.sos`. For seeds
0–2 that name is the only difference, and the items are byte-identical.

## Results

Portfolio solve rate (solved by any baseline), mean [min–max] over seeds 0–2:

| Tier | Items per seed | 0.1 s | 1 s | 10 s |
|---|---|---|---|---|
| A: images of the Motzkin and Choi–Lam forms | 16 | 0.12 | 0.12 | 0.12 |
| B: sums, products and substitutions of A | 24 | 0.04 [0–0.08] | 0.04 [0–0.08] | 0.06 [0–0.08] |
| C: held-out families | 24 | 0.26 [0.25–0.29] | 0.44 [0.42–0.46] | 0.44 [0.42–0.46] |
| D: exactness traps | 24 | 0.58 [0.50–0.67] | 0.60 [0.54–0.67] | 0.60 [0.54–0.67] |
| E: false statements | 8 | 1.00 | 1.00 | 1.00 |

By family at the 20 s cap, 24 items each:

| Family | Solved | Note |
|---|---|---|
| A.proj | 0.25 | the untransformed forms only; 0/18 at heights 1–3 |
| A.affine | 0 | |
| B.sum, B.product, B.substitution | 0.04, 0.08, 0.04 | |
| C.robinson_proj | 0.33 | 0/14 at heights 2–3 |
| C.robinson_affine | 0 | |
| C.planted_sparse | 1.00 | |
| D.near_boundary | 1.00 | including ε = ε*/2, through the (1 + \|x\|²) multiplier |
| D.rational_weights | 0.29 | 0/12 with 3 variables |
| D.real_zeros | 0.50 | |
| E.false_shift | 1.00 | including shifts of 10⁻⁵ |

How to read these numbers:

- **Soundness.** No wrong verdicts in 1,536 attempts: 1,152, plus a timing repeat of seed 0.
  The kernel reproduces the recorded result for all 312 items, and rejects all 24 broken proof
  trees with the recorded rule.
- **What counts as a solve.** The kernel accepts the answer and the solver finished within the
  budget; the final kernel check is not timed. Curves come from one run at a 20 s cap. The
  baselines use the time left only as a stop, so a smaller budget follows the same path.
- **Time.** No solve took longer than 1.7 s, but 148 attempts were killed at the cap. 54 of the
  179 unsolved items had a baseline cut off, so more time could still solve some of them.
- **Load.** The M4 was shared with other jobs, at load average 10–25 during the runs, so treat
  times as upper bounds. Per item, repeated runs differ by a median factor of 1.5 to 2.2.
- **Why `sdp_newton` failed on true items.**
  - No SOS under the multiplier menu (numerical): 60, all on tiers A–C.
  - A boundary Gram matrix that rounds to a non-PSD matrix: 82, including all 29 of its tier D
    failures.
  - Killed at the cap: 25.
  - Out of budget: 13.

## Gate answer

The four baselines fail on:
- affine and projective images (A, C.robinson_*);
- compositions (B);
- the rational-weight and real-zero traps (D).

The benchmark is too easy on:
- false statements (E);
- near-boundary items;
- planted sparse SOS;
- the untransformed base forms.

Two caveats limit this answer.

**1. No baseline uses lemmas.** Every A, B and C.robinson item applies a base-form lemma with a
substitution, and the kernel checks that in one `lemma` step.

The top-degree form of every A.affine, B.product and C.robinson_affine item factors over Q into
the substitution's own linear forms. That held for 72 of 72 items, at most 14 ms each
(`lemma_factor_probe.py`).

A classical solver could therefore factor, recover the substitution, and prove the base form by
SDP, which these baselines already do for the untransformed forms. B2 built that solver and the
prediction held [measured, [`lemma_baseline/README.md`](lemma_baseline/README.md)]:
- Citing only the training lemmas, it solves A.affine and B.product, 24/24 each.
- With the Robinson lemma added, it also solves C.robinson_affine, 24/24.
- Every attempt ended within 54 ms.

So A.affine, B.product and C.robinson_affine are hard only for lemma-free solvers. Over all six
baselines at the cap, these stayed unsolved: B.sum 2/24, B.substitution 1/24, and projective images at
heights 2–3 (A.proj 0/12, C.robinson_proj 0/14).

**Corrected on 2026-12-27: those are not hard either** [measured,
[`slice_baseline/README.md`](slice_baseline/README.md)]. With all variables but one set to zero, a
goal and its lemma application still agree, so small integer maps can be enumerated one variable at
a time. B5 does that, told nothing about the family, and the kernel proves every answer:
- Citing only the training lemmas, it solves A.proj, A.affine, B.sum and B.substitution, 24/24 each.
- With the Robinson lemma added, it also solves C.robinson_proj and C.robinson_affine, 24/24 each.
- In 768 attempts there was no wrong verdict, and no solve took longer than 58 ms.

Over all eight baselines at the cap, only the D.rational_weights (0.29) and D.real_zeros (0.50)
traps stay open. No family of tiers A to C is now known to separate a learner from classical search
with the same lemmas.

**2. Not yet replayed in Lean.** The design requires Python and Lean to agree on every item, and
no item has been replayed. The splits also do not yet hold out multiplier degrees.

**A.affine with 3 or more variables is out of reach of the multiplier menu [proved].**
1. Let g(x) = D(Tx + c), where T has rank 2, so Tz = 0 for some z ≠ 0.
2. Suppose (1 + |x|²)^k g = Σ sᵢ². Replace x by x + tz. The t^{2k} coefficient is |z|^{2k} g(x) on
   the left and a sum of squares on the right, so g is SOS.
3. Then D(y) = g(R(y − c)) is SOS too, for any right inverse R of T.
4. But the dehomogenized Motzkin and Choi–Lam polynomials are not SOS, a contradiction.

This covers 18 of the 24 A.affine items. The 6 two-variable items fail for a reason not yet shown.

## Probes

**`multiplier_probe.py` → `multiplier_probe.json`.** Numerical margins only. Seed 0, 6 items
per family, the 21 with at most 3 variables.
- A general degree-2 SOS multiplier leaves every margin ≤ 0, from −5·10⁻¹⁰ to −4·10⁻⁴, so no
  interior Gram matrix exists.
- Facial reduction at rational zeros found by local minimization:
  - gives +0.75 on the untransformed Motzkin and Choi–Lam items;
  - gives a margin ≤ 0, or a solver error, on every image and on untransformed Robinson.
- It ran before a generator fix to D.real_zeros. Its families were not affected: the current
  generator rebuilds the same 21 items.

**`lemma_factor_probe.py` → `lemma_factor_probe.json`.** The factorization test of caveat 1, on
seeds 0–2.

**`slice_probe.py` → `slice_probe.json`.** What checked slices leave for a policy to learn, on the
145 S1 gate items. Its solves come from B5's `slices_all`.
- A policy that never reads the goal solves at most 69 at 64 checks, and at most 2 at 8.
- One that reads each slice perfectly solves 143 at 8.

**`choice_probe.py` → `choice_probe.json`.** Are there lemma goals that classical search cannot do?
Each goal is one or more lemma images, some times an unknown factor, plus one or three squares, so
that nothing matches exactly. Every solve is an exact proof. None of the eight kinds holds up as hard.
- The five attacks are the registered baselines `columns` (`table` in the record), `below`,
  `descent`, `plane` and `outliers`. Between them they prove all 120 goals of up to 256 terms, the
  kernel's limit, within 20 seconds each. The eight earlier baselines prove none of the 72 goals
  they were given.
- Whole-number maps fall to `columns` and `below`, and fraction maps to `below`. A factor falls to
  `columns` or `plane`, and three extra squares to `outliers`.
- No baseline takes the 24 6-variable goals, which are larger. The probe solves all of them with
  `below`'s images and an exact identity, and the kernel checks what the images leave.
- An earlier version of the attacks proved 21 of the 24 6-variable goals, 4 of 12 with 27 fractions
  and 8 of 12 with three squares. The plan quotes that run.
- The attacks share their limits with the generators, so a goal with other constants can escape them
  ([more](attack_baseline/README.md)).
- The [choice plan](../../docs/design/2026-12-28-choice-plan.md) rests on this.

**`dense_squares.py`, `dense_look.py` → `dense_look.json`.** Try 1 of the choice plan: is a lemma
image under dense squares a hard goal, if their size stops short of making it a sum of squares? 13
settings, from close to that point to far from it, with 8 tuning goals each. An exact functional
proves that no goal is a sum of squares, and every solve is an exact proof. No setting holds up.
- No lemma is needed. One SDP proves that a quadratic times the goal is a sum of squares. It finds
  the quadratic itself on 102 of the 104 goals. 1 + |x|² does it for the other 2, and for 95 in all.
- Such a quadratic exists for every goal of this kind: 1 + a² + b² makes both training lemmas sums of
  squares. Bare images have zeros, so the multiplier probe found no margin for one. The dense squares
  lift the goal off its zeros.
- Told the lemma and the maps, the solver proves all 104, in 2.4 seconds at most.
- The list that the ontology's rule makes holds a choice that works on 8 goals, all with whole-number
  maps and no factor. On the other 96 it has up to about 3·10¹⁴ choices, and none works among 4,096
  drawn from it, or among all if there are fewer.
- A list that does hold the planted choice gives it away. Hidden among 4,096, it is priced lowest by
  the SDP's dual on 99 goals and fifth at worst, and one round proves the goal.
- The 13 registered baselines prove 21 of the 104, or 20%. The eight older ones prove 16, at 5
  seconds each. At 20 seconds each, `descent` proves 15 and `columns` 11, but `below`, `plane` and
  `outliers` none. They ran on x86_64 cloud CPUs, one core each, and all else on an arm64 Mac.
- So by the registered baselines alone, this try would have passed rule A1 of the plan, which allows
  25%. What breaks it is the multiplier SDP, which is not registered yet. Two limits: the rule gives
  each method 60 seconds, not 5 or 20, and 3 of the 13 settings are above 25%.
- The squares' sizes come from numeric solvers, so another machine may draw slightly different goals.
  The record keeps a digest of each.

**`multiplier_sdp.py`, `two_steps.py` → `two_steps.json`.** Try 2 of the choice plan: is a goal hard
if it needs a lemma that must first be proved from one in the library? 8 designs at 2 sizes of the
dense squares, with 8 tuning goals each. No design holds up, and no attack's proof cites a lemma.
- Without zeros there were 96 goals: sums, factors, products, quadratic maps and AM–GM of two lemma
  images. One SDP finds a multiplier and proves all 96, each in 1.3 seconds or less. A quadratic
  does it for 95, and degree 4 for the last. An exact functional proves that no goal is a sum of
  squares itself.
- With zeros, no multiplier of degree 2 or 4 is enough on 31 of 32 goals. The repair is to allow
  only squares that vanish at the zeros. It proves all 16 sums, whose zeros are rational.
- The zeros of AM–GM are irrational or multiple, so that repair fails on 15 of 16 goals. They give
  both images away instead: few maps make an image that is 1 at all of them. Trying every map of the
  family proves those 15, in 30 seconds at most. The last goal had no real zeros.
- Told the core with its proof, the solver proves all 128, in 0.9 seconds at most.
- The 13 registered baselines prove 4 of the 128, or 3%, at the same times and on the same CPUs as
  for try 1. All 4 are sums, and only `sdp_full` and `sdp_newton` prove them.
- So by the registered baselines alone, this try would have passed rule A1 as well. What breaks it
  is the multiplier SDP, which is not registered yet. The limits are the same, but only 1 of the 16
  settings is above 25%.
- The table has the cost for every shape of dense goal that fits the kernel's 256 terms. With a
  quadratic multiplier there are at most 84 squares, and the whole proof takes 2 seconds and 250 MB.
  The kernel's 2²⁰ products stop a proof beyond 171 squares, and up to there it takes 26 seconds and
  440 MB at most, on a shared machine. So no dense goal is out of reach for its size. Sparse goals
  in 7 or more variables are not covered.

**`faces.py`, `published.py` → `published.json`.** Try 3 of the choice plan: are there hard goals that
nobody here planted? The collection has 24 published polynomials that are nonnegative but no sums of
squares, from 17 families. Each gave a goal as published and two in randomly changed variables. The
answer is no: they are too few, and nearly all fall.
- The rules need 144 goals. More changes of variables would fill that number without more evidence.
  Coordinates on a goal's zeros undo the change: 26 of 40 proved images became as short as the
  published form.
- An exact functional proves that none of the 72 goals is a sum of squares. The multiplier SDP of
  try 2 proves none of them, mostly because zeros hold its margin at 0.
- `faces.py` allows only squares that meet every condition the zeros set, at irrational, flat and
  curved zeros too. It proves 60 goals, which are 20 polynomials in all three forms. The multiplier
  is quadratic for 17 of them and has degree 4 for 3. The slowest goal took 75 seconds.
- The biquadratic form of Choi and Lam falls to the older SDP baseline as published. Its two changed
  forms stay open, but as a gap in `faces.py`: their zeros fill planes, and no bound rules out a
  quadratic multiplier.
- Three polynomials resist every attack: an even symmetric sextic in 5 variables, a quartic from Lax
  and Lax in 6, and a quartic on the hypercube in 6. The SDP's numeric bound rules out a quadratic
  multiplier for each. The source of the last one names no constants. Ours make it nonnegative by a
  numeric check only.
- The margins recorded under `zeros` for the biquadratic form are false: that attack's sampler repeats
  points when zeros fill planes. No verdict rests on them.
- These three do not pass the rules either. Their published reasons are a finite test set and
  compactness, not certificates, so there is nothing to tell the solver. No choice on a list of lemma
  images can prove them, because 1 + a² + b² would then be a quadratic multiplier.

## Lean replay

**`lean_replay.py` → `lean_requests.json.gz`, `lean_replay.json`.** Do Python and Lean agree on every
recorded answer? The 302 distinct items of seeds 0–2 and the 530 answers that the eight baselines got
right give 832 answers and 549 distinct requests with a proof or a Gram matrix.
- Lean accepts all 525 that the kernel proved, and none of the 24 broken ones.
- Three of those 24 are too large on purpose. The kernel refuses them at its limits, and Lean runs
  out of memory at 13 GB.
- All 530 answers reproduce their recorded verdict, size and trace on the machine that made the runs.
  On an x86 machine 78 do not, because the solvers round differently. So the requests are committed.
- The replay took 36 minutes on a GitHub runner. The `Lean replay` workflow repeats it when started
  by hand.
