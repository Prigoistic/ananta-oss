# B5: lemma maps, enumerated by slices

Six families of RLS-Hard only apply library lemmas. The six baselines before this one left most of
four of them unsolved: A.proj, B.sum, B.substitution and C.robinson_proj. B5 tests one prediction:
a search that fills in a lemma's maps one variable at a time solves all six families. The
prediction is refuted if it fails on any of them.

It is a confirmation, not a first look: the [slice probe](../slice_probe.json) had already solved
the same items on 2026-12-27, before the search became a baseline.

**It held [measured].** `slices_all` solves 144 of 144 items. `slices`, which may cite only the
training lemmas, solves 96 of 96 in the four families that need no other. Some items state the same
problem: the 144 are 136 distinct polynomials, and the 96 are 92.

## Method

`src/ananta/baselines/slices.py` reads only the problem's terms:

1. If the goal is f(m) for a library form f and maps m, the two still agree where some variables
   are zero. So the maps' constants and their coefficients of one variable are tested first, with
   every other variable at zero. Each further variable then adds its own coefficients.
2. The coefficients are integers up to height 1, then 2, then 3. At each height the search tries
   one image under affine maps, one under quadratic maps (a constant and products of two
   variables, no linear term), one projective image, then sums of two
   and of three affine images.
3. A test compares values at integer points modulo 2⁶⁴, so no true match of these shapes is lost
   before the time cap. In a sum,
   sorting the last image's values finds every choice that completes the others.
4. A match becomes a proof: one `lemma` step for each image, with a `cancel` for a projective one.
   The kernel must return PROVED before the solver answers. A refused match does not end the
   search.

Nothing is learned and nothing depends on the family name. But the shapes and the height limit are
the benchmark's own: they cover every map its generator draws in these families. So the result
says how hard the families are, not how far the method reaches beyond them.

Two libraries, as for [B2](../lemma_baseline/README.md):

- `slices` cites only `sos.TRAIN_FORMS` (Motzkin, Choi–Lam), what the learner's ontology holds
  in training.
- `slices_all` adds Robinson, the base of the held-out C families, as an upper bound.

## Reproduce

Python 3.12 with the pinned solver stack: `pip install -e '.[baselines]'`.

```bash
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 0 --per-family 8 --cap 20 \
    --repeat-timing 1 --baselines slices slices_all --out experiments/rls_hard/runs_slices/seed0
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 1 --per-family 8 --cap 20 \
    --baselines slices slices_all --out experiments/rls_hard/runs_slices/seed1
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 2 --per-family 8 --cap 20 \
    --baselines slices slices_all --out experiments/rls_hard/runs_slices/seed2
python -m ananta.evaluation.sos_bench report --cap 20 --out experiments/rls_hard/slice_baseline \
    experiments/rls_hard/runs/seed0 experiments/rls_hard/runs/seed1 \
    experiments/rls_hard/runs/seed2 experiments/rls_hard/runs_lemma/seed0 \
    experiments/rls_hard/runs_lemma/seed1 experiments/rls_hard/runs_lemma/seed2 \
    experiments/rls_hard/runs_slices/seed0 experiments/rls_hard/runs_slices/seed1 \
    experiments/rls_hard/runs_slices/seed2
```

The items are the Phase 2 items. Each `runs_slices/seed*/splits_seed*.json` differs from the one in
`../runs/seed*/` only in the generator's module name, which changed after those runs
([why](../README.md#reproduce)). `results.json` pools the three sets of runs, so its portfolio
covers all eight baselines.

## Results

At the 20 s cap, mean [min–max] over seeds 0–2, 8 items per family and seed. The spread comes
from `report` on one seed's run directories at a time.

| Family | `slices` | `slices_all` | Earlier six | All eight |
|---|---|---|---|---|
| A.proj | **1.00** | **1.00** | 0.29 [0.25–0.38] | 1.00 |
| A.affine | **1.00** | **1.00** | 1.00 | 1.00 |
| B.sum | **1.00** | **1.00** | 0.08 [0–0.25] | 1.00 |
| B.product | 0 | 0 | 1.00 | 1.00 |
| B.substitution | **1.00** | **1.00** | 0.04 [0–0.12] | 1.00 |
| C.robinson_proj | 0 | **1.00** | 0.33 [0.25–0.38] | 1.00 |
| C.robinson_affine | 0 | **1.00** | 1.00 | 1.00 |
| C.planted_sparse | 0 | 0 | 1.00 | 1.00 |
| D.near_boundary | 0 | 0 | 1.00 | 1.00 |
| D.rational_weights | 0 | 0 | 0.29 [0.25–0.38] | 0.29 [0.25–0.38] |
| D.real_zeros | 0 | 0 | 0.50 [0.38–0.62] | 0.50 [0.38–0.62] |
| E.false_shift | 0 | 0 | 1.00 | 1.00 |

By tier at the cap. The training library's portfolio leaves out `lemma_all` and `slices_all`.

| Tier | `slices` | `slices_all` | Earlier six | Training library | All eight |
|---|---|---|---|---|---|
| A | 1.00 | 1.00 | 0.65 [0.62–0.69] | 1.00 | 1.00 |
| B | 0.67 | 0.67 | 0.38 [0.33–0.42] | 1.00 | 1.00 |
| C | 0 | 0.67 | 0.78 [0.75–0.79] | 0.44 [0.42–0.46] | 1.00 |
| D | 0 | 0 | 0.60 [0.54–0.67] | 0.60 [0.54–0.67] | 0.60 [0.54–0.67] |
| E | 0 | 0 | 1.00 | 1.00 | 1.00 |

**Soundness.** No wrong verdicts in 768 attempts: 576, plus a timing repeat of seed 0. All 320
proofs apply the item's own base forms, read from the trace lines in
`runs_slices/*/attempts.jsonl`. None of the 448 attempts that gave up called the kernel, so it
refused no match.

**Time.** The slowest solve took 58 ms; the median is 4 ms for `slices` and 5 ms for `slices_all`.
The slowest attempt, 1.3 s, gave up on a C.planted_sparse item with 8 variables. Nothing was
killed or ran out of budget. The times include one kernel check inside the solver; as in Phase 2,
the final check is not timed. On the seed 0 repeat, the median max/min time per solved item is
1.15 for `slices` and 1.21 for `slices_all`. The machine was shared, at load average 4–5 (1 to 15
minutes), so treat times as upper bounds.

## What it cannot do

| Why `slices_all` gives up | Items |
|---|---|
| The goal has a fraction for a coefficient, which integer maps cannot give. It stops at once | D.near_boundary 24, D.rational_weights 24, E.false_shift 24, D.real_zeros 16 |
| No maps up to height 3 match the goal | B.product 24, C.planted_sparse 24, D.real_zeros 8 |

`slices` gives up on the same items, and on all 48 C.robinson items, whose lemma it may not cite.

- **Cofactors.** It does not factor the goal, so it misses B.product, which B2 solves.
- **Other maps.** Rational maps, maps above height 3 and sums of more than three images are
  outside its shapes.
- **Projective images whose three maps vanish together at a point.** The search finds the match,
  but the kernel refuses it, because the sum of the maps' squares is not strictly positive. The
  forms Motzkin, Choi–Lam and Robinson in x, y, z are such goals themselves.
- **Slow searches inside its shapes.** motzkin(2xy, zt) has 4 terms and height 2, and runs out of
  the 20 s cap; it took 52.5 s without it. Every variable that the goal does not use makes the
  search longer too: 64x⁶ takes 2 kernel calls in 2 variables, 2,599 in 8, and runs out in 10
  [measured].
- **False goals.** It has no way to refute one.

## What this leaves

- **Given the lemmas, no family of tiers A to C is hard for classical search.** They no longer
  separate a learner from a classical solver with the same library.
- **With the training library only**, C.robinson_affine stays at 0 and C.robinson_proj at 0.33
  [0.25–0.38]. Those two test whether a learner can find Robinson's lemma, not whether it can
  apply one [inferred].
- **The traps D.rational_weights and D.real_zeros** stay open to all eight baselines, at 0.29 and
  0.50.

Limits of this answer: one run per seed, 8 items per family and seed, a shared machine, and no
Lean replay (Phase 2 caveat 2 still applies).
