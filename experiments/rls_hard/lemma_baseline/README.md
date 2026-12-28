# B2: a lemma-aware classical baseline

None of the four Phase 2 baselines uses lemmas (caveat 1 in `../README.md`). Yet every A, B and
C.robinson item applies a base-form lemma under a substitution. B2 adds a classical solver that
cites lemmas and tests one prediction: it solves A.affine, B.product and C.robinson_affine. The
prediction is refuted if it fails on those families.

## Method

`src/ananta/baselines/lemma.py` reads only the problem:

1. Factor the target over Q with sympy. For each factor of degree 6 that occurs once, factor
   its top-degree form.
2. Two independent linear factors of a library form's top form, carried through the
   substitution, must appear among those linear factors. They fix the substitution's linear
   parts up to scale.
3. Library forms have no degree-5 part, so one linear solve on the factor's degree-5 part fixes
   the offsets. The other coefficients fix the scales as exact rational roots.
4. The target must equal the image times a cofactor of degree 0 or 2. The cofactor is proved by
   its unique Gram matrix.

The proof cites the form's two lemma records and applies its affine lemma in one `lemma` step.
The kernel must return PROVED before the solver answers. Nothing is learned and nothing depends
on the family name.

Two libraries:

- `lemma` cites only `sos.TRAIN_FORMS` (Motzkin, Choi–Lam), what the learner's ontology holds
  in training.
- `lemma_all` adds Robinson, the base of the held-out C families, as an upper bound.

## Reproduce

Python 3.12 with the pinned solver stack, which includes sympy: `pip install -e '.[baselines]'`.

```bash
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 0 --per-family 8 --cap 20 \
    --repeat-timing 1 --baselines lemma lemma_all --out experiments/rls_hard/runs_lemma/seed0
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 1 --per-family 8 --cap 20 \
    --baselines lemma lemma_all --out experiments/rls_hard/runs_lemma/seed1
OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed 2 --per-family 8 --cap 20 \
    --baselines lemma lemma_all --out experiments/rls_hard/runs_lemma/seed2
python -m ananta.evaluation.sos_bench report --cap 20 --out experiments/rls_hard/lemma_baseline \
    experiments/rls_hard/runs/seed0 experiments/rls_hard/runs/seed1 \
    experiments/rls_hard/runs/seed2 experiments/rls_hard/runs_lemma/seed0 \
    experiments/rls_hard/runs_lemma/seed1 experiments/rls_hard/runs_lemma/seed2
```

The items are the Phase 2 items: each `runs_lemma/seed*/splits_seed*.json` is byte-identical to
`../runs/seed*/`. `results.json` pools both sets of runs per seed, so its portfolio covers all six
baselines.

## Results

At the 20 s cap, mean [min–max] over seeds 0–2, 8 items per family and seed. The spread comes
from `report` on one seed's run directories at a time, with `runs/seedN` alone for the Phase 2
column.

| Family | `lemma` | `lemma_all` | Phase 2 portfolio | All six |
|---|---|---|---|---|
| A.proj | 0.29 [0.25–0.38] | 0.29 [0.25–0.38] | 0.25 | 0.29 [0.25–0.38] |
| A.affine | **1.00** | **1.00** | 0 | 1.00 |
| B.sum | 0.04 [0–0.12] | 0.04 [0–0.12] | 0.04 [0–0.12] | 0.08 [0–0.25] |
| B.product | **1.00** | **1.00** | 0.08 [0–0.12] | 1.00 |
| B.substitution | 0 | 0 | 0.04 [0–0.12] | 0.04 [0–0.12] |
| C.robinson_proj | 0 | 0.17 [0.12–0.25] | 0.33 [0.25–0.38] | 0.33 [0.25–0.38] |
| C.robinson_affine | 0 | **1.00** | 0 | 1.00 |
| C.planted_sparse | 0 | 0 | 1.00 | 1.00 |
| D.near_boundary | 0 | 0 | 1.00 | 1.00 |
| D.rational_weights | 0 | 0 | 0.29 [0.25–0.38] | 0.29 [0.25–0.38] |
| D.real_zeros | 0 | 0 | 0.50 [0.38–0.62] | 0.50 [0.38–0.62] |
| E.false_shift | 0 | 0 | 1.00 | 1.00 |

Portfolio by tier at the cap. Every lemma solve also counts at 0.1 s.

| Tier | Phase 2 | With `lemma` | With `lemma` and `lemma_all` |
|---|---|---|---|
| A | 0.12 | 0.65 [0.62–0.69] | 0.65 [0.62–0.69] |
| B | 0.06 [0–0.08] | 0.38 [0.33–0.42] | 0.38 [0.33–0.42] |
| C | 0.44 [0.42–0.46] | 0.44 [0.42–0.46] | 0.78 [0.75–0.79] |
| D | 0.60 [0.54–0.67] | unchanged | unchanged |
| E | 1.00 | unchanged | unchanged |

The solves beyond A.affine, B.product and C.robinson_affine are items that really are affine
images:
- the untransformed forms, A.proj and C.robinson_proj at height 0;
- one A.proj and one C.robinson_proj item at height 1, whose matrix leaves the third coordinate
  constant;
- one B.sum item whose two Motzkin images coincide, because Motzkin is even in b, so the target
  is twice one image.

**Soundness.** No wrong verdicts in 768 attempts: 576, plus a timing repeat of seed 0. All 140
proofs cite exactly the two lemma records of the item's base form (re-derived in process, since
`attempts.jsonl` stores only the evidence size). None of the 583 attempts that gave up called
the kernel.

**Time.** Every attempt ended within 54 ms, solved or not. The median solve took 11 ms for
`lemma` and 16 ms for `lemma_all`. Nothing was killed or ran out of budget. The times include one
kernel check inside the solver; as in Phase 2, the final check is not timed. On the seed 0
repeat, the median max/min time per solved item is 1.28 for `lemma` and 1.16 for `lemma_all`.
The machine was shared, at load average 8–14 (1 to 15 minutes), so treat times as upper bounds.

## What limits it

Each unsolved true item stops at one of three stages, read from the trace lines in
`runs_lemma/*/attempts.jsonl`:

| Stage where `lemma_all` stops | Items |
|---|---|
| No factor of degree 6 that occurs once | B.substitution 24, D.rational_weights 12, D.real_zeros 11, C.planted_sparse 10 |
| The factor's top form has fewer than two linear factors over Q | D.near_boundary 24, B.sum 19, A.proj 15, C.planted_sparse 14, D.real_zeros 13, D.rational_weights 12, C.robinson_proj 10 |
| Two or more linear factors, but no library form fits | C.robinson_proj 10, B.sum 4, A.proj 2 |

`lemma` stops at the same stages. It also stops at the third stage on all 24 C.robinson_affine
items and on the 4 C.robinson_proj items that `lemma_all` solves.
Robinson's top form, (a−b)²(a+b)²(a²+b²), has the same factor pattern as Motzkin's,
a²b²(a²+b²). So the matcher anchors, but no Motzkin or Choi–Lam substitution fits, and the
solver does not try to prove a Robinson lemma itself.

What each failing family would need:
- **Sums** need a decomposition into images, which factoring cannot show.
- **Quadratic substitutions** have degree 12, and the solver reads only affine maps. Their top
  forms do factor (`../lemma_factor_probe.json`), so anchoring on quadratic factors might reach
  them [inferred; not built].
- **Projective images at height 1 and up** need the multiplied lemma and a `cancel`.
- **Tier D items** are not images of a library form.
- **Any target needing an irrational substitution or a cofactor of degree 4 or more** would
  defeat the method too [inferred; none in the benchmark].

## Prediction

**Held [measured].**
- `lemma`, citing only the training forms, solves A.affine and B.product: 24/24 each.
- `lemma_all` also solves C.robinson_affine: 24/24.

So caveat 1 resolves as follows:
- A.affine and B.product are hard only for lemma-free solvers. A classical solver that cites
  the training lemmas solves them in milliseconds.
- C.robinson_affine is easy given the Robinson lemma, and untouched by this solver without it.

For the learner [inferred]:
- A.affine and B.product no longer separate a learner from a classical solver with the same
  library.
- C.robinson_affine separates them only through the library, by testing whether the learner can
  discover the Robinson lemma.

Unsolved by the portfolio with the training library, at the cap over seeds 0–2 (on 2026-12-27
[B5](../slice_baseline/README.md), an enumeration by slices, solved all but the D traps, the
C.robinson images only with Robinson's lemma):
- B.sum 0.08, B.substitution 0.04 and C.robinson_affine 0;
- projective images above height 0: A.proj 1/18, and C.robinson_proj 0/14 at heights 2–3;
- the D traps: D.rational_weights 0.29 and D.real_zeros 0.50.

Limits of this answer: one run per seed, 8 items per family and seed, a shared machine, and no
Lean replay (Phase 2 caveat 2 still applies).
