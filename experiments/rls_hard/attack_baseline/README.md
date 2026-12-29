# H0: the choice probe's five attacks as baselines

`columns`, `below`, `descent`, `plane` and `outliers` broke goals in the [choice
probe](../choice_probe.py) that B1 to B5 could not prove. This registers them, so that a new
benchmark has to beat them too ([plan](../../../docs/design/2026-12-28-choice-plan.md), step H0).

**The two sets cover different goals [measured].**

- **On RLS-Hard the five add nothing.** They prove 97 of the 288 items between them, and the
  earlier eight had already solved each one. 29 items stay open to all 13: 17 of
  D.rational_weights and 12 of D.real_zeros.
- **On the probe's goals the five prove all 120 that the kernel can take.** The other 24 have over
  256 terms. The probe solves those with `below`'s images and an exact identity. The earlier eight
  prove none of the 72 goals they were given.

There was no wrong verdict in 1,440 attempts, and the kernel refused no proof.

## Method

Each solver sees the goal alone and returns a complete proof that cites only the training lemmas,
Motzkin and Choi–Lam.

| Baseline | How it finds the images | Limits |
|---|---|---|
| `columns` | An SDP over lemma images times unknown squares. Its dual scores every image with integer maps up to 2 | 4 variables, 70 monomials in a Gram matrix |
| `descent` | The same SDP. Gradient descent on the dual finds real maps, which are then rounded | As `columns` |
| `below` | Lists the maps whose image lies under the goal, and adds up to three of them | 6 variables, no factor |
| `plane` | Where the factor is zero, the goal is one square. That gives away both, and `lemma` does the rest | Degree 8, 4 variables, one square of three monomials |
| `outliers` | Slices, as in B5, that may miss a few coefficients | Degree 6 or 8, 4 variables, one image |

`below` and `outliers` try maps with 5 integers, then 27 fractions, then 93, for every goal.
`descent` rounds to all three lists.

## Results on RLS-Hard

Items solved of 24, over seeds 0–2, at 20 seconds each. Families not listed are 0 for all five.

| Family | `columns` | `below` | `descent` | `plane` | `outliers` | Earlier eight |
|---|---|---|---|---|---|---|
| A.affine | 20 | 24 | 19 | 0 | 20 | 24 |
| A.proj | 7 | 7 | 7 | 0 | 1 | 24 |
| B.product | 18 | 0 | 8 | 0 | 0 | 24 |
| B.sum | 15 | 24 | 8 | 0 | 0 | 24 |
| D.near_boundary | 23 | 17 | 20 | 0 | 0 | 24 |
| D.rational_weights | 0 | 0 | 1 | 0 | 0 | 7 |

The median solve took 0.02 to 1.03 seconds, and the slowest 13.2 (`descent`). No attempt ran more
than 0.3 seconds over its budget.

The same change repairs two faults in older code. `enumerate` now stops at its budget inside
its search; one item had run 98 seconds on a budget of 3. A value that floating point shows below
zero is now checked exactly, so a goal that is zero at a grid point is no longer taken for false.

## What it does not show

- **The attacks are tuned to our generators.** Their limits are the generators' own: `plane` falls
  from 6 of 6 to 0 of 6 when the extra square has a coefficient of 3, or four monomials, and
  `outliers` when there are four squares. A new kind of goal has to be tried with these constants
  retuned to it before anyone calls it hard.
- **`descent` is weak.** It proves 3 of 12 of the probe's goals with 27 fractions, and that depends
  on the machine's speed.
- **`columns` is slow in 4 variables.** One round at degree 8 takes about 10 seconds.
- **`below` declines what its images leave** if that has a high degree: from 34 in 3 variables to 14
  in 6. Without that limit one goal took over 3 GB.
- One run per seed, 8 items per family and seed, a shared machine, and no Lean replay of these
  proofs.

## Reproduce

```bash
for seed in 0 1 2; do
  OMP_NUM_THREADS=1 python -m ananta.evaluation.sos_bench run --seed $seed --per-family 8 --cap 20 \
      --baselines columns below descent plane outliers \
      --out experiments/rls_hard/runs_attacks/seed$seed
done
python -m ananta.evaluation.sos_bench report --cap 20 --out experiments/rls_hard/attack_baseline \
    experiments/rls_hard/runs/seed{0,1,2} experiments/rls_hard/runs_lemma/seed{0,1,2} \
    experiments/rls_hard/runs_slices/seed{0,1,2} experiments/rls_hard/runs_attacks/seed{0,1,2}
```

`results.json` pools all 13 baselines.
