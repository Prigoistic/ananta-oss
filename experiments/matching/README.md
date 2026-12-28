# Lemma matching: one lemma, one axis, one answer

The runs of the [lemma matching plan](../../docs/design/2026-12-28-lemma-matching-plan.md). Nothing has been trained yet.

A question shows a lemma f(a, b) ≥ 0 and what a goal looks like on one axis. The answer is the first slice of the lemma's maps, or `none`:

```
[LIB] L0 a b : 1 a ^ 4 b ^ 2 + 1 a ^ 2 b ^ 4 - 3 a ^ 2 b ^ 2 + 1 [OBL] x0 : 8 2 1 x0 ^ 6 + 4 8 3 x0 ^ 5 + 0 0 4 x0 ^ 4 + 0 6 1 x0 ^ 3 + 6 1 x0 ^ 2 + 1 [ACT]
open use L0 2 x0 + 2 , 2 x0 [END]
```

Digits stand in reverse, so `8 2 1` is 128. Arm P asks this once for each of an item's three lemmas. Arm C shows all three, and the answer picks one.

Rules M1 and M2 count slices from the right lemma. In arm P the model may still answer `none`, which is a miss. `met_when_told` in the records is the count when P is told that the lemma fits. It is reported only.

| File | What it holds |
| --- | --- |
| `run.py` | Trains one arm and asks it the questions of sets K and U. Needs PyTorch |
| `verdict.py` | Reads rules M1 to M3 from the answers of finished runs, judges every slice again, says which step of the plan follows, and lists the scores by lemma |

The question, its data and its scoring are in [`matching.py`](../../src/ananta/sleb/matching.py), and the model's side is in [`matcher.py`](../../src/ananta/sleb/matcher.py).

```bash
python -m experiments.matching.run --arm P --seed 0 --out experiments/matching/out/P0
python -m experiments.matching.run --arm C --seed 0 --out experiments/matching/out/C0
python -m experiments.matching.verdict --runs experiments/matching/out --out verdict.json
```

A run resumes from its checkpoint.
