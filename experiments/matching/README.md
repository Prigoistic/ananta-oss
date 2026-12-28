# Lemma matching: one lemma, one axis, one answer

The runs of the [lemma matching plan](../../docs/design/2026-12-28-lemma-matching-plan.md).

**Result: both arms pass M1 and fail M2 and M3** [measured, one seed]. They write the right slice for every item of the two lemmas they trained on most, and for 17 and 14 of 144 items with a new lemma, where M2 asks for 87. By the plan's §7 this is a stop: no larger model and no further seeds.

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
| `runs/P0`, `runs/C0` | The record and every answer of the two runs of seed 0 |
| `verdict.json`, written by `verdict.py` | The marks, the next step and the scores by lemma. A test recomputes it from the answers |
| `errors.json`, written by `errors.py` | Exploratory: do the arms read a lemma or remember it. Needs PyTorch and the checkpoints, which are not committed, so no test recomputes it |

The question, its data and its scoring are in [`matching.py`](../../src/ananta/sleb/matching.py), and the model's side is in [`matcher.py`](../../src/ananta/sleb/matcher.py).

```bash
python -m experiments.matching.run --arm P --seed 0 --out experiments/matching/out/P0
python -m experiments.matching.run --arm C --seed 0 --out experiments/matching/out/C0
python -m experiments.matching.verdict --runs experiments/matching/out --out verdict.json
```

A run resumes from its checkpoint.

## Results of seed 0

Each arm trained on 75M tokens: about 321,800 items for P and 483,000 for C [measured].

| Rule | Needs | P, one lemma at a time | C, choose first |
| --- | --- | --- | --- |
| **M1**, slices on K | 116 of 145 | **145**, met | **145**, met |
| **M2**, slices on U | 87 of 144 | **17**, missed | **14.3**, missed |
| **M3**, names a lemma on K and on U | 90% of both | 145 and **95** of 144, missed | 145 and **59.7** of 144, missed |

C's scores are means over its three orders. Told that the lemma fits, P writes a met slice on 20 of U's items, so its answer `none` is not what fails M2. Asked with another item's axis, P's slices fit the item 0 times on K and on U, and C's 1.0 and 0 times.

U's scores are no sign of reading: one fixed slice for each lemma meets 13, and the axis without the lemma 33. No single lemma explains the miss. Of its 18 items each of U's eight lemmas gets at most 5 from P and 4.3 from C.

**The curve,** as slices on K / slices on U / items of U with a fitting lemma named:

| Tokens | P | C |
| --- | --- | --- |
| at 39,168 items (P 9.1M, C 6.1M) | 83 / 4 / 60 | 11.3 / 4.7 / 47.3 |
| 15M | 129 / 6 / 72 | 138 / 5 / 51.3 |
| 30M | 145 / 9 / 57 | 144.3 / 6 / 53 |
| 45M | 145 / 8 / 77 | 145 / 10.3 / 49 |
| 60M | 145 / 6 / 91 | 145 / 12.7 / 56.7 |
| 75M | 145 / 17 / 95 | 145 / 14.3 / 59.7 |

**The arms remember two lemmas and hardly read any** [measured, exploratory: `errors.json`]. Fresh items of the arms' own stream, by the right lemma. "Shown" lemmas came up in training, as the right lemma or beside it, and "new" ones did not, up to the names and signs of the variables. Slices are those written when told the lemma:

| Right lemma | P, slices met | C, slices met | P names it, only synthetic lemmas offered | C, the same |
| --- | --- | --- | --- | --- |
| Motzkin or Choi–Lam | 1,304 of 1,304 | 1,302.3 of 1,304 | | |
| Synthetic, shown | 122 of 994 (12%) | 83.3 of 1,071 (8%) | 164 of 238 (69%) | 106.3 of 263 (40%) |
| Synthetic, new | 68 of 702 (10%) | 59 of 625 (9%) | 109 of 176 (62%) | 63.7 of 151 (42%) |

- **So the match was not learned on the training distribution either.** Lemmas that the arms had been shown fare about as badly as new ones. The failure on U is not a gap between training and test.
- **K looks passed from memory.** Over all the slices that training draws, Motzkin's lemma has 75 distinct axes and Choi–Lam's 149. That is 224 cases, and the two lemmas are the right one on 43% of the items. K's 145 items hold only 100 of these cases, and each came up at least 257 times in P's training and 403 in C's. With a and b exchanged in Choi–Lam's lemma, which changes nothing else, P writes a met slice on 24 of its 149 axes and C on 20, against all 149 as trained (these last figures are the reviewer's).
- **P reads a little of the lemma, and C hardly any.** With another item's lemma shown in place of the right one, P's met slices on all 1,696 synthetic items fall from 11.2% to 5.4%, and C's from 8.4% to 6.9%. But both stay below a policy that sees only the axis and plays the slice that is likeliest for it: that one would meet 18.5% (the reviewer's figure).
- **P names lemmas better than C,** on U and on synthetic ones. This is one seed, and P answered more questions. Neither is good at it: comparing degrees alone names 39% of the items that offer only synthetic lemmas, as well as C does, and reading one coefficient of the axis names 88%, better than P (the reviewer's figures).

**Limits.** One seed. The plan's change of question, model and number of examples came all at once, so this does not say which would have to change further. The training loss was still falling slowly at the end (0.16 in P), and P's score on U rose over the last 15M tokens, from 6 to 17, or from 12 to 20 when told that the lemma fits. That may be noise. The runs do not show whether more training would teach the match.

**The runs.** 43 and 34 minutes of training at 29,000 and 37,000 tokens per second, with 2.2 GB of memory at most. P was killed once on purpose, just after its first checkpoint. The ten chunks that it trained again gave the same losses to 0.00002. The Mac did not sleep during the runs.
