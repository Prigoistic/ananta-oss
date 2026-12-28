# Lemma matching: can a small model learn it at all?

| | |
|---|---|
| Date | 2026-12-28 |
| Status | **Stopped on 2026-12-28 by its own rule:** both arms pass M1 and fail M2 and M3 ([result](../../experiments/matching/README.md)). Approved by the project lead the same day, with its pass marks and up to about 4 hours of training |
| Follows | The [redesign](2026-12-27-phase3-redesign.md), which stopped at R3 ([result](../../experiments/sleb_v1/README.md)) |
| Evidence | [`axis_probe.py`](../../experiments/sleb_v1/axis_probe.py) and its [record](../../experiments/sleb_v1/axis_probe.json); [error analysis](../../experiments/sleb_v1/errors.json) |

Tags: **[measured]** run in this repo, **[verified]** checked in the cited paper, **[planned]** not built.

## 1. In short

Two designs failed, and in both the model never learned to match a goal to a lemma. Both asked for that inside a much longer task. This plan asks for the match alone, in the smallest form that is still useful:

> Here is one lemma, and here is the goal on one axis. Write the first slice of the maps, or `none` if the lemma does not fit.

Small models train on that question with about a million examples. The first runs should take 40 to 80 minutes for both arms. The pass marks are fixed below. If neither the small model nor one larger run can find maps even for the lemmas it trained on, we stop asking a small model to write maps.

## 2. What we know

**The maps cost more than the choice of lemma [measured].** On set K, arm T paid 5.28 nats for its first action: 1.12 for the lemma and 4.16 for the rest, which is almost all maps, with the right lemma already given. Fixing the choice alone would leave most of the failure in place. So "matching" here means both: which lemma, and with which maps.

**The model saw few examples [measured].** Arm T trained on 39,168 items in 5,543 steps. Each item took 766 tokens and held one choice of lemma. Published models for related problems train on far more:

| Work | Task | Training examples [verified] |
|---|---|---|
| [Hidden algebraic structures](https://arxiv.org/abs/2508.15766) | Write a polynomial as g(h₁, …, hₘ) | 1 to 2 million per model, 4 to 6 layers |
| [Neural sum of squares](https://arxiv.org/abs/2510.13444) | Pick a monomial basis for a certificate | 1 million per dataset, over 100 million in all |
| [Global Lyapunov functions](https://arxiv.org/abs/2410.08304) | Write a Lyapunov function for a system | 1 million in each main dataset |

These are other tasks and mostly larger models. They make "too few examples" a likely cause and do not prove it.

**One axis is enough [measured].** The first step sees the goal on one axis. Trying all 625 first slices up to height 2 shows what that tells. In K, N and U the right lemma always fits. It is the only one that fits on 135 of K's 145 items and on all of N and U.

| Set | Items | Choices |
|---|---|---|
| **K** | 145 | Motzkin and Choi–Lam, one of them right, and Robinson |
| **N** | 144 | A new lemma, Motzkin and Choi–Lam |
| **U** | 144 | N's items, with three new lemmas to choose from |

**Reading only part of the question already scores [measured].** Of the pass marks in §5, only M2 lies above every line here:

| A policy that reads | K | U |
|---|---|---|
| **Writes a slice that fits:** the lemma but no axis | 7 of 145 | 13 of 144 |
| The axis but no lemma | up to 145, from memory of two lemmas | 33 of 144 |
| The axis and the lemma's monomials, but no coefficients (a reviewer's figure) | | 70 of 144 |
| **Names a lemma that fits:** degrees only | 33% | 38% |
| One coefficient of the axis, the constant or that of t⁶ | 57%, 86% | 88%, 78% |
| Both of those coefficients | 97% | 96% |

**The question gets about ten times shorter [measured].** One lemma and the axis take 66 to 76 tokens. T's first state takes 685 to 808.

**Naming N's lemma does not show that it was read.** Its other two choices are lemmas from training, so a policy can find the new one by elimination. U closes that gap, and this plan scores U in place of N.

## 3. The two arms

| Arm | The model sees | It writes | Tokens per item, about |
|---|---|---|---|
| **P**, one lemma at a time | one lemma, one axis | the first slice, or `none` | 230, for three questions |
| **C**, choose first | three lemmas, one axis | the lemma, then its first slice | 155 |

C keeps the order of S1 and the redesign: name the lemma, then write the maps. P leaves the loop over lemmas to the ontology's rule, and the model answers for one lemma at a time. **P against C tests whether asking for one lemma at a time helps.** The two also differ in the length of the question and in the answer `none`, so a gap between them would fit the idea that naming the lemma first is the fault, and not prove it.

Both arms read the same items in the same order and get the same number of tokens. P therefore sees fewer items, which favours the control. In P the lemma that gets the lowest chance of `none` counts as the model's choice. C is asked in all three orders of its lemmas, and its score is the average.

**"Lemma last" is not an arm.** The maps mean nothing until the lemma is fixed, so a model that writes them first has still chosen unseen. P removes the choice instead.

## 4. Data [planned]

- **Items.** A lemma, a first slice drawn uniformly from the 625 with at least one map that uses the variable, and two other lemmas. As before, a lemma is a named training form or a fresh synthetic one, half each. Robinson never appears.
- **Labels are exact.** Enumeration finds every slice that fits, and the label is the one that spells largest. An item is drawn again when a second lemma fits it, or when its axis is constant. So each question has one answer in both arms.
- **One name for the axis.** Its variable is written x0 everywhere, in training and in scoring. On 52 of K's items and 28 of U's it is another variable.
- **Separation.** N's eight lemmas stay banned from training. Axes of K will occur in training: a named lemma has at most 625 of them. K can therefore be passed from memory, and U cannot.
- **No kernel proof is involved.** A slice is one step. The score is the code `met` from `rules.judge` on the axis. `Walk.take` cannot give it here, because it sends a goal of one variable to the kernel as finished.
- **One addition to the language.** `none` is in the vocabulary as a diagnostic, and the decoder of steps refuses it. It becomes an answer.

## 5. Pass marks

Fixed here, before any run. The model gives one answer per question, its most likely one. No search and no retries.

| Rule | Passes when | Best partial reading |
|---|---|---|
| **M1, it finds maps for the lemmas it trained on** | Given the right lemma, the slice is `met` on at least **116 of K's 145** (80%) | 7 without the axis; 145 without looking at the lemma |
| **M2, it reads a lemma it never saw** | The same on at least **87 of U's 144** (60%) | 33 without the lemma, 70 from its monomials |
| **M3, it names the lemma** | It names a lemma that fits on at least **90%** of K and of U | 88% from one coefficient, 97% from two |

- **M2 is the rule that tests the match.** M1 can be passed from memory of two lemmas, and M3 by comparing two coefficients. They are needed and not enough.
- **Why 80%.** If every step of an item were right 80% of the time, one path would solve about 82 of K's 145. The redesign asked for 73.
- **Why 60%.** It lies clearly above the 70 items that a policy gets without reading any coefficient of the lemma.
- **Why three orders.** T's favourite slot made N look readable. With every lemma in every slot once, a fixed habit scores exactly one third.

**An arm passes when it meets M1, M2 and M3 in seed 0, and again in seeds 1 and 2.**

Two readings are reported and never used to pass:

- **Another item's axis.** The slices should then stop fitting the item. If they do not, the model is not reading.
- **The curve.** Scores are read at 39,168 items, which is what T saw, and then every 15M tokens. Good scores at the first point would show that T's number of items was enough for this short question. Poor scores there would show little, because the learning rate is still high at that point.

## 6. Runs and cost

| Run | Model | Tokens | Time, estimated |
|---|---|---|---|
| Pilot, arm P: speed, memory, resume. Not evidence | 3.9M | 3M | 2 minutes |
| Seed 0: P and C | 3.9M | 75M each | 40 to 80 minutes for both |
| Seeds 1 and 2 of one arm, only if it passed seed 0 | 3.9M | 75M each | 40 to 80 minutes for both |
| One larger run of P, only if neither arm meets M1 | 15.3M, as in S1 | 75M | 1.5 to 2.5 hours |

75M tokens is about 1 million questions for P and 480,000 items for C. The small model is 4 layers of width 256. Everything else stays as registered for S1: batches of 6,144 tokens, a learning rate that warms up over 1,000 steps and falls from 3e-4 to 3e-5, and weight decay of 0.1. Only the padding changes, to multiples of 16 tokens, because the rows are short.

Bare forward and backward passes, without the optimizer or data, ran at 66,000 tokens per second for the small model and 17,600 for the larger one. This was one timing on random tokens, and no record of it is kept. T reached about half of its own bare speed in training, so the times allow for that. The pilot replaces them.

Everything runs on the M4, one run at a time, with the supervisor and its memory and disk limits. A run whose progress file is 15 minutes old counts as stalled, after T0's hour-long hang.

## 7. What each outcome means

"Meets the marks" means M1, M2 and M3 on seed 0.

| Seed 0 | What we do |
|---|---|
| P meets the marks, C does not | Confirm P on seeds 1 and 2. The next plan rebuilds the steps around one lemma at a time |
| Both meet them | Confirm P, because its question does not grow with the library. Naming the lemma first can then be learned, so what else changed since T matters more: the short input, the number of examples, the single step |
| C meets them, P does not | Confirm C and keep today's order, with the short input |
| Neither meets them, but one meets M1 | Stop. The model remembers two lemmas and does not read a new one. The next plan is about reading lemmas, not about search |
| Neither meets M1 | Run the larger P once, and read it by the next table |

| Then | What we do |
|---|---|
| Seeds 1 and 2 do not both meet the marks | The arm fails, and we stop. The other arm is not confirmed in its place without a new go-ahead |
| The larger P meets the marks | Ask for a new go-ahead to confirm it on seeds 1 and 2, about 3 to 5 hours |
| The larger P meets M1 but not all the marks | Stop, as for the small model that meets only M1 |
| The larger P misses M1 | Stop asking a small model to write maps |

If that last stop comes, the lead chooses between two ways on: the rule finds the maps by enumeration and the model learns only what to try, or a larger model on rented GPUs.

## 8. Order of work

| ID | Deliverable | Done when |
|---|---|---|
| **L0** | The question, its data stream, scoring and set U, and the runner | Every label is checked by the obligation's judge; a tiny model learns 64 fixed questions by heart; the probe's partial readers score as in §2 through the real scoring; an independent review and a planted-bug pass are clean |
| **L1** | The pilot, seed 0, and what §7 then asks for | The verdict recomputes from committed answers |

Each is one pull request that reverts on its own. L0 trains nothing but the tiny test model.

**Settled while building L0, before any run.** The pass marks and the runs are unchanged.

- **In arm P, `none` on the right lemma is a miss for M1 and M2.** P's answer is a slice or `none`, so this is the rule of §5 as written. It is harder on P than on C, which is told the right lemma. Every reading therefore also records the slice that P writes when it is told that the lemma fits (`met_when_told`). That figure decides nothing, but the lead should see it before acting on "stop asking a small model to write maps".
- **If M3 alone is missed, we stop too.** The table in §7 gives a reason that would then be false, so the verdict names the marks that each arm missed.
- **K shows its lemmas in a random order,** as U does. With a fixed first order, Motzkin stands before Choi–Lam in two of C's three orders.
- **Scores are also reported for each lemma.** U has eight lemmas with 18 items each, and M3 allows 14 misses, so one lemma that a model cannot read fails M3.
- **What passing M2 shows.** A policy that reads the lemma's monomials and only the signs of its coefficients would get 135 of 144 (the reviewer's figure). So a pass means that the model used the new lemma, and not that it read every coefficient.
- **Resuming is tested on the first run of seed 0,** which is stopped once after its first checkpoint. The pilot is too short to write one before its end.
- **Two settings differ from S1 beside the padding:** a chunk holds 768 items, and checkpoints come every 5M tokens. Both follow from the shorter rows.

## 9. What this does not settle

- **The cause of the earlier failures.** The question, the model's size and the number of examples all change at once from T. A pass shows that a match can be learned, not which change did it.
- **A pass solves no problem yet.** It covers the first slice only. Later slices also have to agree with the variables already filled.
- **It is not useful by itself.** Enumeration answers these questions in milliseconds. This tests whether the learner can hold up its part of the loop.
- **It says nothing about learning from the checker's failures (C1 to C3).** That still waits for a model that can take a step.
- **Affine maps only.** Projective maps (A.proj) are left out.
- **N's items were scored before**, by T, H and F, and its error analysis was read in aggregate. U uses the same items with other choices.

## 10. Decisions for the lead, approved on 2026-12-28

1. The two arms and the pass marks in §5.
2. Up to about 3 hours of training if an arm passes, and up to about 4 if the larger run is needed.
