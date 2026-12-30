# Choosing what to try: a harder benchmark first

| | |
|---|---|
| Date | 2026-12-28 |
| Status | **Stopped on 2026-12-30** by its own rule (§7): H1's three rounds ended without a survivor ([outcome](#10-outcome-of-h1)). Approved on 2026-12-29 for H0 and H1. No model was trained. H0 is [done](../../experiments/rls_hard/attack_baseline/README.md) |
| Follows | The [lemma matching plan](2026-12-28-lemma-matching-plan.md), which stopped by its own rule ([result](../../experiments/matching/README.md)) |
| Evidence | [`choice_probe.py`](../../experiments/rls_hard/choice_probe.py) and its [record](../../experiments/rls_hard/choice_probe.json) |

Tags: **[measured]** run in this repo, **[one-off]** run once for this plan and not kept as a script, **[verified]** checked in the cited paper, **[argued]** reasoned here, **[planned]** not built.

## 1. In short

Three designs failed to teach a small model to match a goal to a lemma. The new direction leaves the maps to the ontology's rule and trains a model only to choose what to try. That makes sense only where choosing is the hard part, and on today's benchmark it is not: enumeration by slices (B5) solves every lemma family.

So this plan starts with the benchmark. Before writing it, I built eight kinds of goals meant to resist B5 and attacked them. **None of them holds up as hard.** The eight registered baselines prove none of the goals they were given, but new classical attacks prove most or all of nearly every kind. The kind that first looked hardest fell to an independent reviewer, and most goals of its repaired version fell to the next attack.

The plan is therefore short and bounded:

- **H0** keeps the new attacks as baselines. They are also useful to Ananta's own search.
- **H1** makes at most three more tries at a harder benchmark. Each is attacked by someone who did not build it, before anything else is built on it.
- **If all three fall, this direction stops, and no model trains.** I think that is the more likely outcome.

## 2. What the probe found

Every goal is a sum of terms f(m)·q² and one or three more squares, where f ≥ 0 is a training lemma, m its maps and q an affine factor (or 1). The extra squares leave nothing for B5 to match exactly. A goal counts only if a numeric SDP says that it is not itself a sum of squares. Each solve is an exact proof, within 20 seconds a goal [measured]:

| Goals | How many | Columns | Below | Descent | Plane | Outliers | Earlier | Told |
|---|---|---|---|---|---|---|---|---|
| One image, whole-number maps | 24 | **24** | **24** | | | | 0 | 24 |
| Two images, 4 variables | 24 | | **24** | | | | | |
| Three images, 6 variables | 24 | | **21** | | | | | |
| One image times a factor | 24 | **24** | | | | | 0 | 24 |
| One image, 27 fractions | 12 | | 4 | 1 | | | | 12 |
| The same, times a factor | 12 | 0 | 0 | 0 | **12** | | | 12 |
| 93 fractions, times a factor | 12 | 0 | 0 | 0 | **12** | | 0 | 12 |
| The same, with three extra squares | 12 | | | 0 | 0 | **8** | 0 | 12 |

**Since then:** rewritten as baselines, the attacks solve every goal in this table, including those that Outliers and Below leave here ([record](../../experiments/rls_hard/choice_probe.json)). The table shows the run that this plan was approved on.

An empty cell was not run. Columns lists only whole-number maps, so its zeros on fractions are expected. The reviewer's variant of Plane for goals without a factor also proves all 12 of "one image, 27 fractions" [one-off]. The run shared the machine with other work, and two counts depend on its speed. On a quieter machine Below proved all 24 of the three-image goals and Outliers 9 of the last 12. The four goals that Outliers leaves are too few to call hard. The 6-variable goals exceed the kernel's 256 terms: there the kernel proves the remainder, and the rest is an exact identity.

| Attack | How it works |
|---|---|
| **Columns** | An SDP that may use any lemma image with whole-number maps, times unknown squares. Its dual scores every image in one pass, and the best ones join |
| **Below** | Without a factor, each image lies below the goal everywhere. Fill in the maps one variable at a time and drop those that rise above it |
| **Descent** | Columns for maps that cannot be listed: follow the dual downhill over real numbers, then round |
| **Plane** | With one extra square, the goal is exactly that square wherever the factor is zero. That gives away the square and the factor, and the registered `lemma` baseline reads the maps off the rest. Found by the reviewer |
| **Outliers** | B5's slices, allowed to disagree with the goal on the few coefficients that the extra squares touch |
| **Earlier** | The eight registered baselines, 5 seconds each |

**Told** is no attack. It gets the right lemma and maps, and shows what a perfect choice would be worth.

**Many terms at once [one-off].** With four to six terms f(m)·q² in 5 or 6 variables, small faces of the goal give almost nothing away. But one full SDP gave no answer in 75 seconds at 5 variables, so our Told solver could not find the unknown factors either. The goals have 1,200 to 3,000 terms, and the kernel stops at 256. This kind stays unsolved, and it cannot show that choosing helps.

## 3. Why they fell

**Listed images are scored all at once [argued].** Fix the degree. The goals provable as "lemma images times squares, plus squares" form a convex cone. When the SDP finds no proof without lemmas, its dual y is negative on the goal and nonnegative on every square. An image can help at that point only if y(f(m)·q²) < 0 for some q, which is one small eigenvalue for each image. So the classical method scores every lemma with every listed map in one pass. That is close to the match our models did not learn, and it works for lemmas nobody trained on.

**Planted goals leak [argued, from the attacks].** A goal made as "lemma image plus something" gives its image away in the coefficients, or on the planes, that the something does not touch. Small and sparse squares touch little, so the goal leaks. Large and dense squares touch more, but then the goal is more often a plain sum of squares and needs no lemma. In the reviewer's draws, 4 of 8 goals with two squares were still not sums of squares, and 1 of 4 with five [one-off].

**Trying everything must also be too slow.** If the right choice is among 100 and a try takes 0.3 seconds, trying them all takes 30 seconds, and no order of them matters much. Choosing pays only where the list takes far longer than the time limit.

**What others found [verified].** The same question is studied for column generation on graph colouring. One paper finds that the dual's own scores [beat a learned scorer](https://arxiv.org/abs/2611.29769) in both runtime and quality. A second finds that learning helps [when scores are updated after each pick](https://arxiv.org/abs/2612.00430), on synthetic graph families. More encouraging: a transformer that [picks the monomials](https://arxiv.org/abs/2510.13444) for an SDP reports speedups of over 100×, after training on over 100 million polynomials.

## 4. H1: at most three rounds

**One round.** A builder proposes a kind of goal and a generator for it. Then a breaker, an agent that built none of it, gets the generator and one working session to write the best classical solver it can. Only a kind that survives is scored on the rules below. Both sides of every round are recorded, the falls included.

**The three tries,** in this order:

1. **Dense squares, just short of the point where the goal becomes a sum of squares.** Every coefficient is touched, so Plane and Outliers lose their hold. The size of the squares is set for each goal by bisection.
2. **Two steps deep.** The goal needs a lemma that is not in the library and must first be proved from one that is.
3. **Goals nobody planted.** Published polynomials that are nonnegative but not sums of squares, with their variables changed. They hide no recipe of ours. There may be too few of them for the rules below, and then the round ends there.

**The rules.** Fixed here, before H1 starts. A kind is admitted when all three hold on **144 goals drawn once** from seeds not used before, at 60 seconds a goal on the M4. All settings are chosen on other goals.

| Rule | Passes when | What it rules out |
|---|---|---|
| **A1, it is hard today** | All classical methods together prove at most **25%**. They include the breaker's solver, and the rule's own list tried in the dual's order and in random order | Another kind that only looks hard |
| **A2, choosing would pay** | Told the lemma and maps, the solver proves at least **90%** within 30 seconds | Goals that no choice can prove |
| **A3, the rule offers the right choice** | On at least **60%**, the rule's list holds the planted choice **and** that choice proves the goal in the time left. The list has at most 4,096 choices and is made in the first 30 seconds | Goals where a model has nothing to choose from |

- **A1 and A3 pull against each other, and that is the point.** Together they say that a proof is on the list and that no classical order finds it in time. A try took up to 3 seconds in the probe and often well under one, so 30 seconds allow 10 to 300 tries of 4,096.
- **The room for a model is then at least 35 points:** a perfect choice gives 60% where all classical methods together give 25%.
- **For goals nobody planted, A3 counts any choice that proves the goal,** and A2 is read on the published proof.
- **The numbers are judgement calls.**

## 5. If a kind is admitted: the model's part

This part is a sketch. **It gets its own short addendum and approval before anything trains.**

- **The rule makes the list and the model only orders it.** Each choice is a lemma with maps. The model never writes a map.
- **The model is SLEB's energy.** It gives each choice a number, and the lowest is tried first. Training is contrastive over the choices of one goal (D1 in the planner). The label is whether that try gave a kernel proof in its time. A failed try says something about the try and nothing about the goal, so no goal is ever labelled false.
- **It sees numbers, not digits.** The goal and the image as values at fixed points, together with the dual there. Our models did not learn to read coefficients from text, and the rule already has these numbers.
- **Four orders of the same list:** the learned energy, the dual's score, a linear score on a few simple features, and random.
- **More lemmas are needed.** Motzkin and Choi–Lam are the only training lemmas that are not sums of squares. The addendum adds at least 8 of the AM–GM kind, admitted by the kernel and Lean, with four held out.

**It passes when,** on fresh goals and in the same wall-clock time, the model's own time included, in each of seeds 0, 1 and 2:

1. the energy proves at least **15 points** more goals than the best of the other three orders, with a paired bootstrap 95% interval above 0, **and**
2. it proves more goals than all classical methods together, with such an interval above 0, **and**
3. on the held-out lemmas its gain over the best other order also has such an interval above 0. The addendum sets the number of goals this needs.

Only the second point is evidence for C5.

## 6. Order of work

| ID | Deliverable | Done when |
|---|---|---|
| **H0** | Columns, Below, Descent, Plane and Outliers as registered baselines, run on RLS-Hard and on the probe's goals of up to 256 terms | Every answer is a kernel proof, there is no wrong verdict, planted bugs are caught, and an independent review is clean |
| **H1** | Up to three rounds, and the verdict on A1 to A3 for a kind that survives | Every fall has its solver on record, and the verdict recomputes from committed attempts |
| **H2** | The addendum for §5, only if H1 admits a kind | The lead approves it |

H0 and H1 are one pull request each and revert on their own. Scoring 144 goals for one kind takes at most about 9 hours of CPU, with up to 15 methods at 60 seconds and four at a time. It happens only for a kind that survives its breaker. No model trains, and no GPU is rented.

## 7. What each outcome means

The rows are read from the top, and the first that fits applies.

| H1 | What we do |
|---|---|
| All three rounds end without a survivor | **Stop.** In this domain we found no place where a learned choice has room to help. C5 is withdrawn for polynomial certificates, and the new solvers become part of Ananta's search |
| A survivor fails A1 | It falls like the others. Its round is used up |
| It fails A2 | The generator is at fault. The round is used up |
| It fails A3 | Hard, but the right choice is not on the list. **Stop.** The bottleneck is finding maps, not choosing among them |
| It passes all three | Write the addendum and ask for approval to train |

After a stop the lead chooses again. Two questions stay open and need no harder benchmark:

- **Can a model learn to read a lemma at all?** That was the other direction after lemma matching: lemmas that cannot be memorised, and simpler skills first, such as a lemma's value at a point.
- **Do the checker's reasons teach better than its verdicts (C1 to C3)?** This is closest to the project's thesis. It compares two ways to train, so beating classical search is not part of it. It does need a model that can take a step, which we do not have yet.

## 8. What this does not settle

- **"Hard" means hard for the methods we tried.** The breaker lowers that risk and does not remove it.
- **Even an admitted kind is one family.** A learned order that helps there says nothing yet about mathematics at large.
- **The probe is small,** with 12 to 24 goals a kind. "Not a sum of squares" there is a numeric finding and not a proof.
- **The attacks know how the goals are drawn,** such as the set of map values and the number of images. That is fair for a benchmark whose generator is public. It also means that they may be weaker on goals from elsewhere.

## 9. Decisions for the lead

1. Build H0, and give H1 at most three rounds. No model trains.
2. The three rules in §4 and what each outcome means in §7.

## 10. Outcome of H1

All three rounds ended without a survivor, on their tuning goals. No confirmation goals were drawn, because no kind got that far. The details are in the [write-up](../../experiments/rls_hard/README.md) [measured].

| Round | Goals | The 13 registered baselines | With the attack built for the round | Why it falls |
|---|---|---|---|---|
| 1. Dense squares over a lemma image | 104 | 21 | 104 | A quadratic multiplier makes the goal a sum of squares |
| 2. Goals that need a lemma proved first | 128 | 4 | 128 | The same, or squares and maps read off the goal's zeros |
| 3. Published polynomials | 72, from 24 polynomials | Run on only 12 goals, proved 1 | 61 | Squares that vanish at the goal's zeros. There are also too few: the rules ask for 144 |

- **The registered baselines would have let rounds 1 and 2 pass A1**, at 5 or 20 seconds each and not the 60 that the rule allows. The solver that breaks them, a multiplier found by one SDP, was built during the round.
- **11 goals of round 3 stay open.** Nine come from three polynomials whose published reasons are not certificates. The numeric bound rules out a quadratic multiplier for them, so no image of the two training lemmas can prove them either. The other two are a gap in our solver.
- **What this does not show.** Goals in 7 or more variables with few terms were not tried, nor were claims outside this kernel. Within it, a small size limit helps the classical solvers too.

By §7, C5 is withdrawn for polynomial certificates.
