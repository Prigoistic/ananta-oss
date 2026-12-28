# Phase 3 redesign: the ontology says what each step must satisfy

| | |
|---|---|
| Date | 2026-12-27 |
| Status | **Approved by the project lead on 2026-12-27.** **Stopped at R3 on 2026-12-28**: arm T solved 0 of 145 and 0 of 144, so G1 and G2 fail ([result](../../experiments/sleb_v1/README.md)) |
| Replaces | §1 (gate), §3–§5 and §11 of the [Phase 3 design](2026-12-22-phase3-sleb-v0-design.md), which stopped at S1 ([result](../../experiments/sleb_v0/README.md)) |
| Answers | Issue #21 |
| Evidence | [`slice_probe.py`](../../experiments/rls_hard/slice_probe.py) and its [record](../../experiments/rls_hard/slice_probe.json); [S1 errors](../../experiments/sleb_v0/s1_errors.json) |

Tags: **[measured]** run in this repo, **[proved]** argued here, **[planned]** not built.

## 1. In short

S1 asked the model to write a whole lemma application in one go and then hear one verdict. It solved 6 of 145 problems. Nothing in it used the ontology: its lemmas came from a fixed list in the code.

This plan changes three things:

1. **Small steps.** The model fills in a lemma's maps one variable at a time, and each fill is checked exactly.
2. **The ontology drives the steps.** A typed rule turns the goal into *obligations*: small statements that the next fill must satisfy. The model sees the open obligation before it acts.
3. **Lemmas come from the ontology store.** A lemma that training never saw must be usable as soon as the store holds it, without retraining.

It tests three claims with rules fixed now: the model can read small steps; it can use a lemma that it has never seen; and showing the obligation helps, against the same model that takes the same steps without seeing it.

It also **withdraws a claim**. The problem families that Phase 3 was meant to win are not hard (§2).

## 2. What we know now that the first design did not

**The target families are easy for classical search [measured].** Set every variable but one to zero. The goal and the lemma application must still agree there, so a few coefficients can be tested before the rest are known. Plain enumeration on that idea, told nothing about an item's family, solves every committed item of six families, and the kernel proves each answer. The seventh, B.product, was already solved by the lemma-aware baseline (B2).

| Family | Best of the six earlier baselines | Enumeration by slices | Slowest item |
|---|---|---|---|
| A.proj, all heights | 7 of 24 | 24 of 24 | 0.05 s |
| A.affine | 24 of 24 | 24 of 24 | 0.02 s |
| B.sum | 2 of 24 | 24 of 24 | 0.05 s |
| B.substitution | 1 of 24 | 24 of 24 | 0.08 s |
| C.robinson_proj, all heights | 8 of 24 | 24 of 24 | 0.06 s |
| C.robinson_affine | 24 of 24, with Robinson's lemma | 24 of 24 | 0.02 s |

The old gate asked SLEB to beat the classical portfolio on C.robinson_proj or on B.sum at 4 variables. With this solver in the portfolio, no model can pass it. The old design named this risk as B5. **So this plan makes no claim against classical methods (C5).** That needs a harder benchmark (§9).

**Small steps alone would pass S1's rule without learning anything [measured].** On S1's 145 gate items, with each slice checked:

| Checker budget | A policy that never reads the goal, at most | A policy that reads each slice perfectly, depth first | S1's model, whole actions |
|---|---|---|---|
| 4 | 0 | 127 | 0 |
| **8** | **2** | **143** | 1 |
| 16 | 9 | 145 | 1 |
| 64 | 69 | 145 | 6 |

The blind column is an estimated upper bound: that policy knows the item's size and never follows a wrong branch. At budget 64 it would pass S1's 10% rule four times over. **So this plan reads budget 8**, where guessing gets almost nothing and reading gets almost everything.

**Added with R2, before any training [measured].** The third column goes on from its last good step after a refused one. The search that scores a model starts over from the goal, and there a perfect reader solves about 133 of the 145 at budget 8, and all but a fraction of an item of N's 144. The pass marks in §7 stay as approved.

**Where S1 lost [measured, exploratory].** Choosing the lemma cost 1.10 nats, a blind pick among three. The linear parts cost 3.92 and the offsets 2.91. All of it had to be right at once. This does not prove that small steps are learnable. That is claim G1.

## 3. How the ontology enters the loop

### A rule produces obligations

Take the rule "apply lemma f through maps m". It leaves the residual r = p − f(m), which must be nonnegative everywhere, and is zero when the lemma closes the goal. Order the variables, starting with the one whose axis keeps the most of the goal's terms. After the maps' constants and their coefficients of the first j variables are filled, r is known exactly wherever the remaining variables are zero.

- **Axis obligation:** on the axis of the variable being filled, r must be nonnegative. This is what the model is shown: the goal's own terms on that axis, at most 7 for a sextic.
- **Face obligation:** the same with all variables filled so far left free. This is what the checker tests.

An obligation is `met` when r is zero there, `dead` when r is negative at a probe point, and `open` otherwise.

**Pruning on these is sound [proved].** If r is nonnegative everywhere, it is nonnegative wherever some variables are zero. So a `dead` obligation rules out every completion of that fill. Obligations never prove anything: the last fill goes through today's `extend`, and only the kernel's verdict on the whole path counts.

### Worked example

Motzkin's lemma says f(a, b) = a⁴b² + a²b⁴ − 3a²b² + 1 ≥ 0. The goal hides a = x0 + 1 and b = 2x0 − x1. Expanded, it has 22 terms.

| Step | The model sees | It writes | Checker |
|---|---|---|---|
| 1 | on the x0 axis: 20x0⁶ + 48x0⁵ + 28x0⁴ − 8x0³ − 8x0² + 1 | lemma Motzkin, a = x0 + 1, b = 2x0 | `met` |
| 2 | on the x1 axis: x1⁴ − 2x1² + 1 | b gains + x1 | `dead`: right on the axis, but −512 at a probe point with both variables live |
| 2 again | the same | b gains − x1 | `closed`: the kernel proves the goal |

S1's model had to get all of it from the 22 terms in one try.

### Records

New module `src/ananta/rls/rules.py`, standard library only. The store stays in `ontology.py`.

```python
@dataclass(frozen=True)
class Rule:
    name: str                  # "apply_lemma" | "apply_multiplied_lemma"
    version: int
    conclusion: str            # the kernel rules it assembles into: "lemma", "cancel"
    obligations: tuple[str, ...]   # ("axis", "face")
    soundness: str             # the argument that `dead` prunes no proof: this document, §3

    @property
    def id(self) -> str: ...   # SHA-256 of its canonical JSON, as every other record

@dataclass(frozen=True)
class Obligation:
    rule: str                  # Rule.id
    goal: str                  # lemma_id of the goal's statement
    kind: str                  # "axis" | "face"
    free: tuple[int, ...]      # the variables not set to zero
    shown: Polynomial          # the goal there

@dataclass(frozen=True)
class Diagnostic:
    code: str                  # "met" | "open" | "dead"
    obligation: Obligation
    residual: Polynomial       # what is left there
    witness: tuple[Fraction, ...] | None   # the probe point when dead; it re-checks
```

- **The store gains rule entries.** `Store.declare(rule)` logs a rule from human source, so one `freeze()` id names both the rules and the lemmas of a run. A declared rule discharges nothing.
- **The library is read from the store.** `Library.from_view(view)` replaces the fixed list for scoring. The six standing lemmas are admitted once through the kernel and Lean, and their log is committed. Every run records the `freeze()` id it used.
- **Obligations and diagnostics are not stored.** A search makes thousands. They go to the run's own output.
- **Not built:** `Relation`, `CheckerRun` and RDF export. Nothing here would use them.

## 4. What the model reads and writes

One item is one transcript, so the library and the goal are paid for once:

```
[LIB] lemmas [GOAL] p
[OBL] x0 : p on the x0 axis [ACT] open use L3 1 x0 + 1 , 2 x0 [END]
[OBL] x1 : p on the x1 axis [ACT] fill 0 , - 1 x1 [END]
```

- `open` names the move, the lemma and the first slice of every map. `fill` gives the next variable's terms. The sum of the slices is today's `Use` or `UseCancel`.
- A path is one lemma application. A step that is `met` or `open` goes on to the next variable. A last step that does not close the goal ends its rollout.
- The search keeps only accepted steps in the transcript. A failed fill is not shown to its siblings, as in S1. Learning from failures is the next stage (§9).
- The vocabulary gains `[OBL]`, `open` and `fill`. Numbers, polynomials, the structured channel and the one-spelling rule stay.
- The backbone stays at S1's size, 15.3M parameters, trained from scratch in fp32 on the M4. The loss is cross-entropy on every action in the transcript. The energy, value and auxiliary heads stay untrained.
- **Every judged step costs one unit of checker budget**, whether it closes, fails or stays open.

## 5. The arms

| Arm | Steps | Checks and pruning | Sees `[OBL]` | Question |
|---|---|---|---|---|
| **T**, typed | small | every slice | yes | |
| **H**, hidden | small | every slice, same as T | no: only the variable's name | Does seeing the obligation help, or only the checking? |
| **F**, flat | whole action, as S1 | once | no | Reference for small steps, one seed, no rule |

T and H differ in one thing only: whether the obligation's polynomial is in the transcript. It adds no new information, because its terms are already in the goal. It says which of them matter now. **T against H is therefore the test of the ontology inside the loop, apart from the ontology as a filter.**

All arms get the same parameters, the same training tokens and the same item stream. H's transcripts are shorter, so it sees more items for its tokens. That favours the control.

## 6. Data and scored items

- **Training families:** A.affine and A.proj, half each. Both apply one lemma through linear maps. B.sum, B.product and B.substitution wait for §9: B.sum has no single right order (issue #22), and quadratic maps need slices by pairs of variables.
- **Lemmas:** as in S1, a named training form or a fresh synthetic one, three pairs to a library. Robinson never appears.
- **Separation:** S1's rule stays. No training item shows a goal that is scored.

| Scored set | Items | Lemma | What it can show |
|---|---|---|---|
| **K**, known | S1's 145 gate items | Motzkin or Choi–Lam | That the small steps were learned. The same slices do occur in training, so memory could pass it |
| **N**, new | 144: 8 new lemmas × 18 items, 2–3 variables, height 2 | Synthetic, **in the store but never in training**: banned from the stream by key | That the policy reads the lemma it is shown. Memory of other lemmas does not help |

For N, each item's library is the store's view with Motzkin, Choi–Lam and that one new lemma; the others are removed with `view.without`. The new lemmas are drawn from a fixed seed and admitted through the kernel and Lean before any training, in a log that the training code never opens.

Before training, the blind bound and the perfect depth-first reader are computed for N as they were for K. N is used only if at budget 8 the blind bound is at most 5% and the perfect reader solves at least 90%. Otherwise the lemmas are drawn again from the next seed, and every draw is reported.

## 7. The rules

Fixed here, before any run. All read checker budget 8.

| Rule | Passes when | Read on |
|---|---|---|
| **G1, small steps are learnable** | T solves at least 73 of K's 145 (50%) | seed 0 |
| **G2, it uses lemmas from the ontology** | T solves at least 36 of N's 144 (25%) | seed 0 |
| **G3, seeing the obligation helps** | The paired-bootstrap 95% interval of T − H over K and N together lies above 0, and the difference is positive in every seed | seeds 0, 1, 2 |

The thresholds are judgement calls. Blind guessing gets about 1% and perfect reading 98%, so S1's 10% would be too low a bar. G2's bar is lower because it asks for more.

| Outcome | What we do |
|---|---|
| G1 fails | Stop. Even one-variable slices are not learned at this size and token count, so the fault is in the model or its training, not in the ontology. No seeds 1 and 2 |
| G1 passes, G2 fails | Stop before any search work. The model memorised lemmas and does not read the library. Seeds 1 and 2 are not run |
| Both pass, G3 fails | Keep small steps and the store. Drop the claim that showing obligations helps. The ontology is then a checker and a lemma source, and the documents say so |
| All pass | Go on to learning from failures (§9), with its own plan |

**Two checks beside the rules**, reported and never used to pass:

- **Wrong obligation.** T is run with another item's obligation in the transcript. If its solve rate barely moves, T is not using the obligation, whatever G3 says.
- **Removed lemma.** T is run on N with the item's lemma taken out of the view. Solves should fall to near zero.

## 8. Runs and cost

| Run | Tokens | Time at S1's measured 5,995 tokens/s |
|---|---|---|
| Pilot, arm T: memory, speed, resume. Not evidence | 2M | 6 minutes |
| Seed 0: T, H and F | 30M each | 4.2 hours |
| Seeds 1 and 2: T and H, only if G1 and G2 pass | 30M each | 5.6 hours |

Times are for training alone, and scoring comes on top. Everything runs on the M4, one run at a time, with S1's supervisor and memory limit. Settings other than the token count stay as registered for S1.

30M is less than S1's 75M. A transcript holds a whole item, so each token teaches more steps, and the task per step is smaller. The curve of solves on 48 K items is read every 5M tokens. It is reported, and it does not extend a run.

## 9. Milestones

Each is one pull request that stands and reverts on its own.

| ID | Deliverable | Done when |
|---|---|---|
| **R0** | The slice enumerator becomes a registered baseline (B5) in `src/ananta/baselines/`. The Phase 2 harness reruns the 13 families with it | Its rates are in the RLS-Hard record, with 0 wrong verdicts |
| **R1** | `rules.py`, `Store.declare`, `Library.from_view`, the committed lemma log | No slice of any of the 208 generator certificates in A.affine and A.proj from S0's seeds is ever `dead`; planted faults in each obligation are caught; Lean admits the lemmas |
| **R2** | `open` and `fill`, the transcript, its data stream, search and scoring; sets K and N frozen with their bounds | Every training label replays to a kernel proof; T and H differ only in `[OBL]`; an independent review and a planted-fault pass are clean |
| **R3** | The pilot and the registered runs; G1–G3 read | The verdict recomputes from committed searches |

R0 and R1 train nothing. R1 is useful whatever R3 says.

**After R3, each with its own plan:**

1. **Learning from failures.** The checker's diagnostics on the model's own failed fills become training signal. This is the central claim, that verification refines the model and not only filters it (C1–C3), and where the energy head returns.
2. **RLS-Hard v2.** A family counts as hard only if every classical arm, B5 included, fails it at the 20 s cap. Two candidates, neither tested: a lemma application plus a sum of squares, where the slices no longer have to match exactly; and goals that need several library lemmas in sequence. C5 waits for this.
3. **A library that grows itself (C4).** The model proposes lemmas, both checkers admit them, and each is measured by removal. N tests the reading half of this now.

## 10. What this does not settle

- **Scale.** Height-2 maps over 2–3 variables are small. A pass shows the mechanism, not usefulness.
- **Cost.** Enumeration solves these items in milliseconds. The model is not competing with it here.
- **The obligations are written by us.** The model does not invent rules or concepts. A pass says that given structure helps, not that structure was learned.
- **K was looked at.** S1's error analysis read it in aggregate. No item was inspected to design this plan, but only N is untouched.
- **Cause.** If T beats F, the steps, the shorter outputs and the extra checks all changed together. Only T against H isolates one thing.

## 11. Decisions for the lead, all approved on 2026-12-27

1. Drop the claim against classical methods from Phase 3, and move it to a harder benchmark.
2. The three arms and the rules in §7, with their thresholds.
3. About 10 hours of training on the M4 if every stage passes, 4.2 if it stops after seed 0.
