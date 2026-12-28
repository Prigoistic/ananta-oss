# SLEB v1: small steps driven by obligations

The runs of the [Phase 3 redesign](../../docs/design/2026-12-27-phase3-redesign.md).

**Result: arm T fails G1 and G2** [measured, one seed]. It solved 0 of 145 items on known lemmas and 0 of 144 on new ones, at 8 checks. By the rule fixed before training, seeds 1 and 2 were not run and G3 is not read.

| File | What it holds |
| --- | --- |
| `sets.json`, written by `freeze.py` | The ids of sets K and N, and what a blind policy and two perfect readers solve of them |
| `new_lemmas.jsonl`, written by `admit.py` | The standing lemmas and N's eight new forms, each proved by the kernel and by Lean. The training stream never reads it |
| `run.py` | Trains one arm and scores it on K and N. Needs PyTorch |
| `verdict.py`, which writes `verdict.json` | Reads rules G1 to G3 from the searches of finished runs, after the kernel has proved every solve again |
| `runs/T0`, `runs/H0`, `runs/F0` | The record and every search of the three runs of seed 0 |
| `errors.json`, written by `errors.py` | Exploratory: which part of a step the trained arms cannot read. Needs PyTorch and the checkpoints, which are not committed, so no test recomputes it |
| `axis_probe.json`, written by `axis_probe.py` | What one axis of a goal tells about its lemma, and what reading only part of it scores, for the [lemma matching plan](../../docs/design/2026-12-28-lemma-matching-plan.md) |

## Results of seed 0

Each arm trained on 30M tokens. Solved at 8 checks [measured]:

| Arm | K, known lemmas | N, new lemmas | Last loss |
| --- | --- | --- | --- |
| **T**, sees each obligation | **0 of 145** (G1 needs 73) | **0 of 144** (G2 needs 36) | 0.381 |
| **H**, sees only the variable's name | 0 of 145 | 0 of 144 | 0.380 |
| **F**, writes the whole action | 3 of 145 | 0 of 144 | 0.472 |

F's losses are over other tokens than those of T and H, so only T and H compare. A policy that never reads the goal solves an estimated 2 of K, and 3 by a reviewer's exact count, so F's 3 show no reading. T's two side checks, wrong obligations and N without the item's lemma, solve 0 as well, so they cannot show a fall. With the lemma gone, 32% of T's checks (366 of 1,150) still name its empty slot.

On the first 48 items of K, read every 5M tokens, T solved 0, 0, 0, 0, 0, 0, H solved 0, 0, 0, 0, 1, 0 and F solved 0, 0, 1, 0, 1, 1.

**How attempts fail.** On K, 93% of T's checked steps are `dead`: well formed, but the checker shows that they cannot lead to a proof. 2% are `syntax`.

**What the arms read** [measured, exploratory: written after the result was known]. What the labels cost in nats, where ln 3 = 1.10 is a uniform pick among the three lemmas that fit the action:

| Labels | T | H | F |
| --- | --- | --- | --- |
| Lemma, on K | 1.12 | 1.24 | 1.13 |
| Lemma, on K with another goal | 1.13 | 1.25 | 1.14 |
| First action, on K | 5.28 | 5.98 | 8.35, the whole action |
| First action, on K with another goal | 8.27 | 7.53 | 13.31 |
| Each later step, on K | 1.83 | 2.05 | |
| All of an item, on K | 8.16 | 9.20 | 8.35 |

"Another goal" is the state of an item of another lemma that has as many variables and asks for the same variable first.

- **The lemma is a fixed habit, not a choice.** T gives K's three lemmas chances of 0.30, 0.34 and 0.36, and N's three the same to 0.005. H does the same with 0.17, 0.39 and 0.43. Another goal does not move them. S1 ended the same way.
- **`errors.json` counts T's first guess at N's lemma right on 120 of 144 items, and H's on 143. That is not reading.** N's own lemma always sits in the last slot, which is their favourite. On K the last slot is Robinson's lemma, which is never right, and there they get 0 of 145.
- **The maps are read a little.** The right goal saves T 3.0 nats on its first action and H 1.5.
- **On fresh training items the arms solve the identity map and almost nothing else.** The search on 300 of them, by kind:

| Fresh items | T | H | F |
| --- | --- | --- | --- |
| A.proj, height 0: always the identity map | 35 of 35 | 33 | 32 |
| A.proj, heights 1 to 3 | 1 of 113 | 1 | 1 |
| A.affine, height 1 | 3 of 74 | 0 | 2 |
| A.affine, height 2, the kind that K and N hold | 0 of 78 | 0 | 0 |

- **So the task was not learned, on the training distribution either.** The zeros on K and N do not come from a gap between training and test. They are no fault of the search or the scoring, which do pass a solve when a model finds one.
- **Seeing the obligation made labels cheaper, on known lemmas only.** H pays 1.04 nats more than T for an item of K (95% interval 0.84 to 1.25) and 0.33 more on fresh items (0.24 to 0.43). On N the difference is 0.14 (−0.12 to 0.38). None of it reached the solves.
- **Small steps did not make labels clearly cheaper than whole actions.** F pays 0.19 nats more than T on K (−0.05 to 0.43). A label's cost is not a search's cost, since small steps are checked one by one.

**Limits.** One seed: the intervals above resample items and say nothing about other seeds. A label counts in its own spelling alone, so an equally good step costs more here than it should. The fresh items come from a chunk that no run reached, but in the review 113 of the 600 were found to state a problem that T had seen, up to the order and signs of its variables.

**What failed.** The plan reads a G1 failure as a fault in the model or its training, not in the ontology. The runs do not separate the size of the model, the amount of training and the way a step is written, so this record leaves the last one open too.

**The run.** T was stopped once on purpose, to test resuming. It later made no progress for over an hour. A sample of its stack showed the GPU library waiting on the system's log service, which did not answer. It was killed and went on from its last checkpoint. The first chunk that was trained again after each stop gave the same loss to 0.000002. After the hang the losses then drifted apart, by up to 0.013 at the fourth chunk, so a run on this GPU does not repeat exactly. T's checkpoint is the second pass.

## The scored sets

At the rules' budget of 8 checks [measured]:

| Policy | K, known lemmas | N, new lemmas |
| --- | --- | --- |
| Never reads the goal, estimated | 2 of 145 | 2 of 144 |
| Reads each axis perfectly, through the search that scores a model | 133 (133.1 over 20 runs) | 144 (143.8 over 20 runs) |
| Reads each axis perfectly, depth first | 142.7 | 144.0 |
| Needed to pass | 73 (G1) | 36 (G2) |

The search starts over from the goal after a refused step and samples without memory of what it tried, so its ceiling on K is lower than the depth-first figure that the plan quotes. The blind figure is an estimate and no bound: a reviewer's policy with exact chances solves 3 of K and 2 of N.

## Running

```bash
python -m experiments.sleb_v1.run --arm T --seed 0 --out experiments/sleb_v1/out/T0
python -m experiments.sleb_v1.verdict --runs experiments/sleb_v1/out --out verdict.json
python -m experiments.sleb_v1.errors --checkpoints experiments/sleb_v1/out --out errors.json
```

A run resumes from its checkpoint. `verdict.py` refuses a folder whose record shows another arm, seed, token count, setting or ontology than the rules read. Each record names its ontology snapshot, and `searches.jsonl` holds every search with the proof of each solved item. Arm T is also scored with the obligations of an item of another lemma, and on N without the item's lemma; no rule reads those.
