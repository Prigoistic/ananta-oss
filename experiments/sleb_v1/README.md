# SLEB v1: small steps driven by obligations

The runs of the [Phase 3 redesign](../../docs/design/2026-12-27-phase3-redesign.md). Only a pilot has trained so far.

| File | What it holds |
| --- | --- |
| `sets.json`, written by `freeze.py` | The ids of sets K and N, and what a blind policy and two perfect readers solve of them |
| `new_lemmas.jsonl`, written by `admit.py` | The standing lemmas and N's eight new forms, each proved by the kernel and by Lean. The training stream never reads it |
| `run.py` | Trains one arm and scores it on K and N. Needs PyTorch |
| `verdict.py` | Reads rules G1 to G3 from the searches of finished runs, after the kernel has proved every solve again |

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
```

A run resumes from its checkpoint. `verdict.py` refuses a folder whose record shows another arm, seed, token count, setting or ontology than the rules read. Each record names its ontology snapshot, and `searches.jsonl` holds every search with the proof of each solved item. Arm T is also scored with the obligations of an item of another lemma, and on N without the item's lemma; no rule reads those.
