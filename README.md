# Ananta

[![CI](https://github.com/Prigoistic/ananta-oss/actions/workflows/ci.yml/badge.svg)](https://github.com/Prigoistic/ananta-oss/actions/workflows/ci.yml)
[![Lean replay](https://github.com/Prigoistic/ananta-oss/actions/workflows/lean.yml/badge.svg)](https://github.com/Prigoistic/ananta-oss/actions/workflows/lean.yml)

Ananta is research code for mathematical reasoning that is checked exactly. The plan is for a
small model, trained from scratch, to propose proofs. An exact checker accepts or rejects each
proof, and Lean 4 replays the accepted ones independently. Every verdict the model learns from
comes from the checker, never from another language model.

The checker, its Lean replay, a benchmark with classical baselines and a lossless tokenizer are
built and tested. The learner has failed every test so far: three designs, trained by imitation, do
not match a goal to a lemma that they have not memorised.

## Components

| Component | Code | What it does | Status |
| --- | --- | --- | --- |
| RLS kernel | [`src/ananta/rls/`](src/ananta/rls/) | Decides whether a rational polynomial is nonnegative for all real inputs, from counterexamples, sums of squares, Gram matrices or proof trees with lemmas. Exact arithmetic, standard library only. | Built ([reference](docs/rls.md)) |
| Lean replay | [`lean.py`](src/ananta/rls/lean.py), [`formal/`](formal/AnantaFormal/README.md) | Replays every kernel proof in Lean 4 + Mathlib and audits its axioms. Statements are built from the raw request, not by kernel code. | Built |
| Ontology | [`ontology.py`](src/ananta/rls/ontology.py), [`rules.py`](src/ananta/rls/rules.py) | Content-addressed, hash-chained log of rules and lemmas. A lemma enters only when both checkers agree. A rule turns a goal into small obligations that a partly filled proof step must satisfy. | Built ([reference](docs/rls.md#ontology)); the learner's scoring library is read from it; its training stream and its steps do not use it yet |
| RLS-Hard | [`src/ananta/domains/`](src/ananta/domains/) | 13 seeded problem families in tiers A–E, with held-out splits and kernel-checked ground truth. | Built ([results](experiments/rls_hard/README.md)) |
| Baselines | [`src/ananta/baselines/`](src/ananta/baselines/) | SDP with exact rounding, enumeration, refutation and two baselines that apply lemmas, run by the [harness](src/ananta/evaluation/sos_bench.py). | Built |
| HMTT | [`src/ananta/hmtt/`](src/ananta/hmtt/) | Lossless tokenizer for mixed prose, LaTeX and code: `decode(encode(s)) == s` for every string. | Built, not yet used by a model ([docs](docs/hmtt.md)) |
| SLEB | [`src/ananta/sleb/`](src/ananta/sleb/) | The learner: a small decoder with policy, energy and value heads, trained by expert iteration on kernel verdicts. | Three designs trained; all failed their stop rules ([S1](experiments/sleb_v0/README.md), [small steps](experiments/sleb_v1/README.md), [lemma matching](experiments/matching/README.md)) |

## Install

Python 3.11 or later.

```bash
git clone https://github.com/Prigoistic/ananta-oss.git
cd ananta-oss
python -m venv .venv && source .venv/bin/activate
pip install -e .                  # kernel and generators: no dependencies
pip install -e '.[baselines]'     # pinned solver stack: numpy, scipy, cvxpy, clarabel, sympy
pip install -e '.[hmtt,dev]'      # tokenizer, plus pytest, hypothesis and ruff
```

Lean replay also needs [elan](https://github.com/leanprover/elan) and the prebuilt Mathlib; see
[`formal/AnantaFormal`](formal/AnantaFormal/README.md).

## Quick start

Prove that x² − 2x + 3 ≥ 0 for every real x, as (x − 1)² + 2:

```bash
python -m ananta.rls <<'JSON'
{
  "version": "ananta.rls.v2",
  "problem": {"kind": "forall_real_nonnegative", "variables": ["x"],
              "terms": [[[2], [1, 1]], [[1], [-2, 1]], [[0], [3, 1]]]},
  "evidence": {"kind": "proof", "lemmas": [],
               "tree": {"rule": "add", "of": [
                 {"rule": "sq", "factor": [[[1], [1, 1]], [[0], [-1, 1]]]},
                 {"rule": "const", "value": [2, 1]}]}}
}
JSON
# {"dependencies": [], "rule": "proof.exact_identity", "status": "CHECKED", "verdict": "PROVED", "version": "ananta.rls.v2"}
```

Each term is an exponent vector and a rational `[numerator, denominator]`. The
[kernel reference](docs/rls.md) covers the other evidence kinds, the Python API, exit codes,
resource limits and the Lean replay.

## Repository layout

```
src/ananta/
├── rls/            exact checker, Lean replay, ontology: rules, store and standing lemmas
├── domains/        RLS-Hard problem generators
├── baselines/      classical baselines
├── evaluation/     benchmark harness: python -m ananta.evaluation.sos_bench
├── sleb/           the learner: action language, tokens, training stream, search and model
└── hmtt/           tokenizer: python -m ananta.hmtt.cli
tests/              one folder per package; kernel fixtures in tests/rls/fixtures/
experiments/        sos_pilot/ (December 2026 pilot), rls_hard/ (Phase 2, B2 and B5 runs),
                    sleb_v0/ and sleb_v1/ (Phase 3 runs), matching/ (lemma matching),
                    ontology/ (admits the standing lemmas)
formal/             Lean 4 + Mathlib project for the replay
docs/               rls.md, hmtt.md, design/, research/
archive/            retired code, kept for reference and not run
directions.md       planner: what is being tested now and next
ANANTA_RESEARCH.md  research journal, newest entries last
```

## Results

No result in this repository comes from the four Ananta papers, whose reported numbers were not
produced by experiments. The [paper digests](docs/research/papers/) give the evidence, and the
[errata](docs/research/errata/) correct each paper against current literature.

What the repository measures:

- **Kernel and Lean agree.** Lean accepted all 546 kernel-proved requests in the suite, and both
  checkers rejected all 106 tampered copies ([journal](ANANTA_RESEARCH.md)).
- **RLS-Hard baselines.** Four classical baselines together solve tier A 0.12, B 0.06, C 0.44,
  D 0.60 and E 1.00 of items at a 20 s cap, with no wrong verdict in 1,536 attempts. A
  lemma-aware baseline then solves every affine and product item (24/24 per family). Sums,
  quadratic substitutions and projective images looked hard until 2026-12-27, when a baseline that
  enumerates a lemma's maps one variable at a time solved every one of them, each in under 0.1 s
  ([experiments/rls_hard](experiments/rls_hard/README.md)).
- **The first learner failed.** A 15.3M-parameter model trained from scratch by imitation solved 6
  of 145 one-lemma items at 64 checks. The rule fixed beforehand asked for 15, and a fixed list of
  guesses solves 4 ([experiments/sleb_v0](experiments/sleb_v0/README.md)).
- **So did the second.** With the lemma applied in small checked steps, each told what it must
  satisfy, a new model of the same size solved 0 of 145 at 8 checks where 73 were needed. Neither
  model lets the goal decide which lemma it picks ([experiments/sleb_v1](experiments/sleb_v1/README.md)).
- **Asked for one match alone, small models memorise two lemmas.** Two 3.9M-parameter models write
  the first step right on 145 of 145 items of the lemmas they trained on most, and on 17 and 14 of
  144 with a new lemma, where 87 were needed ([experiments/matching](experiments/matching/README.md)).

## Documentation

- [Planner](directions.md): open questions, the claims under test and the order of work.
- [Research journal](ANANTA_RESEARCH.md): decisions and measurements, dated.
- [End-to-end design](docs/design/2026-12-22-ananta-end-to-end-design.md) and the
  [Phase 3 design](docs/design/2026-12-22-phase3-sleb-v0-design.md), with its approved
  [redesign](docs/design/2026-12-27-phase3-redesign.md) and the
  [lemma matching plan](docs/design/2026-12-28-lemma-matching-plan.md). Proposed next: a
  [harder benchmark, then a model that chooses what to try](docs/design/2026-12-28-choice-plan.md).
- [Errata](docs/research/errata/): corrections to each paper, kept current with the code.
- [Paper digests](docs/research/papers/) and [literature surveys](docs/research/literature/).
  The digests are dated snapshots, and their code references predate the 22 December 2026
  restructure.

## Development

CI runs these jobs on every pull request. Each runs the same way locally.

| Job | Environment | Command |
| --- | --- | --- |
| lint | `.[dev]` | `ruff check .` |
| kernel | Python 3.11, `pip install -e .` | `python -m unittest discover -s tests/rls -t .` and the same for `tests/domains` and `tests/sleb` |
| baselines | Python 3.12, `.[baselines]` | `OMP_NUM_THREADS=1 python -m unittest discover -s tests/baselines -t .` and the same for `tests/evaluation` |
| hmtt | Python 3.11, `.[hmtt,dev]` | `pytest tests/hmtt` |
| Lean replay | the kernel job plus Lean | `python -m ananta.rls.lean --selfcheck`, then the kernel command, whose Lean tests then run instead of skipping |

The Lean replay job runs when a change touches the kernel, its tests or `formal/`. Commit
messages and pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/).

## Papers

- Ghosh, P. "Ananta: A Self-Learning LLM for Symbolic and Scientific Reasoning." [ResearchGate](https://www.researchgate.net/publication/392438202/Ananta_A_Self-Learning_LLM_for_Symbolic_and_Scientific_Reasoning) · [digest](docs/research/papers/ananta-overview.md)
- Ghosh, P. "Bridging the Semantic Gap: A Hybrid Math-Text Tokenizer for Enhanced Logical Reasoning in Large Language Models." [ResearchGate](https://www.researchgate.net/publication/393773297/Bridging_the_Semantic_Gap_A_Hybrid_Math-Text_Tokenizer_for_Enhanced_Logical_Reasoning_in_Large_Language_Models) · [digest](docs/research/papers/hmtt.md)
- Ghosh, P. "A Critical Analysis of the Proposed Recursive Logic Subsystem for Self-Learning LLMs in Scientific Discovery." [ResearchGate](https://www.researchgate.net/publication/395473790/A_Critical_Analysis_of_the_Proposed_Recursive_Logic_Subsystem_for_Self-Learning_LLMs_in_Scientific_Discovery) · [digest](docs/research/papers/rls.md)
- Ghosh, P. "An Energy-Based Self-Learning Engine for Neuro-Symbolic Scientific Reasoning." [ResearchGate](https://www.researchgate.net/publication/397885858/An_Energy-Based_Self-Learning_Engine_for_Neuro-Symbolic_Scientific_Reasoning) · [digest](docs/research/papers/sleb.md)

## Citation

```bibtex
@article{ghosh2025ananta,
  title   = {Ananta: A Self-Learning LLM for Symbolic and Scientific Reasoning},
  author  = {Ghosh, Priyam},
  year    = {2025},
  url     = {https://www.researchgate.net/publication/392438202/Ananta_A_Self-Learning_LLM_for_Symbolic_and_Scientific_Reasoning}
}
```

## License

The repository has no `LICENSE` file yet, so default copyright applies: all rights reserved.
Choosing a license is an open decision.

**Project lead:** Priyam Ghosh, [github.com/Prigoistic/ananta-oss](https://github.com/Prigoistic/ananta-oss)
