# Archive

Code kept for reference only. Nothing here is packaged, linted or tested, and nothing outside
`archive/` imports it.

## `lora-pipeline/`

The first version of Ananta: a LoRA fine-tuning pipeline for a pretrained language model on
the DeepMind Mathematics dataset, with a Gradio demo and a Hugging Face Spaces deployment
script. It never produced a checkpoint.

It was archived on 2026-12-22, when the project moved to small models trained from scratch
(decision 1 in §14 of the [end-to-end design](../docs/design/2026-12-22-ananta-end-to-end-design.md)). A pretrained proposer returns only as Track B, gated behind Phases
3–6.

The files keep their old relative paths under `lora-pipeline/`. Their imports still say `src.`,
so they do not run in place. To run them, check out a commit before the archive move, or copy
the folder back to the repository root.

## `hmtt-v1/`

HMTT material that the design retired or that described code which no longer exists:

- `evaluation/`, `tests/test_tfs.py`: the Tokenization Fidelity Score. The design retired it
  (§8): it scores one token for a whole formula as perfect, and the paper's values were never
  computed (errata E-37 and E-45 in `docs/research/errata/hmtt.md`).
- `examples/`: three untested demo scripts that edited `sys.path`, one of them for TFS. The
  HMTT doc's quick start covers the same calls.
- `IMPLEMENTATION_SUMMARY.md`: a module list that repeated the HMTT doc.
- `hmtt.md`: July 2026 notes on HMTT v1. They describe the dynamic keyword analyzer, which was
  deleted with its other docs when tokenization became lossless (PR #3), and a test count from
  before those fixes.
- `DYNAMIC_LEARNING.md`: usage notes for that deleted analyzer.

Their imports say `HMTT.`, the package's old name, so they do not run in place.
