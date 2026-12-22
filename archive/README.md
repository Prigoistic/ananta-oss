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
