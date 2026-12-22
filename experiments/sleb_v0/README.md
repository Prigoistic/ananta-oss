# SLEB v0 runs

Runs for [Phase 3](../../docs/design/2026-12-22-phase3-sleb-v0-design.md), one section per
milestone.

## S0: certificates round-trip through actions and tokens

**Question.** The v0 action language has `use`, `use_cancel` and `divide` on one open goal. Can
it express every generator certificate in the seven families it serves, so that round-0
imitation has a target for every item? Design §11 stops Phase 3 if any certificate fails.

**Run.**

```bash
PYTHONPATH=src python experiments/sleb_v0/s0_roundtrip.py --out experiments/sleb_v0/s0_roundtrip.json
```

The script reads each item's certificate as an action path. For every action on the path it
encodes the state, encodes the action and decodes it back, then applies the action. At the end
the kernel checks the assembled proof. It covers evaluation seeds 0–2 and training seeds
1000–1009, with 8 items per family: 728 items.

**Result** [measured; [`s0_roundtrip.json`](s0_roundtrip.json)]: **728 of 728 round trips, 0
failures. S0 passes.**

| Family | Path | First state, tokens (median / max) | Training items equal to an evaluation item |
|---|---|---|---|
| A.proj | `use_cancel` | 522 / 596 | 20 of 80 |
| A.affine | `use` | 758 / 1,544 | 0 of 80 |
| B.sum | `use` twice (78 items) or three times (26) | 862 / 1,697 | 0 of 80 |
| B.product | `divide`, then `use` | 736 / 1,720 | 0 of 80 |
| B.substitution | `use` | 674 / 1,383 | 0 of 80 |
| C.robinson_proj | `use_cancel` | 541 / 602 | 10 of 80 |
| C.robinson_affine | `use` | 840 / 1,839 | 1 of 80 |

- **Size.** The vocabulary has 63 tokens and the library takes 361. An action takes at most 28
  tokens, and every first state fits in the 1,984 tokens left after the action's room.
- **Channel caps.** The largest term index was 169 and the largest digit place 4, under the caps
  of 255 and 31.
- **Cost.** In the committed run, single-threaded at a load average near 8, `apply` took 0.75 ms
  per action at the median (5.4 ms at most). The final kernel check took 1.5 ms (7.7 ms at most).
  A first run of the same code under heavier load took 1.7 ms (21 ms) and 3.6 ms (29 ms).

**What S1 and S2 take from this.**

- **Repeats.** At height 0 a projective map is the identity, so every seed draws the same A.proj
  and C.robinson_proj items. 20 of 80 A.proj training items equal an evaluation item. Dropping
  training items by content id (§7) is required, not a precaution.
- **Diagnostics.** After an action, the residual becomes the next goal. A later state that also
  shows it under `[DIAG]` holds it twice. That filled the context and cut the diagnostic in 24 of
  B.sum's 130 later states and 5 of B.product's 104. S2 should show the residual once.

**Tests.** `python -m unittest discover -s tests/sleb -t .` runs 38 tests on the standard library
alone, in the CI `kernel` job. Seven of eight planted bugs fail them. The eighth makes a
strictness check accept any constant, which cannot change behaviour, because `squares_node`
writes only positive constants.
