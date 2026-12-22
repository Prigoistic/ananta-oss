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
encodes the state, encodes the action and decodes it back, then extends the path by the action.
The closing step stands only if the kernel proves the whole path, and the script then sends the
assembled proof to the kernel once more on its own. It covers evaluation seeds 0–2 and training
seeds 1000–1009, with 8 items per family: 728 items.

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

- **Size.** The vocabulary has 63 tokens and the library takes 361. An action takes at most 26
  tokens, and every first state fits in the 1,984 tokens left after the action's room.
- **Channel caps.** The largest term index was 169 and the largest digit place 4, under the caps
  of 255 and 31.
- **Cost.** The committed run was single-threaded at a load average near 10.
  - An open step took 1.8 ms at the median, a closing step 3.0 ms and the separate final check
    1.9 ms. Closing includes the kernel's check of the whole path.
  - Load moves these numbers. At a load average near 21 the same steps took 4.0, 7.9 and 5.1 ms,
    and single steps here stalled for up to 0.7 s.
  - Timed back to back on the same 663 steps, an open step costs 0.93 times what the step code
    did before the review below, and a closing step 3.9 times. The difference is the check.

- **Labels.** The run was recorded again on 2026-12-23, when S1 gave each goal one label
  ([S1 plan](../../docs/design/2026-12-23-phase3-s1-plan.md) §3). Canonical maps drop a sign or
  two, so the longest action went from 28 tokens to 26. Nothing else but the timings changed.

**What S1 and S2 take from this.**

- **Repeats.** At height 0 a projective map is the identity, so every seed draws the same A.proj
  and C.robinson_proj items. 20 of 80 A.proj training items equal an evaluation item. Dropping
  training items by content id (§7) is required, not a precaution.
- **Diagnostics.** After an action, the residual becomes the next goal. A later state that also
  shows it under `[DIAG]` holds it twice. That filled the context and cut the diagnostic in 24 of
  B.sum's 130 later states and 5 of B.product's 104. S2 should show the residual once.

**Review** [measured; scripts and logs kept outside the repository]. A reviewer that did not
write this code fed it adversarial actions and found six defects, each with a reproducing
script. The algebra held. Every defect was a limit the step code checked differently from the
kernel:

1. A step could close while its node broke the kernel's 256-bit input limit, for example a
   `use_cancel` multiplier of 10⁷⁸ + 1.
2. Each step had its own product budget, while the kernel has one per proof. Six valid steps
   closed a path that the kernel then refused.
3. `divide` cost the remainder's size per step: over 100 s on x0¹² in 8 variables.
4. A path of 34 steps broke the kernel's depth limit of 32.
5. Like terms could merge past 77 digits, though only in actions longer than the model's
   64-token room.
6. A state with no room left for a cut diagnostic overflowed without saying why.

The fixes:
- The kernel's own parser and rules now conclude each step's node.
- A step that closes the goal stands only when the kernel proves the whole path.
- `divide` keeps its remainder in a heap.
- Actions are capped at 64 tokens.
- Merged coefficients are checked.

The review's scripts, rerun on the fix, show:
- **Findings 1 to 4** now end in `limit`, except the 33-step path, which the kernel proves. The
  divide on x0¹² is refused in 5.2 s.
- **Large-number fuzz:** of 7,657 large-number steps that closed, the kernel proved all.
- **Random closing paths:** of 3,667 that closed, the kernel proved all.
- **Decoder fuzz:** 889,215 random token sequences decoded or were refused cleanly.
- **Channel:** held on 9,386 random states.
- **More seeds:** 2,688 further items from seeds 3–50 round-trip.
- **Same results as before:** on the gate's 663 steps, old and new code give the same nodes and
  residuals.

The same reviewer then checked the fixes and found two more defects, each reproduced:
1. **Dead check.** The step code evaluates each residual at 8 probe points, which the kernel
   never does, and it used the kernel's 2,048-bit arithmetic limit for that. A residual with nine
   256-bit denominators passed that limit at a probe, so a nine-step path that the kernel proves
   ended in `limit`. Now a probe value past the limit decides nothing, and the step stays open.
2. **Spelling.** The decoder read many spellings of one action, such as `x0 x0` for `x0 ^ 2`. The
   encoder's spelling could be longer than the input: one 49-token action came back as 70 tokens,
   past the room. Now an action has one spelling, the one `encode_action` writes, and the decoder
   refuses any other. The encoder in turn refuses an action that the decoder would not read back as
   itself, such as one with a term of degree 65.

Rerun on these fixes:
- both dead-check paths close, and the kernel proves them;
- the reviewer's decoder fuzz decoded 1,095 spellings in 60 s, and each one re-encodes to the same
  tokens;
- its `extend` fuzz closed 1,105 paths, and the kernel proved all of them;
- the gate gives the same results apart from timings.

One cost stays as measured: the dead check spends no budget, and on one 41,000-term residual it
took about 0.65 of the time one budget takes.

**Tests.** `python -m unittest discover -s tests/sleb -t .` runs 49 tests on the standard library
alone, in the CI `kernel` job. Fifteen planted bugs each make at least one test fail. Among them
are a missing whole-path check, a limit counted as proved, a kernel refusal reported as
`not_strict`, a decoder that reads past the action's room, and a decoder that reads any spelling.
