<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 60. The P8 ablation: what counts as a gain, and what each pass gained

- **Status:** Proposed
- **Date:** 2026-12-25
- **Phase:** P8, release 3.0.0
- **Diataxis type:** explanation

## Context

Law 4: a pass's gain is a leave one out ablation with the compiler, its
type, the driver and OpenVINO fixed, reported as distributions with
intervals and their overlap, and a pass that shows no gain beyond the
overlap is reported as no gain and stays or goes by a stated rule.

## Decision

**What is compared.** Every member at `O0`, `O1` and `O2`, each built
with the member's compiler type at every level (ADR 0054: DRIVER for
`mobilenet_v3_small` and `efficientnet_b0`, PLUGIN otherwise), and the
leave one out variants of -O2 where they change the module:
`O2-no-quantize` for the eleven members -O2 quantizes,
`O2-no-fold-hard-sigmoid` for `mobilenet_v3_small` (the only member the
fold changes), and `O2-no-mixed-precision` for each member whose policy
is not empty. Levels whose blobs are byte identical are measured anyway:
the comparison's verdict is "no change: the same blob" by construction,
and the rule's own answer on the two measurements of one blob is kept
beside it as the rule's null control.

**How.** The P5 protocol (ADR 0041): `run_benchmarks.py latency
--warmup-ms 2000` with a seeded random cell order inside each variant,
two sessions, from a clean worktree at one commit, every cell with its
manifest and profile. Session 1 runs the variants in the order `O0`,
`O1`, `O2`, then the leave one out variants; session 2 runs them in the
reverse order, so that a drift over a session cannot pass for a level
effect in both. `scripts/ablation.py` reads the cells and writes
`experiments/p8/ablation/summary.json`.

**The verdict rule, fixed before any cell.** For one metric (device time
or host latency), a variant's envelope is the span from the lowest 95
percent interval bound of its two sessions to the highest. The variant
is a **gain** against its baseline only if the two envelopes do not
overlap and both sessions' median ratios are below 1; a **loss** if they
do not overlap and both are above 1; otherwise **no change beyond the
overlap**. Device time decides; host latency is reported beside it.

**What stays, fixed before any cell.**
- **Quantization** is what -O2 is (spec Section 13), so it stays; its
  device time is reported member by member, losses included, and its
  accuracy in ADR 0057 and the accuracy table.
- **The hard sigmoid fold** stays only if `mobilenet_v3_small` shows a
  device time gain for `O2` against `O2-no-fold-hard-sigmoid` and its
  profile shows the `HSigmoid` layers gone from SHAVE. Otherwise it is
  removed from -O2 (brief, Section 5).
- **Mixed precision** stays per member by the acceptance step of ADR
  0057, which is about accuracy; its device time cost is reported.
- **The -O1 hygiene** stays whatever its device time: it is kept for what
  it does to the module (fewer ops for the reference interpreter and the
  lowering), and a loss would be reported as a finding against it.

## Results

To be filled.
