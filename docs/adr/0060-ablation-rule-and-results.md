<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 60. The P8 ablation: what counts as a gain, and what each pass gained

- **Status:** Accepted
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

All from `experiments/p8/ablation/summary.json` (two sessions, s1 and
s2). Device time ratio of the variant to its baseline, the two session
ratios, and the verdict.

| Member | Comparison | Ratio | s1, s2 | Verdict |
| --- | --- | --- | --- | --- |
| resnet18 | O2 vs O0 | 0.596 | 0.616, 0.578 | gain |
| resnet18 | quantize | 0.575 | 0.576, 0.574 | gain |
| mobilenet_v2 | O2 vs O0 | 0.727 | 0.732, 0.723 | gain |
| mobilenet_v2 | quantize | 0.712 | 0.698, 0.725 | gain |
| mobilenet_v3_small | O2 vs O0 | 0.832 | 0.861, 0.804 | gain |
| mobilenet_v3_small | quantize | 0.832 | 0.841, 0.823 | gain |
| mobilenet_v3_small | fold | 0.938 | 0.943, 0.932 | gain |
| efficientnet_b0 | O2 vs O0 | 0.876 | 0.875, 0.877 | gain |
| efficientnet_b0 | quantize | 0.862 | 0.848, 0.876 | gain |
| efficientnet_b0 | mixed precision | 1.010 | 1.007, 1.014 | no change |
| depthwise_separable | O2 vs O0 | 0.960 | 0.963, 0.956 | gain |
| depthwise_separable | quantize | 0.954 | 0.952, 0.955 | gain |
| lenet | O2 vs O0 | 1.021 | 1.022, 1.020 | no change |
| lenet | quantize | 1.000 | 0.975, 1.026 | no change |
| lenet_batched | O2 vs O0 | 1.398 | 1.707, 1.099 | no change |
| lenet_batched | quantize | 1.362 | 1.610, 1.106 | loss |
| resnet_block | O2 vs O0 | 0.956 | 1.028, 0.899 | no change |
| resnet_block | quantize | 1.095 | 1.044, 1.147 | loss |
| inception_block | O2 vs O0 | 1.159 | 1.126, 1.193 | loss |
| inception_block | quantize | 1.166 | 1.128, 1.205 | loss |
| conv_bn_relu_stack | O1 vs O0 | 1.114 | 1.210, 1.018 | no change |
| conv_bn_relu_stack | O2 vs O0 | 1.003 | 1.000, 1.006 | no change |
| conv_bn_relu_stack | quantize | 0.937 | 0.961, 0.915 | gain |
| dilated_stack | O2 vs O0 | 0.999 | 1.007, 0.990 | no change |
| dilated_stack | quantize | 1.038 | 1.083, 0.993 | no change |

Every other comparison (ViT-Tiny and the microbenchmarks at every level,
and O1 against O0 for 37 members) is "no change: the same blob".
`mobilenet_v3_small` has no mixed precision comparison: its
`O2-no-mixed-precision` build fails the guard (D-0099; its pair is in
the blob, inert on the device at the guard's inputs, D-0100), so it has
no latency.

**What stays.** Quantization stays (what -O2 is); it gains on the four
trained CNNs and two synthetic members and loses on `lenet_batched`,
`resnet_block` and `inception_block`, small graphs whose device time is
30 to 75 us. The profiles do not show the cause (the only layer they add
is one FakeQuantize of about 0.3 us on the DPU), so the losses are
reported as measured, not explained.
The hard sigmoid fold stays (gain and profile, ADR 0058). Mixed precision
stays for `efficientnet_b0` and `mobilenet_v3_small` by accuracy (ADR
0057); its device time cost on `efficientnet_b0` is no change beyond the
overlap. The hygiene stays (ADR 0056).

**The null control.** Applied to the 91 comparisons of two measurements
of one blob, the rule calls a change in 15, all on microbenchmarks
(`mb_conv`, `mb_depthwise`, `mb_elementwise_add`, `mb_matmul`,
`mb_pooling_avg` and `mb_qdq` members, device times of 31 to 96 us). On
those members the rule is liberal: two sessions' intervals of one blob do
not always overlap, so a verdict on a microbenchmark needs more than this
rule. No P8 conclusion rests on a microbenchmark comparison: -O2 changes
no microbenchmark's blob. The trained and synthetic members, where every
kept verdict sits, have no false change in the control. A rule built on
the P5 bands instead of the session intervals (deliverable 6 of the
brief) was cut for time; the control is the evidence for it.

**The predictions** (`p8-o2-latency`): O2 against O0, 10 of 11 met
(`lenet_batched` missed); quantize, 9 of 11 met (`lenet_batched` and
`conv_bn_relu_stack` missed). The claim that no synthetic member gains
is wrong for `depthwise_separable` (4 percent).
