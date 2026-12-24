<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 41. The variance studies: the NPU's clock ramps, cells warm up by time, and the runs per cell

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P5, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 15 asks how much the NPU's numbers move within a session and
between sessions, how many runs a cell needs, and what the bimodal SHAVE
layer times P1 found are. The P5 brief asks for all 38 members, at least
five sessions over at least an hour, a prediction committed before the
study and answered without edits, and bands for the regression baseline
derived from the measured spread.

## What was measured

**The first study** (`experiments/p5/variance/`, measured at ea61679): six
sessions from 22:15 to 23:34 UTC, each a fresh process running every member
in a shuffled order, 20 warmup runs and 200 timed runs back to back, then a
profiled process of 30 runs. Over the 38 members:

| | Median over members | Worst member |
|---|---|---|
| Device time, session range over the median | 22.6 % | 48.1 % (`mb_depthwise_c144_h56_s2_f32`) |
| Host latency, session range over the median | 59.2 % | 140.8 % (`mb_qdq_matmul_per_channel_i8`) |
| Device time, within session IQR over the median | 10.1 % | 39.3 % (`efficientnet_b0`) |

Those spreads are mostly not noise. Within a session the device time of
the trained models falls through the 200 runs with a lag one
autocorrelation near 1: `resnet18` from about 810 to about 520 us,
`vit_tiny_patch16_224` from about 2220 to about 960 us. The small members
switch between levels for long stretches instead
(`mb_elementwise_add_c64_h56_f32` between about 88 and 142 us).

**The clock ramp** (`experiments/p5/clock_ramp.json`,
`scripts/clock_ramp.py`): every member from idle, no warmup, for about four
seconds of back to back runs. Device time falls to about half and then
holds: `resnet18` from 812 to 418 us, `vit_tiny_patch16_224` 2217 to 964,
`lenet` 59 to 32. Every member is within 5 percent of its steady level
after 300 to 700 ms; 8 small members keep moving between levels after
that, with more than 20 percent of the later 100 ms windows outside the
band. The first study's 200 runs took between about 30 and 300 ms, so it
sampled the ramp, at a point that depended on the member's length. This is
consistent with the NPU raising its clock under sustained load; the clock
itself is not observable here without an install, so the mechanism is not
claimed.

**The second study** (`experiments/p5/variance-steady/`): the same, with
20 warmup runs and then 2000 ms of back to back runs (`npu-run
--warmup-ms`), about three times the slowest settling time.

Six sessions from 00:05 to 01:26 UTC, measured at 0513032:

| | Median over members | Worst member |
|---|---|---|
| Device time, session range over the median | 10.8 % | 51.6 % (`mb_qdq_matmul_per_channel_i8`) |
| Host latency, session range over the median | 24.2 % | 62.1 % (`mb_conv_c24_h56_k1_f16`) |
| Device time, within session IQR over the median | 2.3 % | 27.4 % (`mb_qdq_conv_per_tensor_i8`) |

Every member is faster than in the first study: about half for the small
ones (`lenet` 70.3 to 33.2 us), 16 to 51 percent for the trained models
(`resnet18` 671.9 to 440.6 us, `vit_tiny_patch16_224` 1174.7 to 985.4). The trained models now hold still:
within a session their IQR is 0.25 to 0.55 percent of the median, and
their session range 2.9 to 10.6 percent. The small members do not: their
device time still switches between levels, within a session for some
(`mb_qdq_conv_per_tensor_i8`, IQR 27 percent) and between sessions for
others (`mb_qdq_matmul_per_channel_i8`, range 52 percent), as the clock
ramp's windows after settling showed.

## The predictions, answered

`p5-session-spread` (committed at ea61679, before the first study):

| Point | Predicted | Measured | |
|---|---|---|---|
| Device session range, median over members | 2 to 15 % | 22.6 % | not met |
| Device session range, worst | 10 to 60 % | 48.1 % | met |
| Host session range, median | 10 to 50 % | 59.2 % | not met |
| Host session range, worst | 30 to 150 % | 140.8 % | met |
| Within session device IQR, median | 1 to 10 % | 10.1 % | not met (just) |
| Device spreads more between sessions than within | | true for 33 members, false for the 5 trained models | met for the suite, not for the trained models |
| Host spreads more than device | | 37 of 38 members | met |
| Bimodal layers are SHAVE or right after one | | of 250 bimodal layers at the settled clock, 198 are DPU layers and 135 of those start after another DPU layer (`experiments/p5/shave_modes.json`) | not met |
| Whole model device time bimodal for a small member with SHAVE work | | every member has at least one bimodal session | met, for another reason |
| Not bimodal for the large trained models | | all five have a bimodal session; `mobilenet_v2` and `mobilenet_v3_small` pooled | not met |

The hypothesis behind the device brackets was wrong: it took the IQR of
200 back to back runs to be noise around a fixed device state, and
expected the sessions to differ by where that state happened to be. The
state was moving during every session. The bimodality points are met or
missed for the same reason: the split the test finds in whole model time
is the clock's, not a SHAVE mode's. The layer point is answered from
`experiments/p5/shave_modes.json`, not from the first study's profile,
which mixed layers (D-0086).

`p5-steady-spread` (committed at 4b93f57, after the first study and the
clock ramp, before the second study):

| Point | Predicted | Measured | |
|---|---|---|---|
| Every member faster than in the first study | | 38 of 38 | met |
| Within session device IQR, median | 0.5 to 4 % | 2.3 % | met |
| Device session range, median | 1 to 6 % | 10.8 % | not met |
| Device session range, worst | 3 to 25 % | 51.6 % | not met |
| Host session range, median | 5 to 40 % | 24.2 % | met |
| Host session range, worst | 15 to 120 % | 62.1 % | met |
| Host median range above device median range | | 24.2 against 10.8 % | met |
| Median of session medians within 5 % of the clock ramp's level | at least 34 of 38 | 33 of 38 | not met (just) |

The settled clock fixed the within session spread and the trained
models, as predicted. The between session brackets assumed the small
members' level switching was a few percent; between sessions it is not.

## Decision

1. **Every latency cell warms up by time**: 20 runs, then back to back
   until 2000 ms have passed, then the timed runs, in one npu-run process
   (`--warmup-ms`, ADR 0040). The numbers are those of a busy NPU; the
   README says so, and that an inference on an idle NPU is slower.
2. **The regression baseline and the README come from the second study.**
   The first stays committed as the finding that made the warmup.
3. **Runs per cell.** 200 timed runs, the studies' count. By the rule
   in `scripts/variance_study.py` (the smallest N of 10, 20, 50, 100 and 200
   whose worst session's 95 percent interval of the median is at most half
   the largest session deviation), the second study needs 10 device runs
   for 20 members and at most 100 for any other, except three
   (`conv_bn_relu_stack`, `mb_qdq_conv_per_channel_i8`, `resnet_block`)
   whose within session spread is wider than their session to session
   spread at every N, so more runs cannot narrow their band. Host latency
   needs 100 runs for five members and 200 for `resnet_block`, with no
   answer for `efficientnet_b0` and `inception_block` for the same reason.
   200 covers every member that has an answer, and the bands were derived
   at 200.
4. **Bands** (`npu_bench.bands`, applied to the second study): centre, the
   median of the six session medians; half width, the largest of twice the
   largest session deviation, 2 percent of the centre, and 1 us of device
   time or 10 us of host latency. Twice the largest deviation because six
   sessions are few: the next one can fall outside the six by about as much
   again. The floors keep a band from being narrower than the clock's
   resolution and the scheduler's jitter where six sessions happened to
   agree.
   **A timing regression needs two sessions.** The first full check of
   the unchanged tree against these bands put two of 38 members outside
   one: `mb_conv_c64_h56_k3_f16` on host latency (113.6 us against
   82.6 to 102.6) and `mb_elementwise_mul_c112_h14_channel_f32` on device
   time (45.0 us against 28.1 to 36.4). Six sessions undersample the small
   members' switching between clock levels. So a member outside a band on
   timing alone is measured once more in a fresh session, and the
   regression stands only if the same metric is outside its band again
   (`npu_bench.bands.confirm`). A real slowdown moves every session; a
   level switch does not repeat on cue. Correctness stays exact, and is
   never re-run.
   **Amended by ADR 0044:** the bands of six sessions on one evening were
   still left by single check sessions on four different members, so a
   band robustness study added eight sessions under recorded cold and
   warm conditions, and the bands are now derived, with this rule
   unchanged, from all 14.
5. **Bimodality** is reported, not acted on. The survey at the settled clock
   (`scripts/shave_modes.py`) finds 250 bimodal layers in 34 members: 198
   DPU, 27 SHAVE (of the suite's 51 SHAVE layers) and 25 DMA, so P1's two
   SHAVE speeds were the clock state seen through short layers. Run
   history decides the mode: with no warmup or the first study's 20 runs
   every bimodal layer is in its slow mode, after 2000 ms of back to back
   work about a quarter of runs are, and an idle gap of 1 ms or more before
   each run puts 93 to 100 percent back in it, with whole model device time
   2.7 to 3.2 times the settled time, slower than from idle. A cost model
   in a later phase has to model the clock state, not a per layer
   constant.

## Consequences

- A comparison between two cells (an optimisation in P6, a driver update)
  is between settled clocks; a cell that does not record `warmup_ms` is
  not comparable with one that does.
- The profile of the first study is not usable per layer (D-0086); the
  layer question was answered by `scripts/shave_modes.py`.
- A latency an application sees from an idle NPU is the clock ramp's first
  runs, not these numbers. If a later phase needs it, it is its own cell
  kind, measured from idle on purpose.
