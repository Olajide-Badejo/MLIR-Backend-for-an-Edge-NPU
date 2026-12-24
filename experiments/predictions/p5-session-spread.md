<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the session to session spread of the suite on the NPU 5010

- **id:** p5-session-spread
- **written:** 2026-12-23
- **result field:** `metrics.across_sessions.device_us.range_rel`, `metrics.across_sessions.host_us.range_rel`, `metrics.within_session.device_us.iqr_rel_median`, `metrics.bimodality.layers`
- **direction:** session to session spread is larger than run to run spread for device time; host latency spreads more than device time; the bimodal layers are SHAVE layers or layers right after one
- **magnitude bracket:** device session range over the median of session medians: median over the 38 members between 2 and 15 percent, worst member between 10 and 60 percent; host: median over members between 10 and 50 percent, worst between 30 and 150 percent; within session device IQR over median: median over members between 1 and 10 percent
- **answered at:** P5

## Hypothesis

Written before the study ran, at the commit after the harness landed.

**What I had seen when writing this, so the bracket can be judged.** P1's
profile cross-check (`experiments/p1/profile_crosscheck.json`): DPU and DMA
layer times agree to about 1 us between tools, SHAVE layer times are
bimodal (about 6 us or 28 to 40 us), and the mode depends on run history.
P4's suite run: one session of 20 runs per member, medians only. And while
testing the harness, a pilot of two sessions about a minute apart on three
members (`lenet`, `mb_elementwise_mul_c112_h14_channel_f32`,
`mb_qdq_conv_per_tensor_i8`), 60 runs each: device session ranges of about
4, 24 and 13 percent, host ranges of about 34 to 53 percent. The pilot is
not committed and is not part of the study; it is why the device bracket
below is wider than I would have written from P1 alone.

The study: 6 sessions, 15 minutes apart, each a fresh process running every
member once in a shuffled order: 20 warmup runs, then 200 back to back
timed runs in one npu-run process, then a profiled npu-run process of 30
runs on the profiling blob.

1. **Device time spreads more between sessions than within one.** Within a
   session the runs share one graph, one command list and one device state,
   so the IQR of 200 runs is small: a few percent of the median for most
   members. Between sessions each member gets a new process, a new graph
   and wherever the device's clocks and power state happen to be, and the
   pilot shows that moving the median by far more than the IQR. Median
   session range over members between 2 and 15 percent, worst between 10
   and 60 percent.
2. **Host latency spreads more than device time**, because it adds the
   Windows scheduler, the CPU's frequency state and the driver's submission
   path, which the CPU load at session start does not capture. Median
   session range between 10 and 50 percent, worst between 30 and 150.
3. **The bimodal layers are SHAVE layers**, plus a DPU or DMA layer that
   starts right after one (P1's `Subtract_66`), and members without SHAVE
   work show no bimodal layer.
4. **Whole model device time is bimodal for at least one small member with
   SHAVE work**, where a 20 to 30 us mode shift is a large share of the
   total, and is not bimodal for the large trained models, where it is
   lost in the rest.

## What would falsify it

A median device session range below 2 or above 15 percent, or a worst
member outside 10 to 60 percent; a median host session range outside 10 to
50 percent, or a worst outside 30 to 150; a median within session device
IQR outside 1 to 10 percent; a bimodal layer that is neither a SHAVE layer
nor directly after one; no member whose whole model device time is bimodal;
or a large trained model whose device time is.

## How this gets checked

`scripts/variance_study.py summarise` writes `experiments/p5/variance/`,
whose every file names this prediction by `prediction_id` and by the commit
that added it, and whose `summary.json` holds the medians and worst members
over the suite. The answer goes in ADR 0041 and the engineering log, beside
this bracket, each point marked met or not. This file is not edited after
it lands; `test_predictions.py` checks that.
