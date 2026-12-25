<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 61. CPU partitioning: measured, and not built

- **Status:** Accepted
- **Date:** 2026-12-25
- **Phase:** P8, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 13 lets -O2 place part of a model on the CPU where
measurement shows the CPU faster, and the brief makes it the first piece
to cut if effort runs short, with an ADR finding either way. A partition
only pays if the CPU's time for a subgraph plus the cost of moving its
tensors out of the NPU and back is less than the NPU's time for it.

## Decision

**What was measured** (`scripts/cpu_partition.py`, prediction
`p8-cpu-partition` committed first):
- every member's whole -O0 IR on OpenVINO's CPU plugin at the LATENCY
  hint, 20 warmup runs, 2000 ms of warmup, then 200 timed runs, against
  the member's NPU -O0 host latency from the two P8 ablation sessions;
- one ScaledDotProductAttention layer at ViT-Tiny's shape, f32, on the
  CPU, against the SHAVE busy time of the same layer in ViT-Tiny's NPU
  profile and against the smallest NPU host latency, the floor of what
  one NPU request costs.

**No partitioning machinery is built.** The finding is below.

## Results

From `experiments/p8/cpu/summary.json`.

**Whole members.** 9 of the 38 are faster on the CPU than on the NPU:
all 7 synthetic members (CPU over NPU host latency 0.52 to 0.77) and
both `mb_elementwise_mul` microbenchmarks (0.77 and 0.88). Every one of
them runs in under 100 us on the NPU, close to the smallest NPU host
latency measured, 69.85 us: what makes them slower on the NPU is the
cost of one request, not the work. The trained models are 3 to 11 times
faster on the NPU: `resnet18` 10.99, `mobilenet_v2` 5.73,
`mobilenet_v3_small` 3.04, `efficientnet_b0` 7.46, ViT-Tiny 7.71. The
`mb_elementwise_add` microbenchmarks are faster on the NPU (1.49 and
2.55).

**One attention layer.** 315.75 us on the CPU, against a median of
126.31 us of SHAVE busy time for one attention layer on the NPU (the
median over ViT-Tiny's 12 attention layers in the two sessions' profiles,
24 values). Moving it alone to the CPU would cost more than twice its NPU
time before any transfer, and each move out and back would add a request
of about 70 us at least.

**Finding.** No subgraph of any member is a candidate for the CPU: the
subgraphs that run on SHAVE are faster there than on the CPU, and the
only members the CPU wins are whole small graphs that a user would not
send to the NPU. Placing a whole small model on the CPU is a deployment
choice, not a compiler pass, and needs no machinery here.

**The prediction** (`p8-cpu-partition`): CPU faster for 8 to 20
members, met (9); the trained CNNs and ViT at least 3 times faster on
the NPU, met; the attention layer's CPU time inside 20 to 300 us,
missed (315.75, higher, so the conclusion holds more strongly); every
elementwise microbenchmark faster on the CPU, partly wrong (the adds are
faster on the NPU).
