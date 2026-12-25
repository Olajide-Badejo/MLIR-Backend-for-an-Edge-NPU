<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: CPU partitioning pays only as whole model placement, never for a subgraph

- **id:** p8-cpu-partition
- **written:** 2026-12-25
- **result field:** in `experiments/p8/cpu/summary.json`: per member, the CPU host latency median against the NPU -O0 host latency median of the P8 sessions; `cpu_faster_members`; and the CPU median of one ScaledDotProductAttention at ViT-Tiny's shape (`attention`) against the smallest NPU host latency of any member
- **direction:** The CPU runs a whole small model faster than the NPU's host latency for the small synthetic CNNs and the elementwise microbenchmarks, because the NPU's fixed cost of a request (about 40 to 100 us between host latency and device time) exceeds their whole CPU time. The NPU is faster for the four trained CNNs, ViT-Tiny and the convolution, depthwise and matrix product microbenchmarks. Moving ViT-Tiny's attention to the CPU would cost more in crossings than its SHAVE time
- **magnitude bracket:** `cpu_faster_members`: between 8 and 20 of the 38 members, including at least five of the seven synthetic CNNs and none of the four trained CNNs or ViT-Tiny. CPU over NPU host latency: at least 3 for every trained CNN and for ViT-Tiny. One attention layer on the CPU: a median between 20 and 300 us, which is more than a third of the smallest NPU host latency (about 62 us), so twelve layers moved out and back (24 crossings at no less than that fixed cost) would add more than ViT-Tiny's whole NPU host latency of about 1077 us
- **answered at:** P8

## Hypothesis

I am writing this before any CPU timing. What I know:
- The NPU's host latency in this phase's regression check (cold, 2026-12-25)
  is never below 62 us (`depthwise_separable`), even for members whose
  device time is 24 us. The difference, 38 to 106 us, is the cost of a
  request: submission, the wait and the copy back. Any partition that
  sends a tensor from the NPU to the CPU and back pays this twice, or at
  least the synchronization part of it.
- ViT-Tiny's SHAVE layers are its 12 ScaledDotProductAttention layers
  (131 us of SHAVE busy time each, P6 profile) and 25 normalizations.
  Its NPU host latency is 1077 us for the whole model.
- The CPU is a 16 thread laptop part; OpenVINO's CPU plugin at the
  LATENCY hint runs a tiny convolution network such as LeNet in tens of
  microseconds, but a ResNet-18 at 224 by 224 (1.8 GMAC) in milliseconds.

So the only placement that can win is a whole small model on the CPU,
which is a deployment choice and not a compiler partition: it needs no
machinery in this project beyond running the IR on another device. A
subgraph partition of the one member with substantial SHAVE work loses
by construction.

## What would falsify it

A count of CPU faster members outside 8 to 20, a trained CNN or ViT-Tiny
for which the CPU is less than 3 times slower, or an attention layer
whose CPU time is so small (under 20 us) that 24 crossings could be
cheaper than the SHAVE time they replace.

## How this gets checked

`scripts/cpu_partition.py measure --prediction p8-cpu-partition` on AC
power, nothing else on the machine, from a clean worktree at a commit that
descends from this one; then `scripts/cpu_partition.py summary` against the
-O0 latency cells of the P8 ablation. The answer goes in ADR 0061 and the
engineering log. This file is not edited after it lands.
