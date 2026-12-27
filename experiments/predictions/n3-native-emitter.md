<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the native emitter's blob for one convolution on one tile

- **id:** n3-native-emitter
- **written:** 2026-12-27
- **result field:** `experiments/n3/comparison.json` (the emitter's blob against Intel's one-tile reference: sections, descriptor fields, differing bytes outside `info.compiler.hash` and `perf.metrics`) and, after the attended run, `experiments/n3/device-run.json` (outputs and device times of the installed blob, the one-tile reference and the emitter's blob on three seeded inputs), for `mb_conv_c64_h56_k3_f16` (3x3 convolution with bias, 64 to 64 channels, 56x56, FP16, `-O0`, platform 5010, one tile)
- **direction:** closeness: the emitter's blob equals the reference outside the two sections it cannot share; outputs: bitwise equal; timing: emitter over one-tile reference equal, one-tile reference over installed above 1
- **magnitude bracket:** section table equal (37 sections); differing bytes outside the two sections in [0, 2000], point 0; outputs bitwise equal on 3 of 3 seeds; emitter over one-tile time in [0.95, 1.05]; one-tile over installed time in [1.0, 3.0], point 1.5
- **answered at:** N3 (closeness) and the attended device run that follows it (outputs and timing)

## Hypothesis

### What I know when writing this

I am writing this before the emitter exists, so before any blob of it has
been written or compared with anything. What I know:

- Intel's one-tile reference (`experiments/n3/reference-compile.json`):
  the installed compiler with `NPU_TILES=1` gives a 110721 byte blob
  (sha256 `589dcca0...`), deterministic, whose ELF is equal to the
  self-built compiler's one-DPU-group ELF apart from `info.compiler.hash`.
  It has 37 sections, two DPU invariants (an NCE permute of the input
  done as an element-wise add, then the convolution), two variants, ten
  DMAs on two ports, five barriers and four work items.
- The project's ELF writer reproduces 86 Intel blobs byte for byte, so
  any difference in layout will come from what the emitter puts in the
  sections, not from how they are written.
- The emitter will follow the reference's structure (the same tasks, the
  same order, the same memory plan rule), with every value computed from
  a rule of the public sources. Two sections cannot be the same by
  construction: `info.compiler.hash` (the emitter writes its own
  identity, not Intel's source hash) and `perf.metrics` (Intel's comes
  from its cost model's inference time and activity factor; the emitter
  has no cost model and writes the source's values for "no inference
  time": zero ticks and the default activity factor).

### Closeness to the one-tile reference

- **Section table:** the same 37 sections, in the same order, with the
  same types, flags, alignments and sizes. About 70 percent. The likely
  failure is a size: a logical section's size (`program.metadata.cmx`,
  `buffer.CMX_NN.0`) or the metadata section, if a rule I read gives a
  different extent.
- **Descriptor fields:** every field of every DMA, DPU invariant, DPU
  variant, barrier, work item, mapped inference, managed mapped inference
  and NN runtime configuration equal to the reference's. About 45
  percent. Where I expect a miss, in order of likelihood: a DMA field of
  the barrier programming or enqueue DMAs (register addresses and the
  shape of the programming payload), the permute invariant's
  view of the input, and the mapped inference's task storage counts.
- **Bytes:** outside `info.compiler.hash` and `perf.metrics`, the number
  of differing bytes lies in [0, 2000], point estimate 0 (if the field
  prediction holds) and, if it does not, a few dozen bytes concentrated
  in one or two descriptors.
- **Anything the emitter cannot derive from the public sources** will be
  a refusal or a recorded gap, not a guessed value; if a gap blocks a
  whole blob, there will be no emitter blob and the closeness and device
  predictions are unanswered rather than wrong.

### Device outputs (after the attended run)

- The emitter's outputs equal the one-tile reference's bit for bit on all
  three seeds: about 80 percent, conditional on the descriptor prediction
  holding; if fields differ, I still expect bitwise equality when the
  differences are confined to `perf.metrics` and the hash.
- The one-tile reference's outputs equal the installed (three-tile)
  blob's bit for bit: about 85 percent. Each output element is computed by
  one DPU from the same weights and inputs whichever tile computes it; the
  failure I can imagine is a different accumulation split.
- The installed blob's outputs before and after the other two agree with
  each other (they did in N0-C and N2).

### Timing (after the attended run)

- The installed blob's median device time is about 152 microseconds
  (N2's device run).
- The one-tile reference is slower than the installed blob: ratio one-tile
  over installed in [1.0, 3.0], point estimate 1.5. The convolution's
  work moves onto one DPU, but much of the installed blob's time is DMA
  and synchronisation that does not triple.
- The emitter's blob takes the same time as the one-tile reference: ratio
  emitter over one-tile in [0.95, 1.05], point estimate 1.00, because it
  runs the same tasks in the same order with the same barriers.

## What would falsify it

- A section of the emitter's blob that the reference does not have, or the
  other way round, or a different size, type, flag or alignment.
- More than 2000 differing bytes outside `info.compiler.hash` and
  `perf.metrics`, or any differing descriptor field that the comparison
  cannot explain by a stated rule.
- After the attended run: any output of the emitter's blob that is not
  bitwise equal to the one-tile reference's on a seed; an emitter time
  outside [0.95, 1.05] of the one-tile reference's; a one-tile time
  outside [1.0, 3.0] of the installed blob's.
