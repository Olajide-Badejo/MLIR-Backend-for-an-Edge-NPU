<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the native emitter on a network and on three tiles

- **id:** n4-multi-tile-network
- **written:** 2026-12-27
- **result field:** `experiments/n4/comparison.json` (the emitter's three blobs against Intel's references by structure and by field: sections, tasks per tile, DMAs, barriers, the program records) and, after the attended run, `experiments/n4/device-run.json` (outputs and device times of the installed blobs, the references and the emitter's blobs on three seeded inputs), for `resnet_block` on one tile (Stage C) and on three (Stage E) and `mb_conv_c64_h56_k3_f16` on three (Stage D), FP16 inside, `-O0`, platform 5010
- **direction:** structure: the emitter's plans differ from Intel's in the ways listed below and nowhere else; outputs: mb_conv on three tiles bitwise equal to the installed blob, resnet_block within tolerance of Intel's and bitwise equal between the emitter's one-tile and three-tile blobs; timing: brackets below
- **magnitude bracket:** sections: Stage C 36, Stage D 45, Stage E 44; DPU tasks per tile: C 4, D 2, E 4; DMAs: C 13, D 24, E 29; barriers: C 8, D 11, E 18; outputs bitwise or within tolerance on 3 of 3 seeds as stated; mb_conv emitter over installed time in [0.6, 1.5], point 0.9; resnet_block one-tile emitter over installed in [0.7, 2.0], point 1.1; resnet_block three-tile emitter over one-tile emitter in [0.8, 1.5], point 1.05
- **answered at:** N4 (structure) and the attended device run that follows it (outputs and timing)

## Hypothesis

### What I know when writing this

I am writing this before the program writer exists, so before any blob of
it has been written or compared with anything. What I know
(`experiments/n4/reference.json`):

- Intel's `resnet_block` with `NPU_TILES=1` is 36993 bytes (12cba852),
  four DPU tasks on tile 0 (an NCE permute of the eight channel input,
  the first convolution with ReLU, the second writing NCHW super-dense, an
  elementwise add with ReLU writing FP32), ten DMAs with one FP32 to FP16
  conversion, seven barriers. Intel folds the channel multiply into the
  second convolution's weights. The self-built compiler at the pinned
  revision plans it differently (five tasks), so this reference is not
  reproduced by the self-built compiler as N3's was.
- Intel's default `resnet_block` (909b8b43) and `mb_conv` (b4bea113) use
  three tiles, t=3, 768 bytes of barrier programming (48 barriers),
  `MMI_dpu_used` 7, two NN runtime stacks per tile, weights broadcast to
  all tiles; `mb_conv` splits the permute's flat view across tiles and
  spills to DDR between the permute and the convolution.
- N3's blob for `mb_conv` on one tile equals Intel's one-tile reference
  and ran on the device with outputs equal to the installed three-tile
  blob's (`experiments/n3/device-run.json`).

### The emitter's plans (what the comparison will find)

The plans are the emitter's own, written from the rules of
docs/HARDWARE_NOTES.md (PLAN-12 to PLAN-20), not Intel's:

- **Stage C, `resnet_block` on one tile.** The FP32 input converted to an
  FP16 DDR copy by one conversion DMA; the copy's eight channels moved to
  CMX next to eight zero channels (a DMA from a zero constant), so that
  the NCE permute of N3 (PLAN-07) makes a sixteen channel NHWC tensor; the
  first convolution with ReLU (PLAN-13), weights zero-padded to sixteen
  input and output channels; the second convolution writing NCHW
  super-dense (PLAN-08) with the multiply as the weight table's scale
  (PLAN-14); a copy of the input rows for the residual; the elementwise
  add with ReLU writing FP32 on the flat view of the first eight channels
  (PLAN-15); the output in two halves, one per DMA port. 13 DMAs, 4 DPU
  tasks, 8 barriers (none reused), 36 sections.
- **Stage D, `mb_conv` on three tiles.** Output rows 0 to 18, 19 to 36
  and 37 to 55, each tile permuting and convolving its own 20 row input
  band (PLAN-20); weights broadcast once; input and output bands in two
  channel halves per tile, one per port. 24 DMAs, 2 DPU tasks a tile, 11
  barriers, 45 sections.
- **Stage E, `resnet_block` on three tiles.** Output rows 0 to 1, 2 to 3
  and 4 to 7 (the elementwise view needs an even band of eight wide
  rows), each tile with its own input band widened by both
  convolutions' halos; one conversion DMA for all. 29 DMAs, 4 DPU tasks a
  tile, 18 barriers, 44 sections.

About 75 percent that all three blobs have exactly these counts; the
likely miss is a relocation section more or less than I count.

### Closeness to Intel's blobs

The plans differ, so the blobs are not byte-comparable as N3's was. Every
field of a record both blobs hold by the same rule (the program records'
fixed values, the MMI masks, the stacks, the compatibility string, the
barrier programming DMA's shape, the PPE values of a ReLU and of an FP32
elementwise add, the conversion DMA's mode) will be equal: about 70
percent. Fields that differ will be addresses, counts and barrier
numbers of the different plan, the MPE mode (Intel picks CUBOID_16x16 for
the network's convolutions by its cost model, the emitter keeps N3's
CUBOID_8x16), and `perf.metrics` and `info.compiler.hash` as in N3.
D-0109 (the cost model's DMA split) stays open: the emitter splits by
its own rule and does not claim Intel's.

### Device outputs (after the attended run)

- `mb_conv` on three tiles: bitwise equal to the installed blob's on all
  three seeds, about 75 percent. A height split does not change any
  output element's accumulation, and N3 was bitwise equal on one tile.
- `resnet_block` on one tile: within the project's FP16 tolerance of the
  one-tile reference on all three seeds, about 70 percent; not bitwise,
  because Intel folds the multiply into FP16 weights and the emitter
  applies it in the PPE's FP32 scale.
- `resnet_block` on three tiles: bitwise equal to the emitter's one-tile
  blob on all three seeds, about 80 percent (the same tasks on bands of
  rows), and within tolerance of the installed blob.
- The installed blobs' outputs before and after the others agree.

### Timing (after the attended run)

- `mb_conv`: the emitter's three-tile blob over the installed blob in
  [0.6, 1.5], point 0.9: each tile has a third of the convolution and no
  DDR spill, but its 20 row bands overlap.
- `resnet_block`: the emitter's one-tile blob over the installed blob
  (P4: 44.2 microseconds) in [0.7, 2.0], point 1.1: the tensors are 1 KiB
  and the time is mostly DMA and synchronisation.
- `resnet_block`: the emitter's three-tile blob over its one-tile blob in
  [0.8, 1.5], point 1.05: three times the fetches and enqueues for work
  too small to gain from three DPUs.

## What would falsify it

- A section, task, DMA or barrier count other than the brackets above.
- A field of a record both blobs hold by the same rule that differs, with
  no rule to explain it.
- After the attended run: an `mb_conv` output not bitwise equal to the
  installed blob's on a seed; a `resnet_block` output outside the
  tolerance of Intel's one-tile reference; a three-tile `resnet_block`
  output not bitwise equal to the one-tile emitter's; any time ratio
  outside its bracket; a device failure on any emitter blob.
