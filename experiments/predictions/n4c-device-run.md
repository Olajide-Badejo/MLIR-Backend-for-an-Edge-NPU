<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the second attended run of N4, after D-0113's fix

- **id:** n4c-device-run
- **written:** 2026-12-27
- **result field:** `experiments/n4/fixed-blobs.json` (the writer's blobs after D-0113's fix against N4's, by byte and by decoded field, and N4's validator on both), `experiments/n4/comparison-n4c.json` (the fixed blobs against Intel's references) and, after the attended run, `experiments/n4/device-run-2.json` (outputs and device times of the installed blobs, Intel's one-tile reference, the writer's one-tile blob and its two fixed three-tile blobs on three seeded inputs), for `resnet_block` on one and three tiles and `mb_conv_c64_h56_k3_f16` on three, FP16 inside, `-O0`, platform 5010
- **direction:** structure: the fixed blobs differ from N4's only in the variants' IDU workload sizes; device: no device failure on any of the 24 calls; the 12 calls that ran in N4-C give the same outputs bit for bit; `mb_conv` on three tiles bitwise equal to the installed blob; `resnet_block` on three tiles bitwise equal to the writer's one-tile blob; timing: brackets below
- **magnitude bracket:** fields changed: 3 in `mb_conv` on three tiles (19, 18, 19 to 20, 20, 20), 6 in `resnet_block` on three tiles, 0 on one tile; outputs bitwise or within tolerance on 3 of 3 seeds as stated; `mb_conv` fixed three-tile blob over installed time in [0.6, 1.5], point 1.0; `resnet_block` one-tile writer blob over installed in [0.7, 0.95], point 0.81; `resnet_block` fixed three-tile blob over the writer's one-tile blob in [0.9, 1.6], point 1.2
- **answered at:** N4-C (structure, before the run) and the attended run that follows it (outputs and timing)

## Hypothesis

### What I know when writing this

- N4-C's attended run (`experiments/n4/device-run.json`, f392fa3b,
  committed unedited) completed 12 of 24 calls and lost the device on the
  13th, the writer's `mb_conv` on three tiles (189463a6), seed 20261223:
  `zeEventHostSynchronize` in npu-run's graph execution returned
  `ZE_RESULT_ERROR_DEVICE_LOST` after about 61 s. The device recovered
  without intervention and the health check passed.
- The 12 completed calls (`experiments/n4/device-run-partial-eval.json`):
  every output within the FP16 tolerance of the reference interpreter;
  Intel's one-tile reference bit for bit equal to the installed blob; the
  writer's one-tile blob (2059872b) within tolerance of both, at most
  0.00048828125 apart; device time medians: installed `resnet_block` 45.2
  us, installed `mb_conv` 113.3 us, the one-tile reference 36.4 us, the
  writer's one-tile blob 36.5 us (0.807 of the installed blob).
- The fault (D-0113): the writer wrote each variant's IDU workload as its
  output band, where the public rule makes it the input range the output
  needs, clipped to the input. On three tiles each convolution read fewer
  rows than its output needs. The fix is committed (1ab2908): N4's
  validator now checks the rule and fails on 189463a6 and 7fc840d4, and
  passes on 32 Intel blob files.
- What I have seen of the fixed blobs before writing this: only that the
  writer's tests (`test/Python/test_n4_native_compile.py`, run while
  making the fix) found the two three-tile blobs' sha256 changed and the
  one-tile blob and N3's blob (5e0263b9) unchanged. I have not decoded,
  validated or compared the fixed suite blobs; the structure below
  follows from the fix's design, not from looking.

### Structure (before the run)

- `mb_conv_c64_h56_k3_f16` on three tiles: the same 118,784 bytes as
  189463a6 except `workload_size0.workload_size_y` of each tile's
  convolution variant (`task.dpu.variant.t.0[1]`): 19, 18 and 19 become
  20, 20 and 20 (the bands' 20 input rows). Three decoded fields, nothing
  else. About 90 percent (a miss would be a field I did not foresee, for
  instance a relocation or a hash of the content).
- `resnet_block` on three tiles: the same 57,344 bytes as 7fc840d4
  except the same field of both convolutions on each tile: 3 and 2
  become 4 and 3 on tile 0, 4 and 2 become 6 and 4 on tile 1, 5 and 4
  become 6 and 5 on tile 2. Six fields. About 90 percent.
- `resnet_block` on one tile: 2059872b, unchanged. N3's blob: 5e0263b9.
- Both fixed blobs pass every check of N4's validator, including
  `idu_workloads`; their comparison with Intel's references keeps the
  verdict "explained" and the structure counts of N4 (sections, tasks,
  DMAs, barriers).

### Device outputs (after the attended run)

The run order is N4-C's: the installed blobs, Intel's one-tile reference,
the writer's one-tile blob, the fixed `mb_conv` on three tiles, the fixed
`resnet_block` on three tiles, the installed blobs again; 24 calls.

- No device failure on any call: about 80 percent. The fix changes only
  the fields D-0113 names, and every other mechanism of the three-tile
  blobs was compared with Intel's three-tile blobs and found equal or
  harmless; the risk is a second fault that neither the comparison nor
  the validator sees.
- The 12 calls that ran in N4-C (installed blobs before, the one-tile
  reference, the writer's one-tile blob) give outputs whose sha256 are
  the ones the partial record holds, seed for seed: about 90 percent
  (the same blobs on the same inputs; every call of N4-C gave equal
  outputs in its two timed runs).
- `mb_conv` on three tiles, fixed: bit for bit equal to the installed
  blob on all three seeds, about 75 percent if it runs. A height split
  does not change any output element's accumulation, and N3's one-tile
  blob was bit for bit equal to the installed blob.
- `resnet_block` on three tiles, fixed: bit for bit equal to the writer's
  one-tile blob on all three seeds, about 80 percent if it runs (the
  same tasks on bands of rows), and within tolerance of the reference
  interpreter.
- Every output within the FP16 tolerance of the reference interpreter,
  and the installed blobs' outputs before and after the others equal:
  about 90 percent if nothing fails.
- If the fixed `mb_conv` blob runs, the IDU workload was the cause of
  N4-C's device loss: it is the only change. If it loses the device
  again, D-0113 was not the whole cause, and npu-run's wait returns
  `ZE_RESULT_ERROR_DEVICE_LOST` after about 60 s again, not a timeout
  after 10 s.

No diagnostic blob is proposed: the fault is located by a cited rule,
and the fixed `mb_conv` blob differs from the one that lost the device in
three fields only, which makes it the experiment.

### Timing (after the attended run)

- `mb_conv`: the fixed three-tile blob over the installed blob in
  [0.6, 1.5], point 1.0. N3's one-tile blob took about 143 us against the
  installed blob's 113 (N3-C), so the time is mostly DMA; three tiles
  divide the convolution, the input bands overlap by 7 percent, and Intel
  spills to DDR where the writer does not.
- `resnet_block`: the writer's one-tile blob over the installed blob in
  [0.7, 0.95], point 0.81 (N4-C measured 0.807 on the runs before).
- `resnet_block`: the fixed three-tile blob over the writer's one-tile
  blob in [0.9, 1.6], point 1.2: Intel's three-tile blob over its
  one-tile blob was 1.24 in N4-C (45.2 against 36.4 us), and the writer's
  three-tile plan also has three times the fetches and enqueues for work
  too small to gain from three DPUs.

## What would falsify it

- Before the run: a fixed blob that differs from N4's in any field other
  than those listed, or in size; the one-tile blob or N3's blob changed;
  a fixed blob that fails N4's validator; an unexplained difference from
  Intel's references.
- After the run: a device failure on any call; an output of a blob that
  ran in N4-C whose sha256 is not the partial record's; an `mb_conv`
  output not bit for bit equal to the installed blob's on a seed; a
  three-tile `resnet_block` output not bit for bit equal to the one-tile
  blob's; any output outside tolerance; installed runs before and after
  that differ; any time ratio outside its bracket.
