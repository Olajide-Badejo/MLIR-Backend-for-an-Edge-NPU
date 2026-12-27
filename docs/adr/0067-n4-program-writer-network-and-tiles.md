<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 67. N4: the program writer covers a small network and the 5010's three tiles

- **Status:** Accepted (2026-12-27)
- **Date:** 2026-12-27
- **Phase:** N4, Option 2 (3.x line)
- **Diataxis type:** explanation

## Context

N3 (ADR 0066) writes one FP16 convolution for one tile, on Intel's own
plan for that layer, and its blob ran on the NPU with outputs equal to
Intel's. N4 is the next step of spec Section 19: several layers, several
tiles (the NPU 5010 has three, `DPU_GROUPS_3`), the barriers between
them, and a small network. The constraints are N3's: no reverse
engineering (a blob may check a value but never supply one), nothing on
the NPU without the owner's approval of each blob's sha256, and the
default compile path byte for byte as it is. N3's blob for the reference
layer must also stay as it is.

Two things change from N3. Intel's plan for a network or for three tiles
is not a plan this project can follow from public rules: at three tiles
Intel's compiler splits the NCE permute's flat view across the tiles,
spills to DDR between tasks, writes halo regions into the neighbouring
tiles and splits tasks into several workloads, all choices of its cost
model and its tiling strategies. And at one tile the network's reference
is not reproduced by the self-built compiler (it plans five tasks where
the installed compiler plans four, `experiments/n4/reference.json`), so
there is no compiler IR to read the plan from as N3 did.

## Decision

### The network

`resnet_block` from the suite (1x8x8x8, FP32 at the boundary): a 3x3
convolution with bias and ReLU, a 3x3 convolution with bias, a
per-channel multiply, a residual add of the input, and a ReLU. Of the
suite's networks only it and `depthwise_separable` compile to DPU and DMA
tasks alone (the others have SHAVE kernels in their installed blobs), and
its layers are N3's plus a ReLU, a channel scale and an elementwise add,
where `depthwise_separable` needs a depthwise convolution and an average
pool. Its installed blob ran in P4 (909b8b43). Stage D uses N3's layer,
`mb_conv_c64_h56_k3_f16`, on three tiles against its installed blob.

### The plan is the writer's own

`lib/Target/NPUNative/Program.cpp` (behind
`include/NPU/Target/NPUNative/Network.h`) writes its own plan and says so
at each choice; every value in it comes from a cited rule
(`docs/HARDWARE_NOTES.md`, PLAN-01 to PLAN-21) and is traced with its rule
(`--ovir-to-native-trace`, `NAME.native.trace.tsv`):

- **A height split with overlapping bands** (PLAN-20). Tile `t` computes a
  band of output rows alone, from a band of input rows widened by every
  convolution's halo and clipped to the tensor; the band's pads are the
  layer's only at the tensor's edges. No tile reads another tile's CMX and
  nothing goes through DDR between tasks. The band sizes are Intel's
  segmented split (`splitSegmentedShape`: `ceil(rows / T)` rows on each
  tile but the last) where the bands fit the views the plan needs, and
  otherwise the writer's search (the largest band as small as it can be,
  then the lexicographically smallest heights). For `resnet_block` the
  bands are 2, 2 and 4 rows, for `mb_conv` 19, 18 and 19.
- **Per tile**: the input band to CMX as NCHW, zero channels up to a
  multiple of 16 (from a zero constant), the NCE permute of N3 (PLAN-07),
  the convolutions (PLAN-13 for a ReLU, PLAN-14 for the channel multiply
  as the weight table's scale, the last writing NCHW, super-dense where
  PLAN-08 says), and for the residual block a copy of the input rows and
  the elementwise add writing FP32 (PLAN-15). An FP32 input is converted to
  FP16 once, by a DMA (PLAN-16).
- **Barriers**: one per tensor a tile produces, plus the start barrier, the
  conversion barrier and the final barrier; none is reused, so the count
  must fit the `16 T` physical barriers (PLAN-18), and a plan that does not
  is refused by name.
- **DMAs**: port 0 list 0 carries the barrier programming, the fetches, the
  start, the enqueues, the conversion and the input bands; port 1 list 0
  the constants (broadcast once to every tile, at the same CMX offsets),
  the zero channels and the second halves of the input bands; the lists 1
  the output bands, in two channel halves, one per port. Only the DMAs
  between a tile and the network's input or output are split in two, as in
  N3's plan. Whether Intel would split a DMA is its cost model's decision
  (PLAN-11), so D-0109 stays open: the writer does not claim Intel's split.
- **The program for `T` tiles** (PLAN-19): `MMI_dpu_used`, the DMA masks,
  two NN runtime stacks per tile, `nn_slice_count_`, `t=T` in the
  compatibility string, a `buffer.CMX_NN.t` section per tile, one task
  group per tile (PLAN-12) with its fetch and enqueue DMAs.
- **MPE mode** `CUBOID_8x16` (`NTHW_8`) for every task, the mode an
  elementwise task must use and N3's convolution's; Intel's cost model
  picks `CUBOID_16x16` for the network's convolutions.

### Where it lives

- `npu-translate --ovir-to-native [--native-tiles=N]`: N3's one
  convolution on one tile keeps N3's emitter, so its blob is unchanged
  (5e0263b9, a test through `npu-compile`); anything more, or more than one
  tile, goes to the program writer. `OVIRToNative.cpp` reads the network
  from the `ovir` module and refuses by name whatever the writer does not
  cover; `networkRefusal` refuses the writer's own limits (tiles, kernel,
  stride, pads, channels, a split the views do not allow, more than 32 DPU
  tasks or more barriers than the tiles have, a band beyond a tile's
  CMX). Every refusal an `ovir` module can reach is a lit test
  (`test/Target/NPUNative/invalid-network.mlir`, `invalid-tiles*.mlir`);
  the rest are unit tests (`unittests/Target/NetworkTest.cpp`).
- `npu-compile --backend native --tiles {1,2,3}` (offline, `-O0`). One tile
  keeps N3's command line; the manifest records `native.tiles`. `--tiles`
  with another backend is refused.
- The encoder machinery N3 and N4 share moved unchanged to
  `lib/Target/NPUNative/Encoding.h`.

### Checks before the device

- **The comparison** (`scripts/n4_compare.py`,
  `experiments/n4/comparison.json`): the three blobs against Intel's
  references by structure, section and field. Every differing field falls
  in a named category of the plan (CMX layout, barriers, extents, halo,
  channels, activation reuse, DMA plan, variants), every differing section
  and record count has a reason, or the verdict fails. For `mb_conv` the
  weights are compared byte for byte and the weight table apart from its
  weight pointers.
- **The validator** (`scripts/n4_validate.py`,
  `experiments/n4/validator.json`): N3's seven checks and five more:
  barrier order (a simulation of the barriers: every task waits on the
  barriers its producers post, no barrier is used before the DMA that
  programs it has run, and the program ends), per-tile task lists (fetch
  and enqueue DMAs target the tile whose tasks they carry, the slots per
  tile), CMX per tile (the `t` of the compatibility string, the masks, the
  stacks, each tile's own CMX bound), DMAs to and from every tile in use,
  and intermediates (every read of a tensor a task produced comes after
  its producer). It passes on the writer's blobs, N3's, and the 32 Intel
  blob files of N1 to N4, and fails on a blob mutated against each new
  check, a test per mutation.
- **The attended run** (`scripts/n4_device_run.py`): N3's guard with N4's
  validator, for two installed blobs and four approved ones; installed,
  the one-tile reference, the writer's blobs from the least new to the
  most new, installed again, on three seeded inputs; the prediction's
  pass rule for the outputs. Only its dry run was run in N4.

### The licence reading

ADR 0064's reading applies unchanged, as it did for N3 (ADR 0066), and N4
adds nothing that would change it:

- What crosses into this repository is names and numbers: register and
  field identifiers, relocation types, FIFO addresses, the number of tiles
  and barriers, and the values the cited rules compute, restated in this
  project's own code with their citations. Descriptor fields are written
  through `lib/ObjDump/NPU5010Registers.inc` (Intel's notice and
  Apache-2.0, ADR 0064), restated nowhere.
- No Intel code, comment, declaration or file is copied. The band rule
  computes what `splitSegmentedShape` computes for a height split, in the
  writer's own code; function names appear in citations only.
- The plans are the writer's own. Intel's reference blobs, the self-built
  compiler's IR and every blob stay in the work directory
  (`C:\dev\n0\work\n4`) and are never committed; the committed records hold
  hashes, counts, field names and the categories of the differences.

## Consequences

- The structure of all three blobs matched the prediction committed before
  the writer existed (sections 36, 45 and 44; DPU tasks per tile 4, 2 and
  4; DMAs 13, 24 and 29; barriers 8, 11 and 18). Every difference from
  Intel's blobs is explained, and none is in a field both plans fill by
  the same rule (`experiments/n4/comparison.json`).
- For `mb_conv` on three tiles the writer's blob has the installed blob's
  45 sections, its weights byte for byte, and its weight table apart from
  the weight pointers; the plans differ in bands, halo regions, DMAs and
  barriers.
- Whether the blobs run and compute the right outputs is not known until
  the attended run, which waits for the owner's approval of the four
  sha256 values in `docs/PHASE_STATE.md`.
- The writer covers chains of FP16 convolutions with bias, scale and ReLU,
  an optional residual add, FP32 at the boundary, on one to three tiles.
  INT8, SHAVE tasks, depthwise convolutions, pooling, a stride above 1,
  barrier reuse and CMX reuse are not covered and are refused by name.
- D-0109 is unchanged: the writer splits only the network's input and
  output DMAs, by its own rule.

## Alternatives considered

- **Follow Intel's three-tile plan.** Rejected: the flat permute split, the
  DDR spills, the halo regions and the workload splits are choices of
  Intel's cost model and tiling strategies, which no public rule
  reproduces without the model and its data; reading them from a blob is
  what the owner ruled out.
- **Halo regions instead of overlapping bands.** Deferred: the overlap
  recomputes a few rows per tile but keeps each tile independent, so
  every barrier stays on one tile's tasks apart from the shared start and
  end, and no field of the halo descriptor has to be filled.
- **Reuse barriers.** Deferred: with no reuse a barrier's id is its
  physical id and the plan is checked by counting; the network needs 18 of
  the 48 barriers of three tiles, and larger plans are refused.
- **The writer's own band search only.** Rejected in N4: Intel's
  segmented split is a public rule, so the writer takes it where its views
  allow and searches only where they do not.

## Addendum (2026-12-27): N4-C, the device lost and D-0113

The owner approved the four sha256 values above and the attended run
(`scripts/n4_device_run.py`) ran as N4-C, after N4 merged (5aad3ae).

- Calls 1 to 12 ran and passed: the installed `resnet_block` and
  `mb_conv` blobs, Intel's one-tile network reference and the writer's
  one-tile network, three seeds each. Every output is within the FP16
  tolerance; Intel's one-tile reference is bit for bit the installed blob
  and the writer's one-tile blob is within tolerance of both (at most
  0.00048828125 apart); the writer's one-tile blob over the installed
  blob is 0.807, inside [0.7, 2.0]
  (`experiments/n4/device-run-partial-eval.json`, evaluated offline from
  the run directories).
- Call 13, the writer's `mb_conv` on three tiles (189463a6), lost the
  device: `ZE_RESULT_ERROR_DEVICE_LOST` from the wait of its first
  execution, about 61 s after the call started, not npu-run's timeout at
  10 s. The run stopped there and wrote the partial record
  (`experiments/n4/device-run.json`, committed unedited at 25516b1). The
  device came back without intervention and the health check passed.
  The prediction `n4-multi-tile-network` is falsified.
- The fault (D-0113, HARDWARE_NOTES PLAN-22): a variant's IDU workload is
  the input range its output needs, `(o - 1) * s + k` less the pads that
  fall outside the input, clipped to the input. The writer wrote the
  output band's rows (19, 18, 19 where each tile's band needs 20), so the
  DPU was told to read fewer rows than its output needs. The writer and
  N3's emitter now take the range from one rule
  (`inputForOutput`, `lib/Target/NPUNative/Encoding.h`, 1ab2908), and the
  validator's sixth check, `idu_workloads`, fails on both three-tile
  blobs of N4 and passes on 32 Intel blob files, the fixed blobs and N3's.
- That D-0113 was what lost the device is the likeliest reading, not a
  shown one: every other mechanism of the failed blob compared equal to
  Intel's three-tile blob or follows the same rule, and the one-tile
  blobs, whose workloads the rule leaves unchanged, ran cleanly.
- The fix leaves the one-tile blobs byte for byte (2059872b, N3's
  5e0263b9) and the default path unchanged; it changes three fields of
  the `mb_conv` blob (ca7f3cfe) and six of the network blob (716b4aa0).
  The prediction of the second attended run
  (`experiments/predictions/n4c-device-run.md`) was committed at 2ae11b1
  before the fixed blobs were compared; the two fixed blobs wait for the
  owner's approval (`docs/OPTION2.md`, `docs/PHASE_STATE.md`).

The consequence "whether the blobs run" is answered for the one-tile
network (it runs and computes the right outputs) and open for the
three-tile blobs until the second attended run.

## Addendum (2026-12-27): Second attended run

The owner approved the two fixed three-tile blobs (ca7f3cfe, 716b4aa0)
and was present, and `scripts/n4c_device_run.py` ran at 40504c0, after
N4-C merged (PR #44). The record is `experiments/n4/device-run-2.json`
(sha256 e4d02ab6..., committed unedited).

- The guard passed before any device contact: the installed blobs are
  P4's, Intel's one-tile reference and the writer's one-tile blob are the
  blobs that ran cleanly in N4-C, the two fixed blobs were approved by
  sha256, every blob decodes whole and passes the validator, the tree was
  clean and the laptop on AC power.
- All 24 calls ran and passed, in N4's order on seeds 20261223 to
  20261225, each deterministic within itself, the driver 32.0.100.4841 in
  every call.
- **Outputs: as predicted.** The writer's `mb_conv` on three tiles is bit
  for bit the installed blob on every seed (the hashes of N0-C, N2-C and
  N3-C); the writer's network on three tiles is bit for bit its one-tile
  network; the writer's networks are within tolerance of Intel's, at most
  0.00048828125 apart; every output is within the FP16 tolerance; the
  installed runs before and after agree; the 12 calls that ran in N4-C
  give the same outputs again.
- **Timing: all three brackets held, as weak evidence.** Median device
  time in microseconds: the writer's `mb_conv` on three tiles 86.6, the
  installed `mb_conv` 112.2 before and 140.8 after (ratio 0.684 in
  [0.6, 1.5]); the writer's one-tile network 36.9 against the installed
  44.5 and 45.1 (0.824 in [0.7, 0.95]); the writer's three-tile network
  45.0 (1.219 of its one-tile network, in [0.9, 1.6]). Each call timed 2
  runs and the installed `mb_conv` moved from about 103 to 142 within the
  run; the writer's `mb_conv` on three tiles read 86.3 to 87.1 on all
  three seeds, below every installed reading: it was faster in this run,
  and nothing more is claimed.
- **D-0113 isolated.** The fixed `mb_conv` blob differs from the blob that
  lost the device in its three `workload_size_y` fields only and ran
  cleanly on all three seeds, so those fields caused N4-C's device loss.
- **The predictions.** `n4c-device-run` is answered in full and holds.
  `n4-multi-tile-network` stays falsified by N4-C's device failure; its
  items left open there are answered here, with the fixed blobs in place
  of the ones it named, and all hold.

So the consequence "whether the blobs run" is answered: blobs this
project wrote from public rules run `resnet_block` on one tile and on
three, and `mb_conv` on three, and compute what Intel's blobs compute.
N4's gate, a small network runs natively, is met, and Option 2's planned
phases N0 to N4 are done. Every approval covered only the blobs it named.
