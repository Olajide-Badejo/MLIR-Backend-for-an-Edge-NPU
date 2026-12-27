<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 68. Release 3.1.0: the native and hybrid backends are opt-in and experimental

- **Status:** Accepted (2026-12-27)
- **Date:** 2026-12-27
- **Phase:** R310, the release of Option 2 (3.x line)
- **Diataxis type:** explanation

## Context

Option 2's planned phases, N0 to N4 (spec Section 19), are done, each
with its attended device run ([OPTION2.md](../OPTION2.md)). The owner
decided on 2026-12-27 to release them as 3.1.0, on the 3.x line decided at
N0 (ADR 0063), with the native backend marked opt-in and experimental and
a new chapter in the report. Two backends now exist beside the default
path:

- `npu-compile --backend hybrid` (N2, ADR 0065): this project's `ovir`
  module as Intel's IE dialect text, finished by Intel's self-built
  backend (`vpux-opt`, `vpux-translate`);
- `npu-compile --backend native [--tiles N]` and
  `npu-translate --ovir-to-native [--native-tiles=N]` (N3 and N4, ADRs
  0066 and 0067): this project's own emitter and program writer.

A release makes promises that outlive the phase that made them. This ADR
says which promises 3.1.0 makes for the two backends, and which it does
not.

## Decision

### The default path stays the default

`npu-compile` with no `--backend`, or `--backend openvino`, is 3.0.0's
path: this project's frontend, dialects and passes to OpenVINO IR, and
Intel's NPU compiler through OpenVINO's NPU plugin for everything below.
Every result 3.0.0 reports rests on it, and 3.1.0 changes none of them:
the offline regression check of the release candidate
(`scripts/r310_regression.py`, `experiments/r310/offline-regression.json`)
compiles every suite member at every level 3.0.0 recorded offline, with
the NPU hidden, and every blob is the recorded one byte for byte. Neither
new backend is ever chosen implicitly, and no default changes.

### What "supported" means for the native backend

The native backend is supported for exactly what N3 and N4 ran on the
device and nothing more:

- FP16 only (FP32 at the boundary, converted by a DMA);
- a chain of convolutions with a constant filter, an optional constant
  bias, a channel scale and a ReLU, and an optional residual add of the
  input with a ReLU (`resnet_block`), or one such convolution
  (`mb_conv_c64_h56_k3_f16`);
- one tile, or a split over height on two or three tiles, on the program
  writer's own plan (each tile computes its band of output rows from an
  overlapping band of input rows); `--tiles 2` is accepted, but no
  two-tile blob has run on the device;
- offline and at `-O0` only.

Anything else is refused by name, never compiled approximately: another
op, INT8 or any other element type, SHAVE tasks (and so depthwise
convolutions, pooling, matrix products and every activation but ReLU), a
stride above one, a dilation, a filter that is not a constant, a plan
beyond a tile's CMX, and `--tiles` with another backend. Each refusal is
a lit test. "Supported" means: a model in the subset compiles
deterministically to a blob that passes N4's validator, and the four
blobs that ran on the device (5e0263b9, ca7f3cfe, 2059872b, 716b4aa0)
are written again byte for byte by the documented commands. It does not
mean that every blob in the subset has run: only those four ran with
this project's code, and the emitter's blobs for other single
convolutions were validated and never run (D-0109). It says nothing about
speed: the device times rest on two timed runs a call.

"Experimental" means the command line, the manifest's `native` member
and the trace may change in a later 3.x release without a major version,
and a later phase may widen the subset or change a plan, each with its
own ADR.

### What "supported" means for the hybrid path

The hybrid path is supported for the eight ops its IE emitter writes
(Constant, Convert, Convolution, Add, Relu, MaxPool, Reshape, MatMul),
offline; any other op or type is refused by name. What was checked is
two models at `-O0` and FP16; the `-O1` and `-O2` IR and INT8 are not
covered. Its backend is Intel's: the code it writes is
Intel's compiler's, and nothing it produces is credited to this project
beyond the hand-off. It needs the N0 build of Intel's compiler on the
machine (`NPU_INTEL_TOOLS_DIR`, `NPU_INTEL_TBB_DIR` or `--intel-tools`);
without it `npu-compile` exits 3. The release does not ship that build.
It is experimental in the same sense as the native backend.

### Every new blob needs the owner's attended approval

The rule of every N phase ships with the release and binds every user of
these backends in this project: a blob written by either backend that has
not run on the device before does not run until the owner has approved
its sha256 and is at the laptop, with the device recovery steps of
[OPTION2.md](../OPTION2.md) at hand. Running it means a guarded, attended
script in the pattern of `scripts/n4c_device_run.py` (the installed blob
first and last, the validator before anything reaches the device, every
call under a timeout, a stop at the first failure). A blob that passes
the validator is not thereby safe: N4-C's first three-tile blob passed
it and lost the device (D-0113). An approval covers only the blobs it
names; none carries over, and the superseded blobs 189463a6 and 7fc840d4
must not run.

### The licence reading, carried

The reading of ADR 0064, applied unchanged by ADRs 0066 and 0067, holds
for the release:

- what crosses from Intel's Apache-2.0 sources into this repository is
  names and numbers (register and field identifiers, offsets, widths,
  relocation types, FIFO addresses, the values the cited rules compute),
  restated in this project's own code and tables with their citations;
  no Intel code, comment, declaration or file is copied;
- the two generated outputs that are a mechanical, complete extraction of
  the register map, `lib/ObjDump/NPU5010Registers.inc` and the generated
  tables of `docs/HARDWARE_NOTES.md`, carry Intel's notice and Apache-2.0
  (`MIT AND Apache-2.0` for the notes), as ADR 0064's remedy applied; the
  emitter and the writer use the `.inc` and restate nothing of it;
- writing a file in the format Intel's sources define is not a copy or a
  Derivative Work of the code that defines it;
- Intel's compiler, its build and every blob it or this project writes
  stay outside the repository; the committed records hold hashes, counts,
  field names and categories.

The release therefore distributes the `.inc` and the notes under their
marked licences and everything else under MIT, and `reuse lint` is clean.

## Consequences

- A user of 3.1.0 gets 3.0.0's results unchanged and two backends that
  are labelled experimental in the README, the report's chapter on native
  code generation and [OPTION2.md](../OPTION2.md).
- The release's evidence for the two backends is the committed records of
  N0 to N4-C ([RELEASE.md](../RELEASE.md), the 3.1.0 section); no new
  measurement was made for the release, and none ran on the device.
- Widening the subset (INT8, SHAVE tasks, more layer kinds, Intel's DMA
  split) is post-release work in [PHASE_STATE.md](../PHASE_STATE.md),
  each step with its own brief, prediction and approvals.

## Alternatives considered

- **Make the native backend the default for the models it covers.** It
  covers two models, its timing evidence is thin, and one of its blobs
  lost the device before D-0113 was fixed. Rejected.
- **Release only the default path and keep Option 2 on a branch.** The
  phases are done, recorded and checked; keeping them unreleased hides
  working, refusal-guarded code behind a branch. Rejected by the owner's
  decision.
- **Call it 4.0.0.** Nothing in 3.0.0 breaks; the owner decided the 3.x
  line at N0.
