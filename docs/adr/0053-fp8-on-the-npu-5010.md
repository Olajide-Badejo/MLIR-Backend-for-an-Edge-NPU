<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 53. FP8 on the NPU 5010: accepted as storage, dropped as arithmetic

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P7, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 14 asks whether OpenVINO 2026.5.1's IR and the NPU compiler
for platform 5010 expose FP8: the `f8e4m3` and `f8e5m2` element types, or
FakeConvert (opset 13), with both compiler types; whether it compiles,
what the profile says, and whether the output matches an FP8 reference. If
FP8 is not reachable, that is the finding.

## The probe

`scripts/fp8_probe.py` builds eight OpenVINO graphs of one 3x3
convolution (16 to 16 channels, 32 x 32, f32 interface) and compiles each
with `NPU_COMPILER_TYPE` PLUGIN (offline, platform 5010) and DRIVER, runs
it on the NPU and compares the output with OpenVINO's CPU plugin in f32 on
the same graph (`to_fp8`) and on the graph without the FP8 op
(`to_float`). The input, uniform in [-3, 3], is mostly between FP8 grid
points, so FP8 rounding moves the output by 0.11 (e4m3) to 0.22 (e5m2) RMS
on the CPU. Result: `experiments/p7/fp8_probe.json`.

| Graph | Compiles (PLUGIN, DRIVER) | NPU output RMS to the FP8 graph on CPU | ... to the float graph | Read as |
|---|---|---|---|---|
| baseline f32 | yes, yes | 0.0012 | 0.0012 | f16 arithmetic |
| FakeConvert f8e4m3 on the activation | yes, yes | 0.110 | 0.0012 | **dropped** |
| FakeConvert f8e5m2 on the activation | yes, yes | 0.221 | 0.0012 | **dropped** |
| weights as an f8e4m3 constant + Convert | yes, yes | 0.0009 | 0.108 | the FP8 values are kept |
| weights as an f8e5m2 constant + Convert | yes, yes | 0.0009 | 0.214 | the FP8 values are kept |
| both (the FP8 counterpart of QDQ) e4m3 | yes, yes | 0.110 | 0.108 | weights kept, FakeConvert dropped (0.0009 to the weights only graph) |
| both e5m2 | yes, yes | 0.221 | 0.214 | the same (0.0009) |
| FakeQuantize int8 with f32 weights (control) | yes, yes | 0.021 | 0.0012 | **dropped** (D-0080's shape) |

Both compiler types give the same numbers, and every blob is 45,185
bytes, the size of the f32 baseline's.

## Decision

**FP8 is not reachable as arithmetic on this stack.** FakeConvert to
either FP8 type compiles under both compiler types and is removed: the
output is the float graph's within f16 error, with no error or warning.
FP8 weights are accepted and their values reach the convolution exactly,
but the blob is the same size as the f32 graph's, so they are converted at
compile time and computed in f16: FP8 is an input format here, not a
compute or memory format. The profile cannot say otherwise (it has no
precision field, ADR 0050). The silent removal of FakeConvert is recorded
as D-0088. Nothing in this project emits FP8; no work around is attempted.

The control row repeats D-0080 in its plainest form: an int8 FakeQuantize
on a graph input feeding a float convolution is dropped by both compiler
types. This project's activation quantizers always feed a convolution or
matmul with int8 weights. The compiler keeps that shape in every case
checked: P7 read nine guard failures as drops (D-0093), and P9 found
each pair in its blob, inert on the device only at the guard's inputs
(D-0100). The guard shows, configuration by configuration, which
builds had all their quantizers applied, and only those are reported
(ADR 0050).

## Consequences

- A user who expects FakeConvert to emulate FP8 on this NPU gets FP16
  numbers; the accuracy of an FP8 model measured here would be its FP16
  accuracy.
- Revisit with a later driver or OpenVINO: rerun `scripts/fp8_probe.py`.
