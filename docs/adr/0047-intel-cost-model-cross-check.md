<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 47. The cross-check against Intel's VPUNN cost model

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P6, release 3.0.0
- **Diataxis type:** explanation

## Context

Intel publishes the cost model its NPU compiler uses,
[intel/npu-nn-cost-model](https://github.com/intel/npu-nn-cost-model)
(VPUNN): a neural network per device trained on DPU workloads, with
analytic DMA and SHAVE models. The P6 brief asks whether it supports this
NPU and, if it builds without a system-wide install, for a per layer
comparison with this project's model.

## What was found

- **Licence:** Apache-2.0 (the repository's `LICENSE`). Nothing of it is
  committed here; the cross-check tool is this project's code (MIT) and
  links against a checkout.
- **Revision:** head 0b0a409 (0b0a40984147c15ed85fdc19d087f64afb9b176b,
  committed 2026-12-03).
- **NPU 5 support:** `VPUDevice` has `NPU_5_0` and `NPU_5_0_W`, with
  hardware characteristics (a DPU clock of 1950 MHz, one DPU per tile), a
  DPU model `models/vpu_5_1.vpunn` (the file the repository's own tests
  load for `NPU_5_0`), a DMA model `dma_5_0.vpunn` and a SHAVE cache
  `shave_5_1.cachebin`. That the 5010 is VPUNN's `NPU_5_0`, and not
  `NPU_5_0_W`, is an assumption: the driver reports the architecture as
  5010 and nothing maps the two names.
- **Build:** CMake and Ninja with the installed Visual Studio 2022 Build
  Tools, in the scratch directory; VPUNN fetches FlatBuffers v24.3.25
  into its build directory and falls back to its own BLAS. Nothing was
  installed. `scripts/vpunn_xcheck` holds the tool and its CMake file;
  the commands are in its header.

## The comparison

`scripts/intel_crosscheck.py` takes every DPU layer of the validation
(`experiments/p6/validation_error.json`), writes the geometry VPUNN's
layer API takes from the suite IR (a MatMul as the 1x1 convolution the
compiler makes of it, a global average pool as a pool over the whole
plane), and asks VPUNN for the layer's DPU cycles on `NPU_5_0` with one
tile and with three, with weights prefetched and activations in the
scratchpad. VPUNN's time is its cycles over its 1950 MHz clock. The
measured DPU busy time is the profiler's sum over the layer's tasks and
tiles, so VPUNN's one tile time is the like for like figure; its three
tile time times three is reported beside it.
`experiments/p6/intel_crosscheck.json` (from a clean tree at 35bee24, with
the sha256 of the model file and of the tool's source) lists every layer;
`test_cost_model.py` recomputes its summaries.

Of 462 DPU layers, 333 were compared and 129 were not. VPUNN refused 97
as an invalid configuration (91 with an input or output channel count off
the 16 grid, such as the 3 channel stems and the 8 channel test networks;
the other 6 global pools with a kernel over 11), and 20 because one
tile's output would not fit its CMX check. The tool does not send 2
dilated convolutions (VPUNN's layer has no dilation) or the 4
FakeQuantize, 5 Result and 1 StridedSlice layers (no VPUNN operation).

Median absolute percent error against the measured DPU busy time, on the
same layers:

| Class | Layers | VPUNN, one tile | VPUNN, three tiles times three | This model |
|---|---|---|---|---|
| `conv` | 110 | 39.1 (bias minus 39.1) | 22.6 | 151.4 (bias plus 151.4) |
| `depthwise` | 37 | 22.7 | 21.5 | 95.5 |
| `pool` | 27 | 9.6 | 8.9 | 39.7 |
| `eltwise_broadcast` | 24 | 46.1 | 34.7 | 300.1 |
| `matmul` | 53 | 102.0 (bias plus 102.0) | 87.8 | 26.4 (bias minus 26.4) |
| `eltwise` | 53 | 61.8 | 45.6 | 13.9 |
| `eltwise_const` | 25 | 352.1 | 348.8 | 24.0 |
| `conv_int8`, `matmul_int8` | 2 each | 76.7, 90.5 | 71.4, 40.8 | 1.8, 35.5 |
| All compared | 333 | 44.8 (bias minus 21.6) | 33.8 (bias minus 6.8) | 32.4 (bias plus 12.5) |

## Reading it

- **Where this model fails, VPUNN does better, and the other way round.**
  VPUNN, trained on DPU workloads inside real networks, predicts the
  convolutions, depthwise convolutions, pools and broadcast Multiplies
  inside the graphs far better than a model fitted on single op models
  (ADR 0046); it underpredicts them, as a model of the DPU's own work
  without the costs around it would. This model does better on MatMuls,
  Adds and the scale and shift of a layer norm, which the sweep measured
  in the shapes the suite has.
- **VPUNN is not a measurement.** Its error is against the same profiles;
  the comparison says how two models of Intel's compiler output agree with
  the device, not which one Intel's compiler used for this blob.
- The `eltwise_const` layers (a layer norm's scale and shift) were given
  to VPUNN as an elementwise Add of two activations, which they are not;
  its 352 percent there says more about that mapping than about VPUNN.

## Decision

The cross-check is done and recorded; VPUNN is not used by this
project's model. VPUNN's DPU predictions for layers inside a graph are
evidence for the second round ADR 0046 describes: its convolution errors
show that a per layer model can do better there than this one does.

## Consequences

- The tool is rebuilt from `scripts/vpunn_xcheck` against VPUNN at the
  recorded commit; a later VPUNN changes the numbers and needs a new
  report.
- Not compared: VPUNN's SHAVE and DMA models, and its layer API's choice
  of tiling strategy (the comparison takes its best).
