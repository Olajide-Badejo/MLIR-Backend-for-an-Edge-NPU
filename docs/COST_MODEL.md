<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# The cost model

*Diataxis type: reference, with a how-to for each command.*

`python/npu_cost` is an analytic model of the blob Intel's NPU compiler
makes from this project's OpenVINO IR at `-O0`, on the NPU 5010 at its
settled clock. It predicts, per layer, the busy time on the layer's own
engine (DPU, SHAVE or DMA) and the DMA busy time, and per model the device
time of the blob without profiling. It models Intel's compiler output; it
says nothing about this project's passes, and nothing it predicts is
credited to this project (law 4).

The form and the inventory are ADR 0045, the calibration and the
validation ADR 0046, the cross-check against Intel's own cost model ADR
0047.

## Commands

Every command runs from the repository root with `python` on the path
(`PYTHONPATH=python`, or an installed checkout).

**Predict a model.** From an OpenVINO IR, with the layer list predicted
from the IR by the fusion rules:

```
python -m npu_cost predict --ir work/resnet18/resnet18.xml [--json out.json]
```

From a suite member compiled by `run_benchmarks.py prepare` (its IR in the
prepare directory), with the measured layer list of a latency result if
one is given:

```
python -m npu_cost predict --member resnet18 --work WORK [--result RESULT.json]
```

It prints each layer's class, busy time, DMA busy time and wall time, and
the device time, in microseconds.

**Inventory.** Map the profiled layers of latency (or variance) results to
the IRs in a prepare directory:

```
python -m npu_cost inventory --work WORK --results DIR [DIR ...] --set NAME --out FILE
```

**Calibrate.** Fit every constant on sweep results and write the constants
file and the calibration report:

```
python -m npu_cost calibrate --inventory experiments/p6/inventory/sweep.json \
    --results experiments/p6/sweep/s1 experiments/p6/sweep/s2 \
    --constants python/npu_cost/constants_5010.json --report experiments/p6/calibration.json
```

**Validate.** Compare the model with the suite's profiles:

```
python -m npu_cost validate --inventory experiments/p6/inventory/suite.json \
    --results experiments/p6/validation/s1 experiments/p6/validation/s2 \
    --prediction p6-cost-model-error --out experiments/p6/validation_error.json [--check]
```

`--check` recomputes the report and exits 1 if it differs from the
committed one; `test_cost_model.py` does the same in CI.

**Sweep.** The microbenchmarks (`python/npu_cost/sweep.py`), on the NPU:

```
python scripts/cost_sweep.py prepare --work SWEEP_WORK
python scripts/cost_sweep.py latency --work SWEEP_WORK --out experiments/p6/sweep/sN \
    --session LABEL --order-seed N
```

## What the model is

A layer's class comes from its compiler type, its unit and its features:

| Unit | Classes |
|---|---|
| DPU | `conv`, `conv_int8`, `depthwise`, `matmul`, `matmul_int8`, `eltwise`, `eltwise_const`, `eltwise_broadcast`, `pool`, `fakequantize`, `dpu_other` |
| SHAVE | `mvn`, `attention`, `shave_other` |
| DMA | `convert`, `dma_other` |

- **Busy time on the layer's own engine**: a fixed cost plus a smooth
  maximum of the class's terms: padded multiply accumulates at a fraction
  of a tile's share of `DEVICE_GOPS`, output and input elements at a rate,
  weight bytes at a rate, elements of 4D graph inputs and outputs at a
  rate (the NCHW layout change), multiply accumulates at a rate
  (attention).
- **DMA busy time**: per DMA group, a fixed cost, activation bytes over a
  bandwidth, a cost per contiguous run, weight bytes over a shared
  bandwidth, and for spatial layers a cost per byte past the 4.5 MB
  scratchpad.
- **Wall time** of a layer: the larger of its busy time and its DMA time,
  each over the unit's effective parallelism, plus a fixed cost per layer.
  **Device time**: a fixed cost per inference plus the layers' wall times.

## The constants

`python/npu_cost/constants_5010.json` holds every constant with its value,
unit and status (law 4), and `model.validate_constants` refuses one
without:

- **assumption**, with its source (`driver property`, `press report` or
  `guess`) and the detail: `peak_gops_fp16` and `peak_gops_int8`
  (`DEVICE_GOPS`), `tiles` (the driver), `cmx_bytes` and `shave_count`
  (the press);
- **calibrated**, with the fit's method, its point count and the result
  files it read (the two sweep sessions, never a suite member;
  `test_cost_model.py` checks every file);
- **inferred**, a property the sweep shows, computed by
  `calibrate.infer_properties` from the same results, with its evidence.

The current values, their in sample error per class and per sweep model,
and the session spread are in `experiments/p6/calibration.json`; the
constants file is regenerated whole by `calibrate`, never edited by hand.

## What the sweep showed

From `experiments/p6/calibration.json` and the inferred properties:

- Dense convolutions and MatMuls run near the `DEVICE_GOPS` share of a
  tile once the channels are padded to 16; small convolutions are limited
  by output rate, about 6200 output elements per microsecond of busy time
  (`conv.out_rate`).
- A MatMul with one row is limited by streaming its weights
  (`matmul.weight_rate`), not by its multiply accumulates.
- INT8 takes less DPU time than FP16 for the same shape, but not half:
  the median over 12 pairs is 1.51 times (`inferred.int8_dpu_speedup`;
  `DEVICE_GOPS` says 2).
- Spatial layers whose activations exceed the presumed 4.5 MB scratchpad
  move each byte about three times more slowly than those just under it
  (`inferred.spatial_dma_knee`).
- A Multiply of two same shape activations runs on the SHAVE, where the
  same Add runs on the DPU (`inferred.multiply_on_shave`).
- Three tiles divide a layer's DPU busy time by 1.9 in wall time
  (`wall.dpu_parallel`), the SHAVE by 4.4 (`wall.shave_parallel`, against
  the 6 SHAVE DSPs the press reports); an inference costs about 22 us
  outside its layers (`wall.inference_us`).

## How well it predicts

The validation, on the 38 suite members' profiles, which no fit read, is
in `experiments/p6/validation_error.json`, summarised in the README and in
ADR 0046 with the prediction it answers (11 of its 17 points met). In
short:

- **Single op models** (the 26 `mb_` members, like the sweep's): device
  time within 0.7 to 30.9 percent.
- **Layers inside a network**: MatMul (median error 26.2 percent), Add
  (22.2), MVN (17.3), Convert (20.6) and Transpose (20.7) are predicted
  usefully; convolutions (159.6), depthwise convolutions (140.7),
  broadcast Multiplies (308.5), MaxPool (401.7), HSigmoid (146.2) and
  attention (61.3) are overpredicted, because their rates were learned on
  layers that read and write a graph input or output in NCHW.
- **Networks**: device time is overpredicted by 83.8 to 432.6 percent for
  the five with the most layers.

Use it for single op models and for the layer types it predicts usefully;
do not use it for a network's device time. Intel's own cost model does
better on the convolutions inside a network and worse on MatMuls and Adds
(`experiments/p6/intel_crosscheck.json`, ADR 0047).

## Limits

- It predicts busy time, not when a layer runs; overlap between layers is
  not modelled.
- The sweep's layers read or write a graph input or output; the cost of
  the layout this project's IR keeps at the boundary is in their rates.
- The layer list predicted from the IR misses Result layers and input
  Converts the compiler folds (ADR 0045); with a measured layer list the
  model predicts each profiled layer.
- One NPU, one driver (32.0.100.4841, which the manifests record as
  1004841), one compiler (the PLUGIN compiler of
  OpenVINO 2026.5.1), at the settled clock. Another driver or compiler
  needs a new sweep and a new calibration.
