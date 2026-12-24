<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 45. The cost model's form, its validation target, and the layer inventory

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P6, release 3.0.0
- **Diataxis type:** explanation

## Context

P6 asks for an analytic model that predicts, per layer and per model, the
device time of the blob Intel's NPU compiler makes from this project's
OpenVINO IR at -O0, calibrated on microbenchmarks and validated on the
suite. Nothing the model describes is this project's work: the tiling,
scheduling and fusion are the compiler's, and the model is a model of the
compiler's output on this NPU (law 4).

The driver's layer level profile, which npu-run reads through
`ze_graph_profiling_query` (ADR 0019), gives per layer a name, the
compiler's op type, a start time, a span (the first task's start to the
last compute task's end), and the busy time of each engine summed over the
layer's tasks, tiles and DMA engines: DPU, SHAVE and DMA. npu-run names a
layer's execution unit from which busy time is non zero. Until P6 the
harness kept the span only; it now keeps every busy time
(`dpu_us`, `sw_us`, `dma_us` in each profiled layer, fcc25d7).

## Decision 1: what the model predicts, and what it is checked against

**Per layer: busy time on the layer's own engine, and DMA busy time.** Not
the span. In a graph the span is stretched by the compiler's prefetching:
a layer's first DMA task starts long before its compute does. Over the six
sessions of `experiments/p5/variance-steady`, the sum of the layer spans'
medians against the profiled device time is 18.6 times for
`vit_tiny_patch16_224` (28950 against 1555 us), 10.1 for
`efficientnet_b0`, 7.2 for `mobilenet_v3_small` and 2.5 for `resnet18`,
while `lenet`'s spans sum to half its device time. A span is a property of
the schedule, not of the layer. Busy time is a property of the layer's
work.

**Per model: device time of the blob without profiling.** The profiling
blob is slower: 1.48 to 1.75 times the pinned blob's device time for the
same five members, in the same sessions. A model of the profiling blob
would be a model of the profiler.

This choice was informed by reading four P5 raw profiles
(`efficientnet_b0`, `mobilenet_v3_small`, `vit_tiny_patch16_224`,
`lenet`) before the model had a form. No constant was fitted on them, and
no constant was fitted on any suite member.

## Decision 2: the layer inventory

`npu_cost.inventory` maps each profiled layer back to the IR, by four
rules, written in the module and tested on hand made IRs
(`test_cost_model.py`):

1. **By name** (class `source`): a layer whose name is an IR node's name
   is that node. The compiler names a fused group after one of its nodes.
2. **Renamed** (class `renamed`): a layer whose name is no IR node's is
   paired with an IR node of the same op type that has no layer, the k-th
   such layer by numeric suffix with the k-th such node in IR order. The
   suite has three: `Multiply_87388` and `Multiply_87407` in
   `conv_bn_relu_stack`, `Multiply_75735` in `resnet_block`, each a
   convolution that absorbed a batch norm. The pairing is by type and
   order, not by evidence in the blob.
3. **Fused**: every other non structural IR node joins the layer of its
   first data producer that has one, or failing that the layer of its
   first consumer (an input Convert folded into the first convolution).
4. **Compiler** (class `compiler`): a layer with no IR node and no
   unpaired node of its type. It is reported as its own class and never
   dropped; it is predicted from its class's fixed costs alone.

Over the suite's P5 layer lists, 539 layers map by name, 3 are renamed, and
none is a compiler layer (`experiments/p6/inventory/suite.json`). The
compiler's op type differs from the IR's in one place (`Slice` profiles as
`StridedSlice`).

`predict_layers` turns an IR into the layer list the compiler is expected
to make, from fusion rules: a bias Add, an activation, a batch norm, a
per channel scale and a SiLU join their producer; an output Convert joins
its producer and an input Convert is its own DMA layer; a squeeze and
excitation Multiply and a layer norm's shift are layers; a Transpose after
an attention or a convolution is folded; a Multiply of two same shape
activations runs on the SHAVE. **These rules were read from the P5 suite
layer lists (names and types, no times) and the sweep's.** The whole model
error from the IR alone is therefore not out of sample on layer structure,
and the validation also reports the device time predicted from the
profiled layer list. The rules reproduce the measured list exactly for 17
of the 38 members; the misses are Result layers (11 members have one: the
model does not predict whether a Result is a layer), input Converts the
compiler folded in 10 members, and one of `vit_tiny_patch16_224`'s layer
norm shifts.

## Decision 3: the form

Each layer has a class from its compiler type, its unit and its features
(`model.layer_class`): `conv`, `conv_int8`, `depthwise`, `matmul`,
`matmul_int8`, `eltwise` (two activations), `eltwise_const` (an activation
and a constant), `eltwise_broadcast`, `pool`, `fakequantize`, `dpu_other`
on the DPU; `mvn`, `attention`, `shave_other` on the SHAVE; `convert`,
`dma_other` on the DMA. A class with fewer than 3 sweep layers falls back
to a named class (`model.FALLBACK`), recorded, never silent.

**Busy time on the layer's own engine** is a fixed cost plus a smooth
maximum (power `roofline.smooth_power`) of the terms the class has:

- multiply accumulates with the channel axes padded to `dpu.channel_grain`,
  over a tile's share of `DEVICE_GOPS` times the class's `efficiency`;
- output elements over `out_rate`, input elements over `in_rate`;
- weight bytes over `weight_rate` (the DPU streaming weights it uses once:
  a MatMul with one row);
- elements of 4D graph inputs and outputs over `boundary_rate` (the layout
  change between this project's NCHW and the compiler's layout);
- multiply accumulates over `work_rate` (attention).

`efficiency` is a parameter of the smooth roofline, not a physical
utilisation: the smooth maximum adds a little of every term, so a fitted
efficiency can exceed 1.

**DMA busy time** is linear, per DMA group (layers that move data the same
way): a fixed cost, activation bytes over a bandwidth, a cost per
contiguous run (a row of W elements for a 4D graph input or output in
NCHW, a row of W times C inside the graph; one per output channel of the
weights), weight bytes over a bandwidth all groups share, and, for the
spatial group, a cost per activation byte past `cmx_bytes`. The sweep
shows that spill: spatial layers above the presumed 4.5 MB scratchpad move
a byte about three times more slowly than those just below it
(`inferred.spatial_dma_knee`).

**Wall time** of a layer is the larger of its busy time over the unit's
effective parallelism and its DMA busy time over the DMA's, plus a fixed
cost per layer; a model's device time is a fixed cost per inference plus
every layer's wall time. The tile split is in the DPU's effective
parallelism (1.9, calibrated: three tiles do not divide a layer's busy
time by three). Overlap between layers is not modelled.

## Consequences

- The model predicts the busy time the profiler reports; it cannot say
  when a layer runs. A schedule model would need the start times, which
  the profile has (`start_us_last_run`), and is left for later.
- The single op sweep models put nearly every activation at a graph
  boundary; the layout work that costs is in their fitted rates, and the
  validation shows how far that carries to layers inside a graph.
- Adding a layer class is a code change and a refit; a class's form and
  its constants never change without a new calibration commit.
