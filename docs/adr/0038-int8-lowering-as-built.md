<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 38. INT8 on the NPU as built: FakeQuantize with f16 limits, weights as Convert, Subtract and Multiply

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P4, release 3.0.0
- **Diataxis type:** explanation

## Context

ADR 0033 fixed how -O0 lowers quantization, and left one question for the
device: a FakeQuantize's limits are f16, so its grid differs from ONNX's
QuantizeLinear grid by up to one f16 rounding of the limits, and part A saw
a value near a tie land one step from ONNX on the CPU. Part B runs the four
QDQ microbenchmarks on the NPU, decides whether that form stands, and
records what the per layer profile shows.

## What is built

- **Activations**: a QuantizeLinear and DequantizeLinear pair is one
  `ovir.FakeQuantize` with 256 levels and limits `s (qmin - z)` and
  `s (qmax - z)`, each rounded once to f16.
- **Weights**: the i8 or u8 constant, a `Convert` to f16, a `Subtract` of
  the zero point (omitted when it is 0) and a `Multiply` by the f16 scale,
  per tensor or per output channel; the form OpenVINO's compiler matches.
- **An i32 bias**: one float constant, `(q - z) s` in double, rounded once.

## What the device does

Measured by `scripts/npu_kernel_error.py` (`experiments/p4/kernel_error.json`)
with the activation quantizer of the suite (per tensor, scale 4/127) and of
the mapping case (per channel, four scales and zero points) before a 1x1
convolution whose int8 weights are the identity at scale 1, so the output
is the quantizer's level:

- **The grid is the f16 limit grid, exactly.** Apart from position ties,
  no level inside the range differs from the level computed on the f16
  limits (35073 inputs per tensor, 36865 per channel), while 72 per tensor
  and 193 to 641 per channel differ from ONNX's: the difference from ONNX
  is the limits' rounding, which the lowering chose, and nothing else.
- **Ties round up.** Every position exactly between two levels went to the
  upper one: 1 per tensor, and 0, 1, 51 and 0 in the four channels, 26 of
  the 51 where round to nearest even would have gone down.
- **Clamping**: per channel quantizers clamp. A per tensor quantizer
  before this identity convolution passed its 248 out of range inputs
  through unchanged, and a standalone per tensor pair was dropped
  entirely: D-0080, the Intel compiler's, open upstream. In the suite's
  QDQ members the NPU does quantize and clamp (inputs to plus and minus 12),
  and all four pass under the INT8 aware bound.

## Decision

**The form stands.** The f16 limit grid is the device's grid, so changing
the lowering to chase ONNX's grid would make the NPU's result differ from
the model of its result. The difference from ONNX is bounded instead:
the reference interpreter's discrete model (ADR 0037) quantizes on the f16
limit grid, allows either tie rule, and carries the possible level changes
to the output as a deterministic bound. The QDQ members' bound against
onnxruntime includes the distance between the two grids.

**The INT8 aware tolerance** is ADR 0037's: exact levels in every sample;
for each element, every level reachable from `8 sigma` of the quantizer's
input plus any carried bound, plus `4 u_f32 (|p| + levels)` of position
arithmetic, with either tie rule; turned into a value through the f16 grid
and carried through the following ops by their sensitivities.

## The per layer profile

`scripts/qdq_profile.py` (`experiments/p4/qdq_profile.json`) compiles each
QDQ member, and the same model with its quantizers removed and its
weights dequantized, with `PERF_COUNT=YES`, and lists every layer the
device ran with its unit and time (at bceffe5, 10 fresh requests each):

| Member | QDQ layers (unit, median us) | Float layers | Blob bytes, QDQ / float |
|---|---|---|---|
| conv per tensor | FakeQuantize (DPU, 12), Convolution (DPU, 21) | Convolution (DPU, 27.5) | 73857 / 86145 |
| conv per channel | FakeQuantize (DPU, 12), Convolution (DPU, 21) | Convolution (DPU, 27) | 73857 / 86145 |
| matmul per tensor | FakeQuantize (DPU, 8), MatMul (DPU, 38) | MatMul (DPU, 38), input Convert (DMA, 5) | 213121 / 356481 |
| matmul per channel | FakeQuantize (DPU, 8), MatMul (DPU, 38) | MatMul (DPU, 38), input Convert (DMA, 5) | 213121 / 356481 |

What it shows about precision: the activation FakeQuantize is executed, as
a DPU layer of its own, in all four members (so D-0080 does not touch
them); the weights' Convert, Subtract and Multiply have no layer, folded by
the compiler; and the blob is smaller than the float model's: by 143360
bytes for the matmul's 147456 weights, close to one byte per weight, which
fits weights kept in 8 bits; by 12288 bytes for the convolution's 18432,
which the profile cannot explain further (the compiler's weight layout is
not visible to it).
The QDQ convolution's layer is faster than the float one (21 against 27.5
us), the matmul's is not.

The profile names the unit, not the arithmetic: whether the DPU forms
int8 products is not observable here and is not claimed. It is P7's
question, marked TO VERIFY in the phase plan. Law 4 applies: the
quantized execution, whatever it is, is the Intel compiler's work.

## Consequences

- A QDQ model's result on the NPU is checked against a bound that knows
  the device's grid; a device that picks a level the analysis says it
  cannot, or that does not clamp, fails (tested on emulations in
  `test_reference_interpreter.py`).
- D-0080 means a per tensor quantizer that nothing quantized consumes is
  not applied by the NPU. The suite has no such model; a model that has one
  fails its check rather than passing.
