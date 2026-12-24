<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 49. The quantization pass, `npu-quantize`, and what stays float

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P7, release 3.0.0
- **Diataxis type:** explanation

## Context

ADR 0024 made quantization explicit `npu.quantize` and `npu.dequantize`
ops; ADR 0038 lowers them at `-O0` to an activation FakeQuantize, int8
weight constants with Convert and Multiply, and a folded f16 bias. Until
P7 the only quantized models were the ones that arrived quantized (QDQ
ONNX). Spec Section 14 asks for a pass that quantizes a float module from
calibration statistics, with the float policy stated, reachable from
`npu-opt` and from the compile path, and not a fork of the lowering.

## Decision

**The pass.** `npu-quantize` (`lib/Transforms/Quantize.cpp`, options
`calibration=<file>`, `config=<method>-<symmetry>`, `activations=<bool>`)
runs on a `ModuleOp`. It reads the statistics file (ADR 0048), checks it
against the module value by value (schema, op and argument counts,
producer, shape, element type, that every value the policy needs is
present, that the configuration's scale is positive and finite and its
zero point inside its storage type) and only then rewrites. Every
diagnostic starts with a unique literal and is the expected error of a lit
test (`test/Transforms/invalid-calibration.mlir`, 26 RUN lines;
`invalid-module.mlir`).

**What it inserts**, per op the policy runs in INT8:

- the activation input gets one `npu.quantize` and `npu.dequantize` pair,
  per tensor, with the configuration's scale and zero point, named
  `<producer>/quantize` and `/dequantize` and shared by every consumer of
  the same value;
- the weights become an `i8` constant, symmetric, one scale per output
  channel (axis 0 of a filter, the last axis of a matmul's right operand):
  `s_w[c] = max |w_c| / 127` rounded up to the next f16 number (so the
  lowering's f16 scale is exactly the scale the reference uses) and never
  below `2^-14`; `q = round_half_even(w / s_w[c])`, in `[-127, 127]`;
- a bias becomes an `i32` constant at `s_x * s_w[c]`, zero point 0.

The result is IR the `-O0` lowering already lowers: `npu-opt
--npu-quantize=... --npu-o0`. `npu-compile --quantize <file>
--quantize-config <config>` applies it before `-O0`
(`npu_compile.pipeline.Quantization`, recorded in the compile manifest).
`check-reachability` passes with the pass registered.

**The float policy.** INT8: every `npu.conv2d` (dense, grouped and
depthwise) and every `npu.matmul` whose right operand is a constant,
**including the first and the last layer**. Float (f16 at `-O0`):
everything else, and a matmul of two activations. The reasons:

- The convolutions and constant matmuls are the DPU's work and nearly all
  of the MACs of every CNN in the suite; they are what int8 makes faster.
- The first and last layers are commonly kept float to protect accuracy.
  Here they are quantized because the accuracy cost is measured, not
  assumed (Deliverable 5); the input quantizer is the most observable of
  all in the guard (ADR 0050).
- The elementwise ops, pools, activations (SiLU, hard swish, sigmoid) and
  the squeeze and excitation multiplies stay float: they run on SHAVE or
  the DPU's float path, and quantizing their inputs would add quantizers
  the compiler may drop (D-0080) without a contraction to anchor them.
- A matmul of two activations (attention) would need two activation
  quantizers and has no constant to quantize; ViT is optional in P7 and is
  not quantized.

`activations=false` keeps the weights and biases quantized and inserts no
activation pair: the doctored model of the D-0080 guard (ADR 0050).

## Consequences

- The INT8 coverage of a model is the share of its contractions, which is
  all of them, and the profile lists each as a DPU layer (ADR 0050). The
  float islands between them are where quantize and dequantize meet float
  ops; the compiler decides what to fuse.
- Weight scales at the floor: no output channel of any of the eleven CNNs
  has `max |w| / 127 < 2^-14`. Of 66728 channels in 232 quantized weight
  layers, none sits at the floor (experiments/p7/weight_floor.json, written
  by scripts/weight_floor.py), so the floor costs no precision here; it
  exists so that an all-zero channel still gets a legal f16 scale.
- Red proofs: rounding the weight scale to nearest instead of up, and
  dropping the zero point range check, each turned `quantize.mlir` and
  `invalid-calibration.mlir` red (513758c).
