//===- Passes.td - npu dialect transformation passes -------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TRANSFORMS_PASSES
#define NPU_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def NPUQuantize : Pass<"npu-quantize", "ModuleOp"> {
  let summary = "Quantize a float npu module to INT8 from a calibration file.";
  let description = [{
    The post training quantization pass of spec Section 14 (ADR 0049). It
    takes a float `npu` module and the statistics file that calibration
    wrote for it (`python/npu_quant/calibration.py`, ADR 0048) and inserts
    `npu.quantize` and `npu.dequantize` (ADR 0024) around the ops the INT8
    policy runs in INT8:

    - every `npu.conv2d`, dense, grouped or depthwise: its input gets a per
      tensor quantize and dequantize pair with the configuration's scale
      and zero point from the file; its filter becomes an `i8` constant
      with one symmetric scale per output channel (axis 0), computed here
      from the float constant; its bias, if any, an `i32` constant at
      scale `s_x * s_w[c]`;
    - every `npu.matmul` whose right operand is an `npu.constant`: its
      left operand gets a pair, its right operand per channel `i8` weights
      along the last axis (the output features).

    Everything else stays float, and so does a matmul of two activations:
    the policy, not an accident (ADR 0049). The output is IR the existing
    `-O0` lowering lowers (ADR 0038), so `npu-opt --npu-quantize=...
    --npu-o0` is the quantized compile.

    **Weights.** `s_w[c] = max |w_c| / 127`, rounded up to the next f16
    number so that the lowering's f16 scale is exactly the scale the
    reference interpreter uses, and never below `2^-14`, f16's smallest
    normal number; `q = round_half_even(w / s_w[c])`, which then lies in
    `[-127, 127]`.

    **The file is checked against the module** before anything changes: its
    op and argument counts, and for every value it names the producer, the
    shape and the element type; every value the policy quantizes must be in
    it and no other; scales must be finite and positive and zero points
    inside the storage type. A mismatch is an error naming the value.

    `activations=false` keeps every activation float and quantizes only
    weights and biases, with the same parameters: the model a device that
    dropped every activation quantizer would compute, which the D-0080
    guard compiles to show that its check fails on it (ADR 0050).
  }];
  let dependentDialects = ["::mlir::npu::NPUDialect"];
  let options = [
    Option<"calibration", "calibration", "std::string", /*default=*/"",
           "The statistics file calibration wrote for this module">,
    Option<"config", "config", "std::string", /*default=*/"",
           "The configuration to apply, <method>-<symmetry>: method minmax, "
           "percentile, mse or entropy; symmetry symmetric or asymmetric">,
    Option<"activations", "activations", "bool", /*default=*/"true",
           "Quantize activations; false gives the weights only model of the "
           "D-0080 guard">,
    ListOption<"keepFloat", "keep-float", "std::string",
               "The ops the INT8 policy would quantize that stay float: their "
               "ONNX names, from a mixed precision policy (ADR 0057)">
  ];
}

def NPUFoldHardSigmoid : Pass<"npu-fold-hard-sigmoid", "ModuleOp"> {
  let summary = "Fold a hard sigmoid into the convolution before it.";
  let description = [{
    A SHAVE to DPU rewrite of the `-O2` level (ADR 0058), chosen from the
    measured profiles: Intel's compiler runs every `HSigmoid` of
    `mobilenet_v3_small` (the gate of its squeeze and excitation blocks) as
    a SHAVE layer of its own, while it fuses a clamp into the DPU
    convolution before it.

    `hard_sigmoid(y) = max(0, min(1, alpha * y + beta))`, and when `y` is
    `conv2d(x, W, b)` read by nothing else, with `W` and `b` constants read
    by nothing else, `alpha * y + beta` is `conv2d(x, alpha * W,
    alpha * b + beta)`: the pass scales the filter and the bias in place
    (computed in double, stored as f32: one rounding per element) and
    replaces the hard sigmoid with `npu.clamp {min = 0, max = 1}`. A
    convolution without a bias is left alone, because creating one would
    add an op.

    **The rewrite moves no op.** The constants change in place and the
    clamp takes the hard sigmoid's place, so the module has the same ops
    in the same order and every calibration key (`op:<I>`) still names the
    value it was computed for. The convolution's output is never
    quantized, since a hard sigmoid reads it, and the clamp computes what
    the hard sigmoid computed. Were a contraction to read the clamp, the
    calibration file's producer check would refuse the module rather than
    quantize it. The pass therefore runs before `npu-quantize`, and the
    member's committed calibration file applies unchanged.
  }];
  let dependentDialects = ["::mlir::npu::NPUDialect"];
}

#endif // NPU_TRANSFORMS_PASSES
