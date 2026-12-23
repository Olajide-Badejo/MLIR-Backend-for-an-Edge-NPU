//===- NPUOps.td - npu dialect operations ------------------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The op set of the npu dialect, which is the suite op census and nothing
// more (law 2, ADR 0022).
//
// Every op's description carries two machine read lines:
//
//     Census: <ONNX op type>[, <ONNX op type>...].
//     Reachability: imported computation.   (or: structural.)
//
// scripts/dialect_coverage.py checks the first against
// experiments/p2/op_census.json; scripts/check-reachability.py reads the
// second. Both live in the description, as in v2 (e1a94d3), so that changing
// either changes this file and the generated docs/DIALECT_REFERENCE.md, and
// both are reviewed.
//
// Every op has value semantics and a hand written verifier (NPUOps.cpp).
// Results are written out in full rather than inferred, and the verifier
// checks each one against the type derived from the operands.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_OPS
#define NPU_OPS

include "NPU/Dialect/NPU/IR/NPUDialect.td"
include "NPU/Dialect/NPU/IR/NPUTypes.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// npu.constant
//===----------------------------------------------------------------------===//

def NPU_ConstantOp : NPU_Op<"constant", [Pure, ConstantLike]> {
  let summary = "A constant tensor: a weight, a bias or another initializer.";
  let description = [{
    Census: initializer.
    Reachability: imported computation.

    ```mlir
    %w = npu.constant dense<1.000000e+00> : tensor<8x3x3x3xf32>
    ```

    Holds an ONNX initializer. Every suite model has them, from 4 in
    `depthwise_separable` to 166 in `efficientnet_b0`. The value's type is the result
    type, so the custom form prints it once; the generic form, which carries
    both, is refused when they differ.

    Any element type of the dialect is allowed, because quantized weights
    are `i8` or `ui8` constants and a quantized bias is an `i32` one
    (ADR 0024).
  }];

  let arguments = (ins ElementsAttr:$value);
  let results = (outs NPU_AnyTensor:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Elementwise ops.
//===----------------------------------------------------------------------===//

// A binary op with numpy broadcasting. Both operands and the result share
// one float element type; the result shape is the broadcast of the two.
class NPU_BroadcastBinaryOp<string mnemonic> : NPU_Op<mnemonic, [Pure]> {
  let arguments = (ins NPU_FloatTensor:$lhs, NPU_FloatTensor:$rhs);
  let results = (outs NPU_FloatTensor:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

// A unary op whose result type is its input type.
class NPU_UnaryOp<string mnemonic> : NPU_Op<mnemonic, [Pure]> {
  let arguments = (ins NPU_FloatTensor:$input);
  let results = (outs NPU_FloatTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def NPU_AddOp : NPU_BroadcastBinaryOp<"add"> {
  let summary = "Elementwise addition with numpy broadcasting.";
  let description = [{
    Census: Add, Gemm.
    Reachability: imported computation.

    ```mlir
    %r = npu.add %a, %b : (tensor<1x197x192xf32>, tensor<192xf32>)
        -> tensor<1x197x192xf32>
    ```

    `Add` is in eight suite models and the elementwise microbenchmark: the
    residual additions of the CNNs (same shapes), and in ViT-Tiny the bias
    of every MatMul (a rank 1 `[192]`, `[576]` or `[768]` against a rank 3
    sequence) and the position embedding. A `Gemm` imports as `npu.matmul`
    then this op, for its bias. Either operand may be the broadcast one, as
    numpy and OpenVINO's `Add` allow, so the importer never commutes or
    expands an operand.

    The verifier requires one float element type, shapes that broadcast, and
    a result shape equal to the broadcast shape.
  }];
}

def NPU_MulOp : NPU_BroadcastBinaryOp<"mul"> {
  let summary = "Elementwise multiplication with numpy broadcasting.";
  let description = [{
    Census: Mul.
    Reachability: imported computation.

    ```mlir
    %r = npu.mul %s, %x : (tensor<1x96x1x1xf32>, tensor<1x96x14x14xf32>)
        -> tensor<1x96x14x14xf32>
    ```

    `Mul` is in `efficientnet_b0` (65: SiLU written as `x * sigmoid(x)`,
    and the squeeze and excitation scale), `mobilenet_v3_small` (9, the
    squeeze and excitation scale, broadcast operand on the left),
    `resnet_block` (a per channel scale) and the elementwise
    microbenchmark. SiLU stays `npu.sigmoid` then `npu.mul`: fusing it is a
    P8 decision. Same rules as `npu.add`.
  }];
}

def NPU_ReluOp : NPU_UnaryOp<"relu"> {
  let summary = "Rectified linear unit, `max(x, 0)`.";
  let description = [{
    Census: Relu, Clip.
    Reachability: imported computation.

    ```mlir
    %r = npu.relu %x : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
    ```

    `Relu` is in nine suite models. A `Clip` with a lower bound of 0 and no
    upper bound (`dilated_stack`) is the same computation and imports to
    this op. The result type is the input type.
  }];
}

def NPU_ClampOp : NPU_UnaryOp<"clamp"> {
  let summary = "Clamps each element to `[min, max]`.";
  let description = [{
    Census: Clip.
    Reachability: imported computation.

    ```mlir
    %r = npu.clamp %x {max = 6.000000e+00 : f32, min = 0.000000e+00 : f32}
        : (tensor<1x32x112x112xf32>) -> tensor<1x32x112x112xf32>
    ```

    `Clip` with both bounds: ReLU6, 35 times in `mobilenet_v2`, always
    `[0, 6]`. The bounds are attributes because the census shows them always
    constant. They must be finite with `min <= max`; a `Clip` with only a
    lower bound of 0 is `npu.relu` instead. The result type is the input
    type.
  }];
  let arguments = (ins NPU_FloatTensor:$input, F32Attr:$min, F32Attr:$max);
}

def NPU_SigmoidOp : NPU_UnaryOp<"sigmoid"> {
  let summary = "The logistic function, `1 / (1 + exp(-x))`.";
  let description = [{
    Census: Sigmoid.
    Reachability: imported computation.

    ```mlir
    %r = npu.sigmoid %x : (tensor<1x32x112x112xf32>) -> tensor<1x32x112x112xf32>
    ```

    65 times in `efficientnet_b0`: half of each SiLU, and the gate of each
    squeeze and excitation block. The result type is the input type.
  }];
}

def NPU_HardSigmoidOp : NPU_UnaryOp<"hard_sigmoid"> {
  let summary = "`max(0, min(1, alpha * x + beta))`.";
  let description = [{
    Census: HardSigmoid.
    Reachability: imported computation.

    ```mlir
    %r = npu.hard_sigmoid %x {alpha = 0.166666672 : f32, beta = 5.000000e-01 : f32}
        : (tensor<1x16x1x1xf32>) -> tensor<1x16x1x1xf32>
    ```

    9 times in `mobilenet_v3_small`, the gate of squeeze and excitation,
    always with `alpha = 1/6` and `beta = 0.5`. Both must be finite. The
    result type is the input type.
  }];
  let arguments = (ins NPU_FloatTensor:$input, F32Attr:$alpha, F32Attr:$beta);
}

def NPU_HardSwishOp : NPU_UnaryOp<"hard_swish"> {
  let summary = "`x * max(0, min(1, x / 6 + 0.5))`.";
  let description = [{
    Census: HardSwish.
    Reachability: imported computation.

    ```mlir
    %r = npu.hard_swish %x : (tensor<1x16x112x112xf32>) -> tensor<1x16x112x112xf32>
    ```

    19 times in `mobilenet_v3_small`, on rank 4 activations and once on the
    rank 2 classifier. The exporter writes it as one `HardSwish` node, not
    as a decomposition. The result type is the input type.
  }];
}

def NPU_GeluOp : NPU_UnaryOp<"gelu"> {
  let summary = "The Gaussian error linear unit, `x * Phi(x)`, exact form.";
  let description = [{
    Census: Gelu.
    Reachability: imported computation.

    ```mlir
    %r = npu.gelu %x : (tensor<1x197x768xf32>) -> tensor<1x197x768xf32>
    ```

    12 times in `vit_tiny_patch16_224`, every one with
    `approximate = "none"`: the erf form, `0.5 * x * (1 + erf(x / sqrt(2)))`.
    The tanh approximation is not in the census and so not in this op. The
    result type is the input type.
  }];
}

//===----------------------------------------------------------------------===//
// Windowed ops: convolution and pooling.
//===----------------------------------------------------------------------===//

def NPU_Conv2DOp : NPU_Op<"conv2d", [Pure]> {
  let summary = "Two dimensional grouped convolution with an optional bias.";
  let description = [{
    Census: Conv.
    Reachability: imported computation.

    ```mlir
    %y = npu.conv2d %x, %w, %b {dilations = array<i64: 1, 1>, group = 1 : i64,
                                pads = array<i64: 3, 3, 3, 3>,
                                strides = array<i64: 2, 2>}
        : (tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>)
        -> tensor<1x64x112x112xf32>
    ```

    `Conv` is in every suite model and in the conv and depthwise
    microbenchmarks: 20 in `resnet18`, 52 in each MobileNet, 81 in
    `efficientnet_b0`, ViT-Tiny's patch embedding (kernel 16, stride 16).
    What the census needs, and so what this op holds: NCHW input, a filter
    `(outputChannels, inputChannels / group, kernelHeight, kernelWidth)`,
    a `group` that is 1 or equal to the channel count (depthwise, 3 by 3 and
    5 by 5), dilations of 1, 2 and 3, asymmetric pads (`dilated_stack`), and
    a bias on every trained convolution (the exporter folds BatchNorm into
    it).

    `pads` is ONNX order, `top, left, bottom, right`; `strides` and
    `dilations` are height then width. The output extent is the shared
    window formula (`NPUShapeUtils.h`, floor rounding; ONNX `Conv` has no
    ceil mode). The verifier checks the ranks, one float element type, the
    attribute arities and values, the group's divisibility, the filter's
    second dimension, the bias length and the result shape
    `[N, outputChannels, outH, outW]`.
  }];

  let arguments = (ins
      NPU_FloatTensor:$input,
      NPU_FloatTensor:$filter,
      Optional<NPU_FloatTensor>:$bias,
      DenseI64ArrayAttr:$strides,
      DenseI64ArrayAttr:$pads,
      DenseI64ArrayAttr:$dilations,
      DefaultValuedAttr<I64Attr, "1">:$group
  );
  let results = (outs NPU_FloatTensor:$result);
  let assemblyFormat = [{
    $input `,` $filter (`,` $bias^)? attr-dict `:`
        functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

// The two pools share their operands and their shape rule. Neither has
// dilation or ceil_mode: every pool in the census has unit dilation and
// ceil_mode = 0 (law 2).
class NPU_Pool2DOp<string mnemonic> : NPU_Op<mnemonic, [Pure]> {
  let arguments = (ins
      NPU_FloatTensor:$input,
      DenseI64ArrayAttr:$kernel,
      DenseI64ArrayAttr:$strides,
      DenseI64ArrayAttr:$pads
  );
  let results = (outs NPU_FloatTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def NPU_MaxPool2DOp : NPU_Pool2DOp<"max_pool2d"> {
  let summary = "Two dimensional max pooling.";
  let description = [{
    Census: MaxPool.
    Reachability: imported computation.

    ```mlir
    %y = npu.max_pool2d %x {kernel = array<i64: 3, 3>,
                            pads = array<i64: 1, 1, 1, 1>,
                            strides = array<i64: 2, 2>}
        : (tensor<1x64x112x112xf32>) -> tensor<1x64x56x56xf32>
    ```

    `MaxPool` is in `resnet18` (kernel 3, stride 2, pads 1), `lenet` and
    `lenet_batched` (kernel 2, stride 2), and the pooling microbenchmark.
    The maximum over each window; padding never wins. The verifier checks
    the rank, the element type, the attributes and the result shape
    `[N, C, outH, outW]` from the shared window formula.
  }];
}

def NPU_AvgPool2DOp : NPU_Pool2DOp<"avg_pool2d"> {
  let summary = "Two dimensional average pooling, padding excluded.";
  let description = [{
    Census: AveragePool, GlobalAveragePool, ReduceMean.
    Reachability: imported computation.

    ```mlir
    %y = npu.avg_pool2d %x {kernel = array<i64: 7, 7>,
                            pads = array<i64: 0, 0, 0, 0>,
                            strides = array<i64: 1, 1>}
        : (tensor<1x512x7x7xf32>) -> tensor<1x512x1x1xf32>
    ```

    The mean over each window, dividing by the number of input elements in
    the window, not counting padding (ONNX `count_include_pad = 0`).

    One op for three census entries, because they are one computation:
    `ReduceMean` over axes `[-1, -2]` with `keepdims = 1` is the global
    average pool of every trained CNN (1 in `resnet18` and `mobilenet_v2`,
    10 in `mobilenet_v3_small`, 17 in `efficientnet_b0`, most of them
    squeeze and excitation); `GlobalAveragePool` (`conv_bn_relu_stack`)
    is the same; and `AveragePool` with a whole extent kernel
    (`depthwise_separable`) is too. All import as this op with the kernel
    equal to the spatial extent. The pooling microbenchmark sweeps it with
    smaller windows. No census pool has padding, so the two padding
    conventions never differ in the suite; the importer refuses
    `count_include_pad = 1` with nonzero pads rather than ignore it.
  }];
}

#endif // NPU_OPS
