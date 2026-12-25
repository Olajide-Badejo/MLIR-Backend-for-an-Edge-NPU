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
  let hasCanonicalizer = 1;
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
    microbenchmark. SiLU stays `npu.sigmoid` then `npu.mul` at every level:
    Intel's compiler fuses the pair itself (ADR 0058). Same rules as
    `npu.add`. Canonicalization removes a multiplication by a splat one
    whose other operand already has the result type (ADR 0056).
  }];
  let hasCanonicalizer = 1;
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

//===----------------------------------------------------------------------===//
// Contractions and normalizations.
//===----------------------------------------------------------------------===//

def NPU_MatMulOp : NPU_Op<"matmul", [Pure]> {
  let summary = "Matrix product with broadcast batch dimensions.";
  let description = [{
    Census: MatMul, Gemm.
    Reachability: imported computation.

    ```mlir
    %y = npu.matmul %x, %w : (tensor<1x197x192xf32>, tensor<192x576xf32>)
        -> tensor<1x197x576xf32>
    ```

    ONNX `MatMul` semantics for operands of rank 2 or more:
    `[..., M, K] x [..., K, N] -> [broadcast(...), M, N]`. The census needs
    rank 3 by rank 2 (48 in `vit_tiny_patch16_224`), rank 2 by rank 2
    (`conv_bn_relu_stack`, the matmul microbenchmark) and every `Gemm`:
    each one in the census (13, across seven models) is a fully connected
    layer with `alpha = 1`, `beta = 1`, `transA = 0`, `transB = 1` and a
    constant weight, so it imports as this op on the transposed constant,
    then `npu.add` for the bias. The rank 1 promotion of ONNX `MatMul` is
    not in the census and not represented.

    The verifier checks one float element type, the ranks, the contracted
    extents, the batch broadcast and the result shape.
  }];
  let arguments = (ins NPU_FloatTensor:$lhs, NPU_FloatTensor:$rhs);
  let results = (outs NPU_FloatTensor:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def NPU_BatchNormOp : NPU_Op<"batch_norm", [Pure]> {
  let summary = "Inference batch normalization over the channel axis.";
  let description = [{
    Census: BatchNormalization.
    Reachability: imported computation.

    ```mlir
    %y = npu.batch_norm %x, %gamma, %beta, %mean, %var {epsilon = 9.99999974E-6 : f32}
        : (tensor<1x8x8x8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>,
           tensor<8xf32>) -> tensor<1x8x8x8xf32>
    ```

    `y = gamma * (x - mean) / sqrt(variance + epsilon) + beta` per channel
    of an NCHW input. The census finds it in one model only: v2's
    `conv_bn_relu_stack`, built by hand so that it survives. Every trained
    CNN's export folds BatchNorm into the preceding convolution, so folding
    it is not this op's concern. Canonicalization folds it into a preceding
    convolution with constant f32 parameters and no other reader, which
    rounds the weights once in f32 (ADR 0056). The four parameters
    are rank 1, one element per channel, and `epsilon` is finite and not
    negative. The result type is the input type.
  }];
  let arguments = (ins
      NPU_FloatTensor:$input,
      NPU_FloatTensor:$gamma,
      NPU_FloatTensor:$beta,
      NPU_FloatTensor:$mean,
      NPU_FloatTensor:$variance,
      F32Attr:$epsilon
  );
  let results = (outs NPU_FloatTensor:$result);
  let assemblyFormat = [{
    $input `,` $gamma `,` $beta `,` $mean `,` $variance attr-dict `:`
        functional-type(operands, results)
  }];
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def NPU_LayerNormOp : NPU_Op<"layer_norm", [Pure]> {
  let summary = "Layer normalization over the last axis, with scale and bias.";
  let description = [{
    Census: LayerNormalization.
    Reachability: imported computation.

    ```mlir
    %y = npu.layer_norm %x, %scale, %bias {epsilon = 9.99999997E-7 : f32}
        : (tensor<1x197x192xf32>, tensor<192xf32>, tensor<192xf32>)
        -> tensor<1x197x192xf32>
    ```

    `y = (x - mean) / sqrt(var + epsilon) * scale + bias`, with the mean and
    the (biased) variance over the last axis. 25 times in
    `vit_tiny_patch16_224`, every one with `axis = -1`, `epsilon = 1e-6`,
    `stash_type = 1` (statistics in f32) and both scale and bias present, so
    the op has exactly that: normalization over the last axis only, scale
    and bias required, rank 1 with the last axis's extent. The result type
    is the input type.
  }];
  let arguments = (ins
      NPU_FloatTensor:$input,
      NPU_FloatTensor:$scale,
      NPU_FloatTensor:$bias,
      F32Attr:$epsilon
  );
  let results = (outs NPU_FloatTensor:$result);
  let assemblyFormat = [{
    $input `,` $scale `,` $bias attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def NPU_ScaledDotProductAttentionOp
    : NPU_Op<"scaled_dot_product_attention", [Pure]> {
  let summary = "`softmax(Q * K^T / sqrt(D)) * V`, per batch and head.";
  let description = [{
    Census: Attention.
    Reachability: imported computation.

    ```mlir
    %o = npu.scaled_dot_product_attention %q, %k, %v
        : (tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>)
        -> tensor<1x3x197x64xf32>
    ```

    Query `[B, H, Sq, D]`, key `[B, H, Skv, D]`, value `[B, H, Skv, Dv]`,
    result `[B, H, Sq, Dv]`: the softmax runs over the key positions, and
    the scale is `1 / sqrt(D)`.

    At opset 23 the exporter writes ViT-Tiny's attention as one ONNX
    `Attention` node (12 of them), not as two MatMuls and a Softmax, so the
    suite needs this computation and not a softmax op. Every census instance
    has three rank 4 inputs, no mask, `is_causal = 0`, the default scale,
    no softcap and equal head counts for query and key, and the op has
    exactly that. OpenVINO has the same op (`ScaledDotProductAttention`);
    whether P4 emits it or a decomposition is P4's decision. If P3 pins an
    opset below 23, the export decomposes and the census is rerun
    (ADR 0022).
  }];
  let arguments = (ins
      NPU_FloatTensor:$query,
      NPU_FloatTensor:$key,
      NPU_FloatTensor:$value
  );
  let results = (outs NPU_FloatTensor:$result);
  let assemblyFormat = [{
    $query `,` $key `,` $value attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Data movement.
//===----------------------------------------------------------------------===//

def NPU_ReshapeOp : NPU_Op<"reshape", [Pure]> {
  let summary = "Gives a tensor new extents, keeping its elements in order.";
  let description = [{
    Census: Reshape, Flatten, Squeeze, Gather.
    Reachability: imported computation.

    ```mlir
    %r = npu.reshape %x : tensor<1x512x1x1xf32> to tensor<1x512xf32>
    ```

    The element count and the element type are unchanged; the row major
    order of the elements is unchanged. `Reshape` is in seven suite models
    (the flatten before every classifier, and 25 in ViT-Tiny), and three
    other census entries are the same computation: `Flatten`
    (`conv_bn_relu_stack`), `Squeeze` (36 in ViT-Tiny, after the qkv
    slices), and `Gather` with a constant scalar index (ViT-Tiny's class
    token), which imports as `npu.slice` then this op dropping the unit
    axis.

    Folds: to its input when the types are equal, and a reshape of a
    reshape to one reshape. Both are exact.
  }];
  let arguments = (ins NPU_AnyTensor:$input);
  let results = (outs NPU_AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def NPU_TransposeOp : NPU_Op<"transpose", [Pure]> {
  let summary = "Permutes a tensor's axes.";
  let description = [{
    Census: Transpose.
    Reachability: imported computation.

    ```mlir
    %t = npu.transpose %x {permutation = array<i64: 2, 0, 3, 1, 4>}
        : (tensor<1x197x3x3x64xf32>) -> tensor<3x1x3x197x64xf32>
    ```

    Result axis `i` is input axis `permutation[i]`. `Transpose` is in
    ViT-Tiny (25: ranks 3, 4 and 5) and `dilated_stack` (NCHW to NHWC). The
    permutation holds every axis exactly once.

    Folds to its input when the permutation is the identity.
  }];
  let arguments = (ins NPU_AnyTensor:$input, DenseI64ArrayAttr:$permutation);
  let results = (outs NPU_AnyTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def NPU_ConcatOp : NPU_Op<"concat", [Pure]> {
  let summary = "Joins tensors along one axis.";
  let description = [{
    Census: Concat.
    Reachability: imported computation.

    ```mlir
    %c = npu.concat %a, %b, %c {axis = 1 : i64}
        : (tensor<1x4x8x8xf32>, tensor<1x6x8x8xf32>, tensor<1x2x8x8xf32>)
        -> tensor<1x12x8x8xf32>
    ```

    `Concat` is in `inception_block` (three branches, axis 1) and ViT-Tiny
    (the class token before the patch tokens, axis 1). Every input has the
    rank and element type of the first and matches it on every axis but
    `axis`, which is in `[0, rank)`: the importer resolves a negative ONNX
    axis so no later phase has to. The result extent on `axis` is the sum.
  }];
  let arguments = (ins Variadic<NPU_AnyTensor>:$inputs, I64Attr:$axis);
  let results = (outs NPU_AnyTensor:$result);
  let assemblyFormat = [{
    $inputs attr-dict `:` functional-type($inputs, results)
  }];
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def NPU_SliceOp : NPU_Op<"slice", [Pure]> {
  let summary = "A static, unit stride sub-tensor.";
  let description = [{
    Census: Slice, Gather.
    Reachability: imported computation.

    ```mlir
    %s = npu.slice %x {offsets = array<i64: 2, 0, 0, 0, 0>,
                       sizes = array<i64: 1, 1, 3, 197, 64>}
        : (tensor<3x1x3x197x64xf32>) -> tensor<1x1x3x197x64xf32>
    ```

    One offset and one size per axis; the result shape is `sizes`. `Slice`
    is 36 times in ViT-Tiny, splitting the fused qkv projection, every one
    with constant starts and ends on one axis and no steps, so the op has
    unit strides only. A `Gather` of a constant scalar index (ViT-Tiny's
    class token, `x[:, 0]`) is the same computation followed by
    `npu.reshape`. Every slice lies inside the input with sizes of at
    least 1.
  }];
  let arguments = (ins
      NPU_AnyTensor:$input,
      DenseI64ArrayAttr:$offsets,
      DenseI64ArrayAttr:$sizes
  );
  let results = (outs NPU_AnyTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// Quantization (ADR 0024).
//===----------------------------------------------------------------------===//

// The parameters both quantization ops carry. Per tensor: no `axis`, one
// scale, one zero point. Per channel: `axis`, and one scale and one zero
// point per element along it.
class NPU_QuantizationOp<string mnemonic, TypeConstraint inputType,
                         TypeConstraint resultType>
    : NPU_Op<mnemonic, [Pure]> {
  let arguments = (ins
      inputType:$input,
      DenseF32ArrayAttr:$scales,
      DenseI64ArrayAttr:$zero_points,
      OptionalAttr<I64Attr>:$axis
  );
  let results = (outs resultType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
  let hasVerifier = 1;
}

def NPU_QuantizeOp
    : NPU_QuantizationOp<"quantize", NPU_FloatTensor, NPU_QuantizedTensor> {
  let summary = "Float to 8 bit: `saturate(round(x / scale) + zero_point)`.";
  let description = [{
    Census: QuantizeLinear.
    Reachability: imported computation.

    ```mlir
    %q = npu.quantize %x {scales = array<f32: 0.0235>, zero_points = array<i64: -3>}
        : tensor<1x64x56x56xf32> to tensor<1x64x56x56xi8>
    ```

    ONNX `QuantizeLinear` semantics: `q = saturate(round_half_to_even(x /
    s) + z)`, to `i8` (signed, -128 to 127) or `ui8` (0 to 255). No FP32
    suite model contains one; spec Section 14 requires INT8, P7's
    quantization pass creates them, and ONNX `QuantizeLinear` is their
    importable form. The census records that need under `quantization`.

    The representation is ADR 0024's: explicit ops on the edges of a float
    graph, which lower one to one to OpenVINO's `FakeQuantize` (a quantize
    followed by a dequantize with the same parameters). The verifier
    requires the shape to be unchanged, one scale and one zero point per
    tensor, or per element along `axis`, scales finite and positive, and
    zero points inside the storage type's range.
  }];
}

def NPU_DequantizeOp
    : NPU_QuantizationOp<"dequantize", NPU_DequantizableTensor, NPU_FloatTensor> {
  let summary = "8 bit or i32 to float: `(q - zero_point) * scale`.";
  let description = [{
    Census: DequantizeLinear.
    Reachability: imported computation.

    ```mlir
    %w = npu.dequantize %wq {axis = 0 : i64, scales = array<f32: 0.01, 0.02>,
                             zero_points = array<i64: 0, 0>}
        : tensor<2x3x3x3xi8> to tensor<2x3x3x3xf32>
    ```

    ONNX `DequantizeLinear` semantics, from `i8`, `ui8`, or `i32` for a
    quantized bias, whose zero points must all be 0. A dequantized
    activation, weight or bias feeds the float op that uses it: a quantized
    convolution is `npu.conv2d` over dequantized operands (ADR 0024). Same
    parameter rules as `npu.quantize`.
  }];
}

#endif // NPU_OPS
