//===- OVIROps.td - ovir dialect operations ----------------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The op set of the ovir dialect: the OpenVINO operations the lowering of the
// npu dialect emits, and nothing more (law 2, ADR 0032). The opset version of
// each is pinned by its class arguments; ADR 0032 says why each version.
//
// Every op's description carries two machine read lines:
//
//     OpenVINO: <Type>-<version>.
//     Serves: <npu op>[, <npu op>...].
//
// scripts/ovir_coverage.py checks the first against the class arguments and
// the second against the npu dialect, and checks that every op and every
// verifier rule has its lit test.
//
// Attribute names are the OpenVINO specification's, except where that name
// is not an MLIR identifier; the op's description says so, and the serializer
// writes the specification's spelling.
//
//===----------------------------------------------------------------------===//

#ifndef OVIR_OPS
#define OVIR_OPS

include "NPU/Dialect/OVIR/IR/OVIRDialect.td"
include "NPU/Dialect/OVIR/IR/OVIRTypes.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Infrastructure.
//===----------------------------------------------------------------------===//

def OVIR_ConstantOp
    : OVIR_Op<"Constant", "Const", 1, [Pure, ConstantLike]> {
  let summary = "A constant tensor, stored in the weights file.";
  let description = [{
    OpenVINO: Const-1.
    Serves: npu.constant, npu.conv2d, npu.batch_norm, npu.layer_norm, npu.reshape, npu.transpose, npu.slice, npu.quantize, npu.dequantize.

    ```mlir
    %w = ovir.Constant dense<1.000000e+00> : tensor<8x3x3x3xf16>
    ```

    The operation is Constant-1; its layer type in the IR is `Const`, which
    is what `read_model` needs to load the data from the weights file (a
    layer typed `Constant` parses and then holds no data), so `Const` is what
    this op carries and the serializer writes.

    The specification's attributes `element_type` and `shape` are the value's
    type, which is the result type; the serializer writes them from it, and
    the data into the `.bin` file at the layer's `offset` and `size`. The
    value must be a dense elements attribute of integers or floats, because
    those are the ones whose bytes the serializer can write exactly.

    Besides `npu.constant` it holds every tensor that OpenVINO takes as an
    input and that the lowering makes up: a reshaped filter or bias
    (`npu.conv2d`), MVN's axes and the scale and bias (`npu.layer_norm`),
    a target shape, an order, slice bounds, and the limits, scales and zero
    points of the quantization patterns.
  }];
  let arguments = (ins ElementsAttr:$value);
  let results = (outs OVIR_AnyTensor:$result);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasFolder = 1;
}

def OVIR_ConvertOp : OVIR_Op<"Convert", "Convert", 1, [Pure]> {
  let summary = "Elementwise conversion to `destination_type`.";
  let description = [{
    OpenVINO: Convert-1.
    Serves: npu.dequantize, npu.constant.

    ```mlir
    %h = ovir.Convert %x {destination_type = f16}
        : (tensor<1x3x224x224xf32>) -> tensor<1x3x224x224xf16>
    ```

    The precision decisions of the lowering are written with this op
    (ADR 0033): the f32 model inputs become f16 at the entry, the f16
    results become f32 at the exit, and a quantized weight becomes the
    compute type before its scale is applied. `npu.constant` appears in the
    Serves line because the entry and exit converts belong to no single
    `npu` op; the function signature is the imported one.

    `destination_type` is the result's element type, written twice as the
    specification has it: the verifier checks they agree. The shape is
    unchanged.
  }];
  let arguments = (ins OVIR_AnyTensor:$input, TypeAttr:$destination_type);
  let results = (outs OVIR_AnyTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Elementwise arithmetic.
//===----------------------------------------------------------------------===//

// A binary arithmetic op with OpenVINO's auto_broadcast. `numpy` is the
// default and the only value the lowering writes; `none` requires equal
// shapes. `pdpd` is not represented.
class OVIR_BinaryOp<string mnemonic>
    : OVIR_Op<mnemonic, mnemonic, 1, [Pure]> {
  let arguments = (ins
      OVIR_FloatTensor:$lhs,
      OVIR_FloatTensor:$rhs,
      DefaultValuedAttr<StrAttr, "\"numpy\"">:$auto_broadcast
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_AddOp : OVIR_BinaryOp<"Add"> {
  let summary = "Elementwise addition with broadcasting.";
  let description = [{
    OpenVINO: Add-1.
    Serves: npu.add, npu.conv2d, npu.layer_norm.

    `npu.add` lowers to this op one to one. It also adds a convolution's
    bias, reshaped to `[1, C, 1, 1]` (OpenVINO's Convolution has no bias
    input), and the bias after a layer norm's MVN. The operands and result
    share one float element type; with `numpy` broadcasting the result shape
    is the broadcast shape.
  }];
}

def OVIR_MultiplyOp : OVIR_BinaryOp<"Multiply"> {
  let summary = "Elementwise multiplication with broadcasting.";
  let description = [{
    OpenVINO: Multiply-1.
    Serves: npu.mul, npu.layer_norm, npu.dequantize.

    `npu.mul` one to one; the scale after a layer norm's MVN; and the scale
    of a dequantized constant (ADR 0024). Same rules as `ovir.Add`.
  }];
}

def OVIR_SubtractOp : OVIR_BinaryOp<"Subtract"> {
  let summary = "Elementwise subtraction with broadcasting.";
  let description = [{
    OpenVINO: Subtract-1.
    Serves: npu.dequantize.

    The zero point of a dequantized constant, written only when some zero
    point is not 0 (ADR 0024). Same rules as `ovir.Add`.
  }];
}

//===----------------------------------------------------------------------===//
// Activations.
//===----------------------------------------------------------------------===//

class OVIR_UnaryOp<string mnemonic, int version>
    : OVIR_Op<mnemonic, mnemonic, version, [Pure]> {
  let arguments = (ins OVIR_FloatTensor:$input);
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_ReluOp : OVIR_UnaryOp<"Relu", 1> {
  let summary = "`max(0, x)`.";
  let description = [{
    OpenVINO: Relu-1.
    Serves: npu.relu.

    The result type is the input type. OpenVINO's own serializer spells the
    layer type `ReLU`; `read_model` accepts the opset name `Relu`, which is
    what this dialect and its serializer use.
  }];
}

def OVIR_SigmoidOp : OVIR_UnaryOp<"Sigmoid", 1> {
  let summary = "`1 / (1 + exp(-x))`.";
  let description = [{
    OpenVINO: Sigmoid-1.
    Serves: npu.sigmoid.

    The result type is the input type.
  }];
}

def OVIR_HSwishOp : OVIR_UnaryOp<"HSwish", 4> {
  let summary = "`x * min(max(x + 3, 0), 6) / 6`.";
  let description = [{
    OpenVINO: HSwish-4.
    Serves: npu.hard_swish.

    The same function as `npu.hard_swish`, `x * max(0, min(1, x / 6 +
    0.5))`, and the first opset that has it. The result type is the input
    type.
  }];
}

def OVIR_HSigmoidOp : OVIR_UnaryOp<"HSigmoid", 5> {
  let summary = "`min(max(x + 3, 0), 6) / 6`.";
  let description = [{
    OpenVINO: HSigmoid-5.
    Serves: npu.hard_sigmoid.

    `npu.hard_sigmoid` with `alpha = 1/6` and `beta = 0.5`, the only values
    in the census (MobileNetV3-Small's squeeze and excitation gate), is this
    function exactly; the lowering refuses any other alpha or beta by name
    rather than emit a second op for values no suite model has. The result
    type is the input type.
  }];
}

def OVIR_GeluOp : OVIR_Op<"Gelu", "Gelu", 7, [Pure]> {
  let summary = "The Gaussian error linear unit.";
  let description = [{
    OpenVINO: Gelu-7.
    Serves: npu.gelu.

    ```mlir
    %y = ovir.Gelu %x {approximation_mode = "ERF"}
        : (tensor<1x197x768xf16>) -> tensor<1x197x768xf16>
    ```

    Gelu-7 is the first version with `approximation_mode`; `ERF`, the
    default, is the exact form `0.5 * x * (1 + erf(x / sqrt(2)))` that
    `npu.gelu` is. `TANH` is the specification's other value and is
    accepted. The result type is the input type.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$input,
      DefaultValuedAttr<StrAttr, "\"ERF\"">:$approximation_mode
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_ClampOp : OVIR_Op<"Clamp", "Clamp", 1, [Pure]> {
  let summary = "Clamps each element to `[min, max]`.";
  let description = [{
    OpenVINO: Clamp-1.
    Serves: npu.clamp.

    ```mlir
    %y = ovir.Clamp %x {max = 6.000000e+00 : f64, min = 0.000000e+00 : f64}
        : (tensor<1x32x112x112xf16>) -> tensor<1x32x112x112xf16>
    ```

    `min` and `max` are `f64`, the specification's `float` (OpenVINO holds
    them as doubles); the lowering widens `npu.clamp`'s f32 bounds exactly.
    OpenVINO refuses `min > max`, and so does the verifier. The result type
    is the input type.
  }];
  let arguments = (ins OVIR_FloatTensor:$input, F64Attr:$min, F64Attr:$max);
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Convolutions and pooling.
//===----------------------------------------------------------------------===//

def OVIR_ConvolutionOp : OVIR_Op<"Convolution", "Convolution", 1, [Pure]> {
  let summary = "Convolution without groups and without bias.";
  let description = [{
    OpenVINO: Convolution-1.
    Serves: npu.conv2d.

    ```mlir
    %y = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>,
                                  pads_begin = array<i64: 3, 3>,
                                  pads_end = array<i64: 3, 3>,
                                  strides = array<i64: 2, 2>}
        : (tensor<1x3x224x224xf16>, tensor<64x3x7x7xf16>)
        -> tensor<1x64x112x112xf16>
    ```

    `npu.conv2d` with `group = 1`. Input `[N, C_IN, H, W]`, filter
    `[C_OUT, C_IN, kH, kW]`, output `[N, C_OUT, outH, outW]`; the bias is a
    separate `ovir.Add`. The window per spatial axis is
    `floor((in + pad_begin + pad_end - (dilation * (k - 1) + 1)) / stride) + 1`,
    which must be at least 1.

    `auto_pad` is in the op with the specification's default, `explicit`,
    which is the only value represented: the lowering always writes the pads,
    and `same_upper`, `same_lower` and `valid` would make the pads a function
    of the shapes that this dialect does not implement. Only two spatial
    axes are represented, because only `npu.conv2d` lowers here.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$input,
      OVIR_FloatTensor:$filter,
      DenseI64ArrayAttr:$strides,
      DenseI64ArrayAttr:$pads_begin,
      DenseI64ArrayAttr:$pads_end,
      DenseI64ArrayAttr:$dilations,
      DefaultValuedAttr<StrAttr, "\"explicit\"">:$auto_pad
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input `,` $filter attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_GroupConvolutionOp
    : OVIR_Op<"GroupConvolution", "GroupConvolution", 1, [Pure]> {
  let summary = "Grouped convolution without bias.";
  let description = [{
    OpenVINO: GroupConvolution-1.
    Serves: npu.conv2d.

    ```mlir
    %y = ovir.GroupConvolution %x, %w {dilations = array<i64: 1, 1>,
                                       pads_begin = array<i64: 1, 1>,
                                       pads_end = array<i64: 1, 1>,
                                       strides = array<i64: 1, 1>}
        : (tensor<1x144x56x56xf16>, tensor<144x1x1x3x3xf16>)
        -> tensor<1x144x56x56xf16>
    ```

    `npu.conv2d` with `group > 1`: the depthwise convolutions of the
    MobileNets and EfficientNet. The filter is
    `[GROUPS, C_OUT / GROUPS, C_IN / GROUPS, kH, kW]`, which is the ONNX
    filter `[C_OUT, C_IN / GROUPS, kH, kW]` reshaped without moving an
    element. Same attributes, window and `auto_pad` rule as
    `ovir.Convolution`.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$input,
      OVIR_FloatTensor:$filter,
      DenseI64ArrayAttr:$strides,
      DenseI64ArrayAttr:$pads_begin,
      DenseI64ArrayAttr:$pads_end,
      DenseI64ArrayAttr:$dilations,
      DefaultValuedAttr<StrAttr, "\"explicit\"">:$auto_pad
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input `,` $filter attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_MaxPoolOp : OVIR_Op<"MaxPool", "MaxPool", 1, [Pure]> {
  let summary = "Max pooling, one output.";
  let description = [{
    OpenVINO: MaxPool-1.
    Serves: npu.max_pool2d.

    ```mlir
    %y = ovir.MaxPool %x {kernel = array<i64: 3, 3>, pads_begin = array<i64: 1, 1>,
                          pads_end = array<i64: 1, 1>, strides = array<i64: 2, 2>}
        : (tensor<1x64x112x112xf16>) -> tensor<1x64x56x56xf16>
    ```

    Version 1 rather than 8 or 14: those add dilations and a second output
    (the indices), which `npu.max_pool2d` has neither of, and version 1 is
    the same computation with one output. `rounding_type` (default `floor`)
    and `auto_pad` (default `explicit`) are in the op; only the defaults are
    represented, because the census has no `ceil_mode` pool and the lowering
    writes explicit pads.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$input,
      DenseI64ArrayAttr:$strides,
      DenseI64ArrayAttr:$pads_begin,
      DenseI64ArrayAttr:$pads_end,
      DenseI64ArrayAttr:$kernel,
      DefaultValuedAttr<StrAttr, "\"floor\"">:$rounding_type,
      DefaultValuedAttr<StrAttr, "\"explicit\"">:$auto_pad
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_AvgPoolOp : OVIR_Op<"AvgPool", "AvgPool", 1, [Pure]> {
  let summary = "Average pooling.";
  let description = [{
    OpenVINO: AvgPool-1.
    Serves: npu.avg_pool2d.

    ```mlir
    %y = ovir.AvgPool %x {exclude_pad = true, kernel = array<i64: 7, 7>,
                          pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>,
                          strides = array<i64: 1, 1>}
        : (tensor<1x512x7x7xf16>) -> tensor<1x512x1x1xf16>
    ```

    The specification's attribute `exclude-pad` is spelled `exclude_pad`
    here, because an MLIR attribute name cannot hold a hyphen; the serializer
    writes `exclude-pad`. It is required, as in the specification, and the
    lowering sets it to `true`: `npu.avg_pool2d` divides by the number of
    input elements in the window. Version 1, for the reason MaxPool is;
    the same `rounding_type` and `auto_pad` rule. With `exclude_pad`, every
    pad is smaller than the kernel extent on its axis, as OpenVINO's shape
    inference checks and as `npu.avg_pool2d` requires: a window wholly in
    the padding would average nothing.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$input,
      DenseI64ArrayAttr:$strides,
      DenseI64ArrayAttr:$pads_begin,
      DenseI64ArrayAttr:$pads_end,
      DenseI64ArrayAttr:$kernel,
      BoolAttr:$exclude_pad,
      DefaultValuedAttr<StrAttr, "\"floor\"">:$rounding_type,
      DefaultValuedAttr<StrAttr, "\"explicit\"">:$auto_pad
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Contractions and normalizations.
//===----------------------------------------------------------------------===//

def OVIR_MatMulOp : OVIR_Op<"MatMul", "MatMul", 1, [Pure]> {
  let summary = "Matrix product with optional transposes and batch broadcasting.";
  let description = [{
    OpenVINO: MatMul-1.
    Serves: npu.matmul.

    ```mlir
    %y = ovir.MatMul %x, %w : (tensor<1x197x192xf16>, tensor<192x576xf16>)
        -> tensor<1x197x576xf16>
    ```

    `transpose_a` and `transpose_b` (default `false`, the only value the
    lowering writes) swap the last two axes of an operand before the
    product. With rank 2 or more on both sides the semantics are ONNX
    MatMul's, which `npu.matmul` is. OpenVINO also promotes a rank 1
    operand; that is not represented, as in the npu dialect.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$lhs,
      OVIR_FloatTensor:$rhs,
      DefaultValuedAttr<BoolAttr, "false">:$transpose_a,
      DefaultValuedAttr<BoolAttr, "false">:$transpose_b
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_BatchNormInferenceOp
    : OVIR_Op<"BatchNormInference", "BatchNormInference", 5, [Pure]> {
  let summary = "Inference batch normalization over axis 1.";
  let description = [{
    OpenVINO: BatchNormInference-5.
    Serves: npu.batch_norm.

    ```mlir
    %y = ovir.BatchNormInference %x, %gamma, %beta, %mean, %var
        {epsilon = 9.9999997473787516E-6 : f64}
        : (tensor<1x8x8x8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>,
           tensor<8xf16>) -> tensor<1x8x8x8xf16>
    ```

    Version 5 puts the data first, in the order of `npu.batch_norm` and
    ONNX; version 1 has the same computation with `data` third. The input
    has rank 2 or more with the channels on axis 1; gamma, beta, mean and
    variance are rank 1 with one element per channel; `epsilon` (`f64`, the
    specification's `float`) is at least 0, as OpenVINO checks.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$input,
      OVIR_FloatTensor:$gamma,
      OVIR_FloatTensor:$beta,
      OVIR_FloatTensor:$mean,
      OVIR_FloatTensor:$variance,
      F64Attr:$epsilon
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input `,` $gamma `,` $beta `,` $mean `,` $variance attr-dict `:`
        functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_MVNOp : OVIR_Op<"MVN", "MVN", 6, [Pure]> {
  let summary = "Mean and variance normalization over the given axes.";
  let description = [{
    OpenVINO: MVN-6.
    Serves: npu.layer_norm.

    ```mlir
    %axes = ovir.Constant dense<-1> : tensor<1xi64>
    %n = ovir.MVN %x, %axes {eps = 9.99999997E-7 : f32, eps_mode = "inside_sqrt",
                             normalize_variance = true}
        : (tensor<1x197x192xf16>, tensor<1xi64>) -> tensor<1x197x192xf16>
    ```

    `(x - mean) / sqrt(var + eps)` over `axes` with `inside_sqrt`, which is
    the normalization of `npu.layer_norm`; the lowering follows it with
    `ovir.Multiply` by the scale and `ovir.Add` of the bias. OpenVINO has no
    LayerNormalization operation in any opset, and MVN-6 is the version with
    the axes as an input and `eps_mode`.

    `axes` is a rank 1 i64 tensor from an `ovir.Constant`, each in
    `[-rank, rank)` and none repeated (`-1` and `rank - 1` are one axis), so
    there are at most rank of them, as OpenVINO checks. `eps` is positive and finite, and
    `eps_mode` is `inside_sqrt` or `outside_sqrt`. The result type is the
    input type.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$input,
      OVIR_IndexTensor:$axes,
      BoolAttr:$normalize_variance,
      F32Attr:$eps,
      StrAttr:$eps_mode
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input `,` $axes attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_ScaledDotProductAttentionOp
    : OVIR_Op<"ScaledDotProductAttention", "ScaledDotProductAttention", 13,
              [Pure]> {
  let summary = "`softmax(Q K^T * scale) V` with the default scale.";
  let description = [{
    OpenVINO: ScaledDotProductAttention-13.
    Serves: npu.scaled_dot_product_attention.

    ```mlir
    %o = ovir.ScaledDotProductAttention %q, %k, %v {causal = false}
        : (tensor<1x3x197x64xf16>, tensor<1x3x197x64xf16>, tensor<1x3x197x64xf16>)
        -> tensor<1x3x197x64xf16>
    ```

    Query `[N, ..., L, E]`, key `[N, ..., S, E]`, value `[N, ..., S, Ev]`,
    result `[N, ..., L, Ev]`, each of rank 3 or more. With no `scale` input
    the scale is `1 / sqrt(E)`, which is `npu.scaled_dot_product_attention`'s.
    The optional inputs (`attention_mask`, `scale`, `sink`) are not
    represented, because no suite attention has a mask or a scale (ADR
    0022), and the leading axes of the three operands must be equal rather
    than broadcast. Opset 13 is the first with the operation.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$query,
      OVIR_FloatTensor:$key,
      OVIR_FloatTensor:$value,
      BoolAttr:$causal
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $query `,` $key `,` $value attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Data movement.
//===----------------------------------------------------------------------===//

def OVIR_ReshapeOp : OVIR_Op<"Reshape", "Reshape", 1, [Pure]> {
  let summary = "New extents for a tensor's elements, in order.";
  let description = [{
    OpenVINO: Reshape-1.
    Serves: npu.reshape, npu.conv2d.

    ```mlir
    %s = ovir.Constant dense<[1, 512]> : tensor<2xi64>
    %r = ovir.Reshape %x, %s {special_zero = false}
        : (tensor<1x512x1x1xf16>, tensor<2xi64>) -> tensor<1x512xf16>
    ```

    `npu.reshape` one to one, with the result shape as the target; and the
    reshape of a computed filter or bias of a convolution (a dequantized
    one) into OpenVINO's layout. The target is a rank 1 i64 tensor from an
    `ovir.Constant` with one entry per result axis. As the specification
    says, one entry may be -1 (the extent that keeps the element count),
    and with `special_zero` an entry of 0 copies the input's extent on that
    axis. The resolved shape must be the result shape.
  }];
  let arguments = (ins
      OVIR_AnyTensor:$input,
      OVIR_IndexTensor:$shape,
      BoolAttr:$special_zero
  );
  let results = (outs OVIR_AnyTensor:$result);
  let assemblyFormat = [{
    $input `,` $shape attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_TransposeOp : OVIR_Op<"Transpose", "Transpose", 1, [Pure]> {
  let summary = "Permutes a tensor's axes.";
  let description = [{
    OpenVINO: Transpose-1.
    Serves: npu.transpose.

    ```mlir
    %o = ovir.Constant dense<[0, 2, 3, 1]> : tensor<4xi64>
    %t = ovir.Transpose %x, %o
        : (tensor<1x8x4x4xf16>, tensor<4xi64>) -> tensor<1x4x4x8xf16>
    ```

    Result axis `i` is input axis `input_order[i]`, with `input_order` a
    rank 1 i64 tensor from an `ovir.Constant`. An empty order reverses the
    axes, as the specification says; otherwise it holds every axis once.
  }];
  let arguments = (ins OVIR_AnyTensor:$input, OVIR_IndexTensor:$input_order);
  let results = (outs OVIR_AnyTensor:$result);
  let assemblyFormat = [{
    $input `,` $input_order attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def OVIR_ConcatOp : OVIR_Op<"Concat", "Concat", 1, [Pure]> {
  let summary = "Joins tensors along one axis.";
  let description = [{
    OpenVINO: Concat-1.
    Serves: npu.concat.

    ```mlir
    %c = ovir.Concat %a, %b {axis = 1 : i64}
        : (tensor<1x4x8x8xf16>, tensor<1x6x8x8xf16>) -> tensor<1x10x8x8xf16>
    ```

    Every input has the rank and element type of the first and matches it
    on every axis but `axis`; the result's extent there is the sum. `axis`
    may be negative, counting from the end, as the specification allows.
  }];
  let arguments = (ins Variadic<OVIR_AnyTensor>:$inputs, I64Attr:$axis);
  let results = (outs OVIR_AnyTensor:$result);
  let assemblyFormat = [{
    $inputs attr-dict `:` functional-type($inputs, results)
  }];
  let hasVerifier = 1;
}

def OVIR_SliceOp : OVIR_Op<"Slice", "Slice", 8, [Pure]> {
  let summary = "`data[start:stop:step]` per axis, ONNX's slicing.";
  let description = [{
    OpenVINO: Slice-8.
    Serves: npu.slice.

    ```mlir
    %s = ovir.Slice %x, %start, %stop, %step
        : (tensor<3x197x64xf16>, tensor<3xi64>, tensor<3xi64>, tensor<3xi64>)
        -> tensor<1x197x64xf16>
    ```

    `npu.slice` is `start = offsets`, `stop = offsets + sizes` and unit
    steps on every axis. Slice-8 rather than StridedSlice-1: its bounds are
    the slice itself, with no masks to get wrong. The three bounds are rank
    1 i64 tensors from `ovir.Constant`s of one length, at most the input
    rank, applying to the leading axes; the optional `axes` input is not
    represented. Each axis follows ONNX Slice, as OpenVINO does: a negative
    bound counts from the end; then the start is clamped to `[0, n]` and the
    stop to `[0, n]`, or for a negative step to `[0, n - 1]` and
    `[-1, n - 1]`. A step may be negative and must not be 0. This is
    Python's `slice.indices` except for a negative step with a start before
    the first element: Python's slice is empty, OpenVINO's starts at 0.
  }];
  let arguments = (ins
      OVIR_AnyTensor:$input,
      OVIR_IndexTensor:$start,
      OVIR_IndexTensor:$stop,
      OVIR_IndexTensor:$step
  );
  let results = (outs OVIR_AnyTensor:$result);
  let assemblyFormat = [{
    $input `,` $start `,` $stop `,` $step attr-dict `:`
        functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Quantization.
//===----------------------------------------------------------------------===//

def OVIR_FakeQuantizeOp : OVIR_Op<"FakeQuantize", "FakeQuantize", 1, [Pure]> {
  let summary = "Quantize to `levels` steps and back, in floating point.";
  let description = [{
    OpenVINO: FakeQuantize-1.
    Serves: npu.quantize, npu.dequantize.

    ```mlir
    %y = ovir.FakeQuantize %x, %il, %ih, %ol, %oh {levels = 256 : i64}
        : (tensor<1x64x56x56xf16>, tensor<f16>, tensor<f16>, tensor<f16>,
           tensor<f16>) -> tensor<1x64x56x56xf16>
    ```

    `npu.dequantize(npu.quantize(x))` with one set of parameters on an
    activation, per ADR 0024: `input_low = output_low = s * (qmin - z)` and
    `input_high = output_high = s * (qmax - z)`, `levels = 256`. The five
    operands share one float element type; each limit broadcasts to the
    input's shape without changing it (numpy rules, the default
    `auto_broadcast`, the only value represented). `levels` is at least 2,
    as the specification states. The result type is the input type.
  }];
  let arguments = (ins
      OVIR_FloatTensor:$input,
      OVIR_FloatTensor:$input_low,
      OVIR_FloatTensor:$input_high,
      OVIR_FloatTensor:$output_low,
      OVIR_FloatTensor:$output_high,
      I64Attr:$levels,
      DefaultValuedAttr<StrAttr, "\"numpy\"">:$auto_broadcast
  );
  let results = (outs OVIR_FloatTensor:$result);
  let assemblyFormat = [{
    $input `,` $input_low `,` $input_high `,` $output_low `,` $output_high
        attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

#endif // OVIR_OPS
