// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// Every ovir op as an OpenVINO IR layer: its type and opset version, and its
// data attributes in the specification's names and spellings (ADR 0032, ADR
// 0035). Integer lists are written "1, 1", floats as the 17 significant
// digits that recover the value, booleans as true and false, and AvgPool's
// exclude_pad as the specification's exclude-pad. An op with no attributes
// has no data element.

// RUN: npu-translate %s --ovir-to-ir --ir-weights=%t.bin | FileCheck %s

// CHECK: <layer id="5" name="add" type="Add" version="opset1">
// CHECK-NEXT: <data auto_broadcast="numpy" />
// CHECK: <layer id="6" name="multiply" type="Multiply" version="opset1">
// CHECK-NEXT: <data auto_broadcast="none" />
// CHECK: <layer id="7" name="subtract" type="Subtract" version="opset1">
// CHECK-NEXT: <data auto_broadcast="numpy" />
// CHECK: <layer id="8" name="relu" type="Relu" version="opset1">
// CHECK-NEXT: <input>
// CHECK: <layer id="9" name="sigmoid" type="Sigmoid" version="opset1">
// CHECK-NEXT: <input>
// CHECK: <layer id="10" name="hswish" type="HSwish" version="opset4">
// CHECK-NEXT: <input>
// CHECK: <layer id="11" name="hsigmoid" type="HSigmoid" version="opset5">
// CHECK-NEXT: <input>
// CHECK: <layer id="12" name="gelu" type="Gelu" version="opset7">
// CHECK-NEXT: <data approximation_mode="ERF" />
// CHECK: <layer id="13" name="gelu_tanh" type="Gelu" version="opset7">
// CHECK-NEXT: <data approximation_mode="TANH" />
// CHECK: <layer id="14" name="clamp" type="Clamp" version="opset1">
// CHECK-NEXT: <data min="0.10000000000000001" max="6" />
// CHECK: <layer id="15" name="w" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="f16" shape="4, 4, 3, 3" offset="0" size="288" />
// CHECK: <layer id="16" name="convolution" type="Convolution" version="opset1">
// CHECK-NEXT: <data strides="1, 1" dilations="1, 1" pads_begin="1, 1" pads_end="1, 1" auto_pad="explicit" />
// CHECK: <layer id="17" name="gw" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="f16" shape="4, 1, 1, 3, 3" offset="288" size="72" />
// CHECK: <layer id="18" name="group_convolution" type="GroupConvolution" version="opset1">
// CHECK-NEXT: <data strides="1, 1" dilations="1, 1" pads_begin="1, 1" pads_end="1, 1" auto_pad="explicit" />
// CHECK: <layer id="19" name="max_pool" type="MaxPool" version="opset1">
// CHECK-NEXT: <data strides="2, 2" pads_begin="0, 0" pads_end="0, 0" kernel="2, 2" rounding_type="floor" auto_pad="explicit" />
// CHECK: <layer id="20" name="avg_pool" type="AvgPool" version="opset1">
// CHECK-NEXT: <data strides="1, 1" pads_begin="0, 0" pads_end="0, 0" kernel="8, 8" exclude-pad="true" rounding_type="floor" auto_pad="explicit" />
// CHECK: <layer id="21" name="matmul" type="MatMul" version="opset1">
// CHECK-NEXT: <data transpose_a="false" transpose_b="true" />
// CHECK: <layer id="22" name="batch_norm" type="BatchNormInference" version="opset5">
// CHECK-NEXT: <data epsilon="1.0000000000000001e-05" />
// CHECK: <layer id="23" name="axes" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="i64" shape="1" offset="360" size="8" />
// CHECK: <layer id="24" name="mvn" type="MVN" version="opset6">
// CHECK-NEXT: <data eps="9.9999999747524271e-07" normalize_variance="true" eps_mode="inside_sqrt" />
// CHECK: <layer id="25" name="attention" type="ScaledDotProductAttention" version="opset13">
// CHECK-NEXT: <data causal="false" />
// CHECK: <layer id="26" name="shape" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="i64" shape="2" offset="368" size="16" />
// CHECK: <layer id="27" name="reshape" type="Reshape" version="opset1">
// CHECK-NEXT: <data special_zero="false" />
// CHECK: <layer id="28" name="order" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="i64" shape="4" offset="384" size="32" />
// CHECK: <layer id="29" name="transpose" type="Transpose" version="opset1">
// CHECK-NEXT: <input>
// CHECK: <layer id="30" name="concat" type="Concat" version="opset1">
// CHECK-NEXT: <data axis="1" />
// CHECK: <layer id="31" name="start" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="i64" shape="4" offset="416" size="32" />
// CHECK: <layer id="32" name="stop" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="i64" shape="4" offset="448" size="32" />
// CHECK: <layer id="33" name="step" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="i64" shape="4" offset="480" size="32" />
// CHECK: <layer id="34" name="slice" type="Slice" version="opset8">
// CHECK-NEXT: <input>
// CHECK: <layer id="35" name="low" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="f16" shape="" offset="512" size="2" />
// CHECK: <layer id="36" name="high" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="f16" shape="" offset="514" size="2" />
// CHECK: <layer id="37" name="fake_quantize" type="FakeQuantize" version="opset1">
// CHECK-NEXT: <data levels="256" auto_broadcast="numpy" />
// CHECK: <layer id="38" name="convert" type="Convert" version="opset1">
// CHECK-NEXT: <data destination_type="f32" />
func.func @every_op(%x: tensor<1x4x8x8xf16>, %seq: tensor<1x8x16xf16>, %q: tensor<1x2x8x16xf16>, %c: tensor<4xf16>, %i: tensor<4xi8>) -> (tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x8x16xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x4x4xf16>, tensor<1x4x1x1xf16>, tensor<1x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x8x16xf16>, tensor<1x2x8x16xf16>, tensor<1x256xf16>, tensor<1x8x8x4xf16>, tensor<1x8x8x8xf16>, tensor<1x2x8x8xf16>, tensor<1x4x8x8xf16>, tensor<4xf32>) {
  %0 = ovir.Add %x, %x : (tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("add")
  %1 = ovir.Multiply %x, %x {auto_broadcast = "none"} : (tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("multiply")
  %2 = ovir.Subtract %x, %x : (tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("subtract")
  %3 = ovir.Relu %x : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("relu")
  %4 = ovir.Sigmoid %x : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("sigmoid")
  %5 = ovir.HSwish %x : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("hswish")
  %6 = ovir.HSigmoid %x : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("hsigmoid")
  %7 = ovir.Gelu %x : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("gelu")
  %8 = ovir.Gelu %seq {approximation_mode = "TANH"} : (tensor<1x8x16xf16>) -> tensor<1x8x16xf16> loc("gelu_tanh")
  %9 = ovir.Clamp %x {min = 0.1 : f64, max = 6.0 : f64} : (tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16> loc("clamp")
  %w = ovir.Constant dense<0.5> : tensor<4x4x3x3xf16> loc("w")
  %10 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x4x8x8xf16>, tensor<4x4x3x3xf16>) -> tensor<1x4x8x8xf16> loc("convolution")
  %gw = ovir.Constant dense<0.5> : tensor<4x1x1x3x3xf16> loc("gw")
  %11 = ovir.GroupConvolution %x, %gw {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x4x8x8xf16>, tensor<4x1x1x3x3xf16>) -> tensor<1x4x8x8xf16> loc("group_convolution")
  %12 = ovir.MaxPool %x {kernel = array<i64: 2, 2>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x4x8x8xf16>) -> tensor<1x4x4x4xf16> loc("max_pool")
  %13 = ovir.AvgPool %x {exclude_pad = true, kernel = array<i64: 8, 8>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x4x8x8xf16>) -> tensor<1x4x1x1xf16> loc("avg_pool")
  %14 = ovir.MatMul %seq, %seq {transpose_b = true} : (tensor<1x8x16xf16>, tensor<1x8x16xf16>) -> tensor<1x8x8xf16> loc("matmul")
  %15 = ovir.BatchNormInference %x, %c, %c, %c, %c {epsilon = 1.0e-5 : f64} : (tensor<1x4x8x8xf16>, tensor<4xf16>, tensor<4xf16>, tensor<4xf16>, tensor<4xf16>) -> tensor<1x4x8x8xf16> loc("batch_norm")
  %axes = ovir.Constant dense<-1> : tensor<1xi64> loc("axes")
  %16 = ovir.MVN %seq, %axes {eps = 9.99999997E-7 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<1x8x16xf16>, tensor<1xi64>) -> tensor<1x8x16xf16> loc("mvn")
  %17 = ovir.ScaledDotProductAttention %q, %q, %q {causal = false} : (tensor<1x2x8x16xf16>, tensor<1x2x8x16xf16>, tensor<1x2x8x16xf16>) -> tensor<1x2x8x16xf16> loc("attention")
  %shape = ovir.Constant dense<[1, 256]> : tensor<2xi64> loc("shape")
  %18 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<1x4x8x8xf16>, tensor<2xi64>) -> tensor<1x256xf16> loc("reshape")
  %order = ovir.Constant dense<[0, 2, 3, 1]> : tensor<4xi64> loc("order")
  %19 = ovir.Transpose %x, %order : (tensor<1x4x8x8xf16>, tensor<4xi64>) -> tensor<1x8x8x4xf16> loc("transpose")
  %20 = ovir.Concat %x, %x {axis = 1 : i64} : (tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>) -> tensor<1x8x8x8xf16> loc("concat")
  %start = ovir.Constant dense<[0, 1, 0, 0]> : tensor<4xi64> loc("start")
  %stop = ovir.Constant dense<[1, 3, 8, 8]> : tensor<4xi64> loc("stop")
  %step = ovir.Constant dense<1> : tensor<4xi64> loc("step")
  %21 = ovir.Slice %x, %start, %stop, %step : (tensor<1x4x8x8xf16>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) -> tensor<1x2x8x8xf16> loc("slice")
  %lo = ovir.Constant dense<-1.0> : tensor<f16> loc("low")
  %hi = ovir.Constant dense<1.0> : tensor<f16> loc("high")
  %22 = ovir.FakeQuantize %x, %lo, %hi, %lo, %hi {levels = 256 : i64} : (tensor<1x4x8x8xf16>, tensor<f16>, tensor<f16>, tensor<f16>, tensor<f16>) -> tensor<1x4x8x8xf16> loc("fake_quantize")
  %23 = ovir.Convert %i {destination_type = f32} : (tensor<4xi8>) -> tensor<4xf32> loc("convert")
  return %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23 : tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x8x16xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x4x4x4xf16>, tensor<1x4x1x1xf16>, tensor<1x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x8x16xf16>, tensor<1x2x8x16xf16>, tensor<1x256xf16>, tensor<1x8x8x4xf16>, tensor<1x8x8x8xf16>, tensor<1x2x8x8xf16>, tensor<1x4x8x8xf16>, tensor<4xf32>
}
