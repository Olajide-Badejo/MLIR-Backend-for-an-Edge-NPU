// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// Every ovir op the Intel IE emitter covers (N2, ADR 0065), and the IE op
// it becomes, in the custom form Intel's printer writes and its parser
// reads. No Intel tool runs here.

// RUN: npu-translate %s --split-input-file --ovir-to-intel-ie | FileCheck %s

// ovir.Constant and ovir.Convolution: the filter as a const.Declare, the
// window as integer arrays in the attribute dictionary's order.
// CHECK-LABEL: module @main {
// CHECK: %cst = const.Declare tensor<3x2x1x1xf16> = dense<1.000000e+00> : tensor<3x2x1x1xf16> loc(fused<{name = "w", type = "Constant"}>["w"])
// CHECK-NEXT: %0 = IE.Convolution(%arg0, %cst) {dilations = [1, 2], pads_begin = [0, 1], pads_end = [2, 3], strides = [1, 1]} : tensor<1x2x5x6xf16>, tensor<3x2x1x1xf16> -> tensor<1x3x7x10xf16> loc(fused<{name = "conv", type = "Convolution"}>["conv"])
// CHECK-NEXT: return %0 : tensor<1x3x7x10xf16>
func.func @main(%x: tensor<1x2x5x6xf16> {ovir.name = "x"}) -> (tensor<1x3x7x10xf16> {ovir.name = "y"}) {
  %w = ovir.Constant dense<1.0> : tensor<3x2x1x1xf16> loc("w")
  %y = ovir.Convolution %x, %w {dilations = array<i64: 1, 2>, pads_begin = array<i64: 0, 1>, pads_end = array<i64: 2, 3>, strides = array<i64: 1, 1>} : (tensor<1x2x5x6xf16>, tensor<3x2x1x1xf16>) -> tensor<1x3x7x10xf16> loc("conv")
  return %y : tensor<1x3x7x10xf16>
}

// -----

// ovir.Convert: dstElemType is the destination element type.
// CHECK-LABEL: module @main {
// CHECK: %0 = IE.Convert(%arg0) {dstElemType = f16} : tensor<1x4xf32> -> tensor<1x4xf16> loc(fused<{name = "to_f16", type = "Convert"}>["to_f16"])
// CHECK-NEXT: %1 = IE.Convert(%0) {dstElemType = f32} : tensor<1x4xf16> -> tensor<1x4xf32> loc(fused<{name = "to_f32", type = "Convert"}>["to_f32"])
func.func @main(%x: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %h = ovir.Convert %x {destination_type = f16} : (tensor<1x4xf32>) -> tensor<1x4xf16> loc("to_f16")
  %f = ovir.Convert %h {destination_type = f32} : (tensor<1x4xf16>) -> tensor<1x4xf32> loc("to_f32")
  return %f : tensor<1x4xf32>
}

// -----

// ovir.Add: numpy is NUMPY, none is NONE_OR_EXPLICIT.
// CHECK-LABEL: module @main {
// CHECK: %0 = IE.Add(%arg0, %cst) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x3x2x2xf16>, tensor<1x3x1x1xf16> -> tensor<1x3x2x2xf16> loc(fused<{name = "bias", type = "Add"}>["bias"])
// CHECK-NEXT: %1 = IE.Add(%0, %0) {auto_broadcast = #IE.auto_broadcast_type<NONE_OR_EXPLICIT>} : tensor<1x3x2x2xf16>, tensor<1x3x2x2xf16> -> tensor<1x3x2x2xf16> loc(fused<{name = "twice", type = "Add"}>["twice"])
func.func @main(%x: tensor<1x3x2x2xf16>) -> tensor<1x3x2x2xf16> {
  %b = ovir.Constant dense<[[[[1.0]], [[2.0]], [[3.0]]]]> : tensor<1x3x1x1xf16> loc("b")
  %y = ovir.Add %x, %b : (tensor<1x3x2x2xf16>, tensor<1x3x1x1xf16>) -> tensor<1x3x2x2xf16> loc("bias")
  %z = ovir.Add %y, %y {auto_broadcast = "none"} : (tensor<1x3x2x2xf16>, tensor<1x3x2x2xf16>) -> tensor<1x3x2x2xf16> loc("twice")
  return %z : tensor<1x3x2x2xf16>
}

// -----

// ovir.Relu is IE.ReLU, with no attributes.
// CHECK-LABEL: module @main {
// CHECK: %0 = IE.ReLU(%arg0) : tensor<2x8xf16> -> tensor<2x8xf16> loc(fused<{name = "relu", type = "Relu"}>["relu"])
func.func @main(%x: tensor<2x8xf16>) -> tensor<2x8xf16> {
  %y = ovir.Relu %x : (tensor<2x8xf16>) -> tensor<2x8xf16> loc("relu")
  return %y : tensor<2x8xf16>
}

// -----

// ovir.MaxPool: kernel is kernel_size, floor is FLOOR.
// CHECK-LABEL: module @main {
// CHECK: %0 = IE.MaxPool(%arg0) {kernel_size = [3, 3], pads_begin = [1, 1], pads_end = [1, 1], rounding_type = #IE.rounding_type<FLOOR>, strides = [2, 2]} : tensor<1x4x8x8xf16> -> tensor<1x4x4x4xf16> loc(fused<{name = "pool", type = "MaxPool"}>["pool"])
func.func @main(%x: tensor<1x4x8x8xf16>) -> tensor<1x4x4x4xf16> {
  %y = ovir.MaxPool %x {kernel = array<i64: 3, 3>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x4x8x8xf16>) -> tensor<1x4x4x4xf16> loc("pool")
  return %y : tensor<1x4x4x4xf16>
}

// -----

// ovir.Reshape: the resolved target (-1 and special_zero applied) is the
// result shape, written as shape_value; the target constant has no other
// use and is not written.
// CHECK-LABEL: module @main {
// CHECK-NOT: const.Declare
// CHECK: %0 = IE.Reshape(%arg0) {shape_value = [2, 12]} : tensor<2x3x4xf16> -> tensor<2x12xf16> loc(fused<{name = "flatten", type = "Reshape"}>["flatten"])
// CHECK-NEXT: return %0
func.func @main(%x: tensor<2x3x4xf16>) -> tensor<2x12xf16> {
  %s = ovir.Constant dense<[0, -1]> : tensor<2xi64> loc("flatten/shape")
  %y = ovir.Reshape %x, %s {special_zero = true} : (tensor<2x3x4xf16>, tensor<2xi64>) -> tensor<2x12xf16> loc("flatten")
  return %y : tensor<2x12xf16>
}

// -----

// ovir.MatMul: transpose_a and transpose_b are unit attributes, present
// only when true.
// CHECK-LABEL: module @main {
// CHECK: %0 = IE.MatMul(%arg0, %cst) : tensor<1x4xf16>, tensor<4x3xf16> -> tensor<1x3xf16> loc(fused<{name = "plain", type = "MatMul"}>["plain"])
// CHECK: %1 = IE.MatMul(%0, %cst_0) {transpose_b} : tensor<1x3xf16>, tensor<2x3xf16> -> tensor<1x2xf16> loc(fused<{name = "tb", type = "MatMul"}>["tb"])
// CHECK: %2 = IE.MatMul(%cst_1, %1) {transpose_a, transpose_b} : tensor<2x2xf16>, tensor<1x2xf16> -> tensor<2x1xf16> loc(fused<{name = "both", type = "MatMul"}>["both"])
func.func @main(%x: tensor<1x4xf16>) -> tensor<2x1xf16> {
  %w = ovir.Constant dense<1.0> : tensor<4x3xf16> loc("w")
  %a = ovir.MatMul %x, %w : (tensor<1x4xf16>, tensor<4x3xf16>) -> tensor<1x3xf16> loc("plain")
  %v = ovir.Constant dense<2.0> : tensor<2x3xf16> loc("v")
  %b = ovir.MatMul %a, %v {transpose_b = true} : (tensor<1x3xf16>, tensor<2x3xf16>) -> tensor<1x2xf16> loc("tb")
  %u = ovir.Constant dense<3.0> : tensor<2x2xf16> loc("u")
  %c = ovir.MatMul %u, %b {transpose_a = true, transpose_b = true} : (tensor<2x2xf16>, tensor<1x2xf16>) -> tensor<2x1xf16> loc("both")
  return %c : tensor<2x1xf16>
}
