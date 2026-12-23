// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of npu.quantize and npu.dequantize, with the
// expected text, and the type constraints that keep 8 bit tensors out of
// the compute ops.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @quantize_changes_shape(%x: tensor<1x8xf32>) {
  // expected-error @+1 {{'npu.quantize' op expects the result shape derived from the operands, [1, 8], but the result is 'tensor<8xi8>'}}
  %0 = npu.quantize %x {scales = array<f32: 0.1>, zero_points = array<i64: 0>} : tensor<1x8xf32> to tensor<8xi8>
  return
}

// -----

func.func @per_tensor_counts(%x: tensor<1x8xf32>) {
  // expected-error @+1 {{'npu.quantize' op per tensor quantization, with no axis, expects exactly one scale and one zero point, but got 2 scales and 1 zero points}}
  %0 = npu.quantize %x {scales = array<f32: 0.1, 0.2>, zero_points = array<i64: 0>} : tensor<1x8xf32> to tensor<1x8xi8>
  return
}

// -----

func.func @axis_out_of_range(%q: tensor<2x3xi8>) {
  // expected-error @+1 {{'npu.dequantize' op expects a quantization axis in the range 0 to rank - 1, for rank 2, but the axis is 2}}
  %0 = npu.dequantize %q {axis = 2 : i64, scales = array<f32: 0.1>, zero_points = array<i64: 0>} : tensor<2x3xi8> to tensor<2x3xf32>
  return
}

// -----

func.func @per_channel_counts(%q: tensor<2x3x3x3xi8>) {
  // expected-error @+1 {{'npu.dequantize' op per channel quantization expects one scale and one zero point per element along the axis, 2 on axis 0, but got 2 scales and 1 zero points}}
  %0 = npu.dequantize %q {axis = 0 : i64, scales = array<f32: 0.1, 0.2>, zero_points = array<i64: 0>} : tensor<2x3x3x3xi8> to tensor<2x3x3x3xf32>
  return
}

// -----

func.func @scale_not_positive(%x: tensor<4xf32>) {
  // expected-error @+1 {{'npu.quantize' op expects every scale to be finite and greater than 0, but scale 0 is 0.000000e+00 : f32}}
  %0 = npu.quantize %x {scales = array<f32: 0.0>, zero_points = array<i64: 0>} : tensor<4xf32> to tensor<4xi8>
  return
}

// -----

func.func @bias_zero_point(%b: tensor<2xi32>) {
  // expected-error @+1 {{'npu.dequantize' op expects every zero point of an i32 bias to be 0, as ONNX requires, but zero point 1 is 5}}
  %0 = npu.dequantize %b {axis = 0 : i64, scales = array<f32: 0.1, 0.1>, zero_points = array<i64: 0, 5>} : tensor<2xi32> to tensor<2xf32>
  return
}

// -----

func.func @signed_zero_point_range(%x: tensor<4xf32>) {
  // expected-error @+1 {{'npu.quantize' op expects every zero point to lie in the range of the storage type 'i8', [-128, 127], but zero point 0 is 128}}
  %0 = npu.quantize %x {scales = array<f32: 0.1>, zero_points = array<i64: 128>} : tensor<4xf32> to tensor<4xi8>
  return
}

// -----

func.func @unsigned_zero_point_range(%q: tensor<4xui8>) {
  // expected-error @+1 {{'npu.dequantize' op expects every zero point to lie in the range of the storage type 'ui8', [0, 255], but zero point 0 is -1}}
  %0 = npu.dequantize %q {scales = array<f32: 0.1>, zero_points = array<i64: -1>} : tensor<4xui8> to tensor<4xf32>
  return
}

// -----

func.func @quantize_to_float(%x: tensor<4xf32>) {
  // expected-error @+1 {{'npu.quantize' op result #0 must be static shape tensor without encoding of 8-bit signless integer or 8-bit unsigned integer values, but got 'tensor<4xf16>'}}
  %0 = "npu.quantize"(%x) <{scales = array<f32: 0.1>, zero_points = array<i64: 0>}> : (tensor<4xf32>) -> tensor<4xf16>
  return
}

// -----

func.func @dequantize_from_float(%x: tensor<4xf32>) {
  // expected-error @+1 {{'npu.dequantize' op operand #0 must be static shape tensor without encoding of 8-bit signless integer or 8-bit unsigned integer or 32-bit signless integer values, but got 'tensor<4xf32>'}}
  %0 = "npu.dequantize"(%x) <{scales = array<f32: 0.1>, zero_points = array<i64: 0>}> : (tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----

// The QDQ form is enforced by the types: an 8 bit tensor cannot reach a
// compute op without a dequantize.
func.func @int8_into_conv(%x: tensor<1x3x8x8xi8>, %w: tensor<2x3x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op operand #0 must be static shape tensor without encoding of 32-bit float or 16-bit float values, but got 'tensor<1x3x8x8xi8>'}}
  %0 = "npu.conv2d"(%x, %w) <{strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>, group = 1 : i64}> : (tensor<1x3x8x8xi8>, tensor<2x3x3x3xf32>) -> tensor<1x2x8x8xf32>
  return
}
