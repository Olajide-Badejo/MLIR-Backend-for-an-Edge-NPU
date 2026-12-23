// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of the elementwise ops, with the expected text.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @add_mixed_element_types(%a: tensor<4xf32>, %b: tensor<4xf16>) {
  // expected-error @+1 {{'npu.add' op expects its operands and result to share one element type, but lhs is 'f32' and rhs is 'f16'}}
  %0 = npu.add %a, %b : (tensor<4xf32>, tensor<4xf16>) -> tensor<4xf32>
  return
}

// -----

func.func @add_shapes_do_not_broadcast(%a: tensor<1x8x4x4xf32>, %b: tensor<8xf32>) {
  // expected-error @+1 {{'npu.add' op expects operand shapes that broadcast under numpy rules, but the lhs is [1, 8, 4, 4] and the rhs is [8]}}
  %0 = npu.add %a, %b : (tensor<1x8x4x4xf32>, tensor<8xf32>) -> tensor<1x8x4x4xf32>
  return
}

// -----

func.func @mul_wrong_result_shape(%a: tensor<4x1xf32>, %b: tensor<1x5xf32>) {
  // expected-error @+1 {{'npu.mul' op expects the result shape derived from the operands, [4, 5], but the result is 'tensor<4x1xf32>'}}
  %0 = npu.mul %a, %b : (tensor<4x1xf32>, tensor<1x5xf32>) -> tensor<4x1xf32>
  return
}

// -----

func.func @mul_integer_operand(%a: tensor<4xi8>, %b: tensor<4xi8>) {
  // expected-error @+1 {{'npu.mul' op operand #0 must be static shape tensor without encoding of 32-bit float or 16-bit float values, but got 'tensor<4xi8>'}}
  %0 = "npu.mul"(%a, %b) : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi8>
  return
}

// -----

func.func @relu_changes_type(%a: tensor<4xf32>) {
  // expected-error @+1 {{'npu.relu' op is elementwise, so expects the result type to equal the input type, but the input is 'tensor<4xf32>' and the result is 'tensor<4xf16>'}}
  %0 = npu.relu %a : (tensor<4xf32>) -> tensor<4xf16>
  return
}

// -----

func.func @sigmoid_changes_shape(%a: tensor<4xf32>) {
  // expected-error @+1 {{'npu.sigmoid' op is elementwise, so expects the result type to equal the input type}}
  %0 = npu.sigmoid %a : (tensor<4xf32>) -> tensor<2x2xf32>
  return
}

// -----

func.func @hard_swish_changes_shape(%a: tensor<4xf32>) {
  // expected-error @+1 {{'npu.hard_swish' op is elementwise, so expects the result type to equal the input type}}
  %0 = npu.hard_swish %a : (tensor<4xf32>) -> tensor<8xf32>
  return
}

// -----

func.func @gelu_changes_type(%a: tensor<4xf16>) {
  // expected-error @+1 {{'npu.gelu' op is elementwise, so expects the result type to equal the input type}}
  %0 = npu.gelu %a : (tensor<4xf16>) -> tensor<4xf32>
  return
}

// -----

func.func @gelu_dynamic_shape(%a: tensor<?xf32>) {
  // expected-error @+1 {{'npu.gelu' op operand #0 must be static shape tensor without encoding of 32-bit float or 16-bit float values, but got 'tensor<?xf32>'}}
  %0 = "npu.gelu"(%a) : (tensor<?xf32>) -> tensor<?xf32>
  return
}

// -----

func.func @clamp_infinite_bound(%a: tensor<4xf32>) {
  // expected-error @+1 {{'npu.clamp' op expects finite clamp bounds, but min is 0.000000e+00 : f32 and max is 0x7F800000 : f32}}
  %0 = npu.clamp %a {min = 0.0 : f32, max = 0x7F800000 : f32} : (tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----

func.func @clamp_min_above_max(%a: tensor<4xf32>) {
  // expected-error @+1 {{'npu.clamp' op expects min to be no greater than max, but min is 6.000000e+00 : f32 and max is 0.000000e+00 : f32}}
  %0 = npu.clamp %a {min = 6.0 : f32, max = 0.0 : f32} : (tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----

func.func @clamp_changes_type(%a: tensor<4xf32>) {
  // expected-error @+1 {{'npu.clamp' op is elementwise, so expects the result type to equal the input type}}
  %0 = npu.clamp %a {min = 0.0 : f32, max = 6.0 : f32} : (tensor<4xf32>) -> tensor<4xf16>
  return
}

// -----

func.func @hard_sigmoid_nan_alpha(%a: tensor<4xf32>) {
  // expected-error @+1 {{'npu.hard_sigmoid' op expects finite alpha and beta, but alpha is 0x7FC00000 : f32 and beta is 5.000000e-01 : f32}}
  %0 = npu.hard_sigmoid %a {alpha = 0x7FC00000 : f32, beta = 0.5 : f32} : (tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----

func.func @hard_sigmoid_changes_type(%a: tensor<4xf32>) {
  // expected-error @+1 {{'npu.hard_sigmoid' op is elementwise, so expects the result type to equal the input type}}
  %0 = npu.hard_sigmoid %a {alpha = 0.2 : f32, beta = 0.5 : f32} : (tensor<4xf32>) -> tensor<2xf32>
  return
}

// -----

// Every npu tensor has a static shape: shapes are resolved at import (P3).
func.func @dynamic_shape(%a: tensor<?x4xf32>) {
  // expected-error @+1 {{'npu.relu' op operand #0 must be static shape tensor without encoding of 32-bit float or 16-bit float values, but got 'tensor<?x4xf32>'}}
  %0 = npu.relu %a : (tensor<?x4xf32>) -> tensor<?x4xf32>
  return
}
