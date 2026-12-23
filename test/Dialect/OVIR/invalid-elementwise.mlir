// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of Constant, Convert and the elementwise ops,
// with the expected text, and the type constraints of the dialect.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @constant_type_mismatch() {
  // expected-error @+1 {{'ovir.Constant' op expects the value's type to be the result type, but the value is 'tensor<4xf32>' and the result is 'tensor<4xf16>'}}
  %0 = "ovir.Constant"() <{value = dense<1.0> : tensor<4xf32>}> : () -> tensor<4xf16>
  return
}

// -----

func.func @constant_not_dense() {
  // expected-error @+1 {{'ovir.Constant' op expects a dense elements attribute of integers or floats, whose bytes the serializer writes, but the value is sparse}}
  %0 = ovir.Constant sparse<[[0]], [1.0]> : tensor<4xf16>
  return
}

// -----

func.func @constant_dynamic() {
  // expected-error @+1 {{'ovir.Constant' op result #0 must be static shape tensor without encoding of 32-bit float or 16-bit float or 8-bit signless integer or 8-bit unsigned integer or 32-bit signless integer or 64-bit signless integer values, but got 'tensor<?xf32>'}}
  %0 = "ovir.Constant"() <{value = dense<1.0> : tensor<1xf32>}> : () -> tensor<?xf32>
  return
}

// -----

#enc = {layout = "nhwc"}
func.func @constant_encoded() {
  // expected-error @+1 {{'ovir.Constant' op result #0 must be static shape tensor without encoding of}}
  %0 = "ovir.Constant"() <{value = dense<1.0> : tensor<4xf32>}> : () -> tensor<4xf32, #enc>
  return
}

// -----

func.func @convert_destination_mismatch(%x: tensor<4xf32>) {
  // expected-error @+1 {{'ovir.Convert' op expects destination_type to be the result's element type, but destination_type is 'f32' and the result is 'tensor<4xf16>'}}
  %0 = ovir.Convert %x {destination_type = f32} : (tensor<4xf32>) -> tensor<4xf16>
  return
}

// -----

func.func @convert_shape_changes(%x: tensor<4xf32>) {
  // expected-error @+1 {{'ovir.Convert' op expects the result shape OpenVINO's shape inference derives, [4], but the result is 'tensor<2x2xf16>'}}
  %0 = ovir.Convert %x {destination_type = f16} : (tensor<4xf32>) -> tensor<2x2xf16>
  return
}

// -----

func.func @add_mixed_types(%a: tensor<4xf32>, %b: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Add' op expects its operands and result to share one element type, but lhs is 'f32' and rhs is 'f16'}}
  %0 = ovir.Add %a, %b : (tensor<4xf32>, tensor<4xf16>) -> tensor<4xf32>
  return
}

// -----

func.func @add_no_broadcast(%a: tensor<1x8x4x4xf16>, %b: tensor<8xf16>) {
  // expected-error @+1 {{'ovir.Add' op expects operand shapes that broadcast under numpy rules, but the lhs is [1, 8, 4, 4] and the rhs is [8]}}
  %0 = ovir.Add %a, %b : (tensor<1x8x4x4xf16>, tensor<8xf16>) -> tensor<1x8x4x4xf16>
  return
}

// -----

func.func @multiply_none_needs_one_shape(%a: tensor<4x1xf16>, %b: tensor<1x5xf16>) {
  // expected-error @+1 {{'ovir.Multiply' op with auto_broadcast "none" expects operands of one shape, but the lhs is [4, 1] and the rhs is [1, 5]}}
  %0 = ovir.Multiply %a, %b {auto_broadcast = "none"} : (tensor<4x1xf16>, tensor<1x5xf16>) -> tensor<4x5xf16>
  return
}

// -----

func.func @subtract_pdpd(%a: tensor<4xf16>, %b: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Subtract' op expects auto_broadcast to be "numpy" or "none" ("pdpd" is not represented), but it is "pdpd"}}
  %0 = ovir.Subtract %a, %b {auto_broadcast = "pdpd"} : (tensor<4xf16>, tensor<4xf16>) -> tensor<4xf16>
  return
}

// -----

func.func @subtract_wrong_result(%a: tensor<4x1xf16>, %b: tensor<1x5xf16>) {
  // expected-error @+1 {{'ovir.Subtract' op expects the result shape OpenVINO's shape inference derives, [4, 5], but the result is 'tensor<4x1xf16>'}}
  %0 = ovir.Subtract %a, %b : (tensor<4x1xf16>, tensor<1x5xf16>) -> tensor<4x1xf16>
  return
}

// -----

func.func @relu_changes_type(%x: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Relu' op is elementwise, so expects the result type to equal the input type, but the input is 'tensor<4xf16>' and the result is 'tensor<4xf32>'}}
  %0 = ovir.Relu %x : (tensor<4xf16>) -> tensor<4xf32>
  return
}

// -----

func.func @sigmoid_changes_shape(%x: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Sigmoid' op is elementwise, so expects the result type to equal the input type}}
  %0 = ovir.Sigmoid %x : (tensor<4xf16>) -> tensor<2x2xf16>
  return
}

// -----

func.func @hswish_changes_type(%x: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.HSwish' op is elementwise, so expects the result type to equal the input type}}
  %0 = ovir.HSwish %x : (tensor<4xf16>) -> tensor<4xf32>
  return
}

// -----

func.func @hsigmoid_changes_type(%x: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.HSigmoid' op is elementwise, so expects the result type to equal the input type}}
  %0 = ovir.HSigmoid %x : (tensor<4xf16>) -> tensor<4xf32>
  return
}

// -----

func.func @hsigmoid_integer(%x: tensor<4xi8>) {
  // expected-error @+1 {{'ovir.HSigmoid' op operand #0 must be static shape tensor without encoding of 32-bit float or 16-bit float values, but got 'tensor<4xi8>'}}
  %0 = ovir.HSigmoid %x : (tensor<4xi8>) -> tensor<4xi8>
  return
}

// -----

func.func @gelu_unknown_mode(%x: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Gelu' op expects approximation_mode to be "ERF" or "TANH", but it is "erf"}}
  %0 = ovir.Gelu %x {approximation_mode = "erf"} : (tensor<4xf16>) -> tensor<4xf16>
  return
}

// -----

func.func @gelu_changes_type(%x: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Gelu' op is elementwise, so expects the result type to equal the input type}}
  %0 = ovir.Gelu %x : (tensor<4xf16>) -> tensor<4xf32>
  return
}

// -----

func.func @clamp_min_above_max(%x: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Clamp' op expects min to be no greater than max, as OpenVINO checks, but min is 2.000000e+00 : f64 and max is 1.000000e+00 : f64}}
  %0 = ovir.Clamp %x {min = 2.0 : f64, max = 1.0 : f64} : (tensor<4xf16>) -> tensor<4xf16>
  return
}

// -----

func.func @clamp_changes_type(%x: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Clamp' op is elementwise, so expects the result type to equal the input type}}
  %0 = ovir.Clamp %x {min = 0.0 : f64, max = 1.0 : f64} : (tensor<4xf16>) -> tensor<4xf32>
  return
}
