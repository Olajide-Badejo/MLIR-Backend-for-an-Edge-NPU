// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per rule of the npu to ovir lowering: what the lowering refuses,
// and the named reason it gives (ADR 0033). Nothing is lowered silently
// wrong and nothing falls back to another device.

// RUN: npu-opt %s --split-input-file --allow-unregistered-dialect --npu-o0 --verify-diagnostics

func.func @hard_sigmoid_other_alpha(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'npu.hard_sigmoid' op lowers to OpenVINO's HSigmoid, which is the hard sigmoid with alpha = 1/6 and beta = 0.5 only, but alpha is 2.000000e-01 : f32 and beta is 5.000000e-01 : f32}}
  %0 = npu.hard_sigmoid %x {alpha = 0.2 : f32, beta = 0.5 : f32} : (tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @quantize_other_parameters(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'npu.quantize' op has no FakeQuantize form unless every use is an npu.dequantize with the same scales, zero points and axis (ADR 0024), but it is used by npu.dequantize}}
  %q = npu.quantize %x {scales = array<f32: 0.25>, zero_points = array<i64: 0>} : tensor<4xf32> to tensor<4xi8>
  %0 = npu.dequantize %q {scales = array<f32: 0.5>, zero_points = array<i64: 0>} : tensor<4xi8> to tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @quantize_returned(%x: tensor<4xf32>) -> tensor<4xi8> {
  // expected-error @+1 {{'npu.quantize' op has no FakeQuantize form unless every use is an npu.dequantize with the same scales, zero points and axis (ADR 0024), but it is used by func.return}}
  %q = npu.quantize %x {scales = array<f32: 0.25>, zero_points = array<i64: 0>} : tensor<4xf32> to tensor<4xi8>
  return %q : tensor<4xi8>
}

// -----

func.func @dequantize_argument(%q: tensor<4xi8>) -> tensor<4xf32> {
  // expected-error @+1 {{'npu.dequantize' op lowers only when its input is an npu.quantize (an activation, to FakeQuantize) or an npu.constant (weights or a bias), as ADR 0024 maps them, but its input is a function argument}}
  %0 = npu.dequantize %q {scales = array<f32: 0.5>, zero_points = array<i64: 0>} : tensor<4xi8> to tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @dequantize_computed(%q: tensor<2x2xi8>) -> tensor<4xf32> {
  %r = npu.reshape %q : tensor<2x2xi8> to tensor<4xi8>
  // expected-error @+1 {{'npu.dequantize' op lowers only when its input is an npu.quantize (an activation, to FakeQuantize) or an npu.constant (weights or a bias), as ADR 0024 maps them, but its input is npu.reshape}}
  %0 = npu.dequantize %r {scales = array<f32: 0.5>, zero_points = array<i64: 0>} : tensor<4xi8> to tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @weight_overflows_f16(%x: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error @+1 {{'npu.constant' op needs a constant that overflows 'f16' when rounded to the compute type (ADR 0033), but a value is 1.000000e+05}}
  %w = npu.constant dense<[1.0, 100000.0]> : tensor<2xf32>
  %0 = npu.mul %x, %w : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

func.func @not_npu(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'other.op' op is not an npu operation, and the lowering to ovir lowers the npu dialect only}}
  %0 = "other.op"(%x) : (tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
