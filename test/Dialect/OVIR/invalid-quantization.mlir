// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of FakeQuantize.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @fq_levels(%x: tensor<4xf16>, %l: tensor<f16>) {
  // expected-error @+1 {{'ovir.FakeQuantize' op expects at least 2 levels, as the specification states, but levels is 1}}
  %0 = ovir.FakeQuantize %x, %l, %l, %l, %l {levels = 1 : i64} : (tensor<4xf16>, tensor<f16>, tensor<f16>, tensor<f16>, tensor<f16>) -> tensor<4xf16>
  return
}

// -----

// A negative count is refused as itself, not read back as a huge unsigned
// one (found by the serializer fuzz test).
func.func @fq_levels_negative(%x: tensor<4xf16>, %l: tensor<f16>) {
  // expected-error @+1 {{'ovir.FakeQuantize' op expects at least 2 levels, as the specification states, but levels is -7}}
  %0 = ovir.FakeQuantize %x, %l, %l, %l, %l {levels = -7 : i64} : (tensor<4xf16>, tensor<f16>, tensor<f16>, tensor<f16>, tensor<f16>) -> tensor<4xf16>
  return
}

// -----

func.func @fq_broadcast_mode(%x: tensor<4xf16>, %l: tensor<f16>) {
  // expected-error @+1 {{'ovir.FakeQuantize' op represents auto_broadcast = "numpy" only, but it is "none"}}
  %0 = ovir.FakeQuantize %x, %l, %l, %l, %l {auto_broadcast = "none", levels = 256 : i64} : (tensor<4xf16>, tensor<f16>, tensor<f16>, tensor<f16>, tensor<f16>) -> tensor<4xf16>
  return
}

// -----

func.func @fq_limit_widens(%x: tensor<1x4xf16>, %l: tensor<f16>, %w: tensor<3x1xf16>) {
  // expected-error @+1 {{'ovir.FakeQuantize' op expects each limit to broadcast to the input's shape without changing it, [1, 4], but output_low is [3, 1]}}
  %0 = ovir.FakeQuantize %x, %l, %l, %w, %l {levels = 256 : i64} : (tensor<1x4xf16>, tensor<f16>, tensor<f16>, tensor<3x1xf16>, tensor<f16>) -> tensor<1x4xf16>
  return
}

// -----

func.func @fq_types(%x: tensor<4xf16>, %l: tensor<f16>, %m: tensor<f32>) {
  // expected-error @+1 {{'ovir.FakeQuantize' op expects its operands and result to share one element type, but input is 'f16' and input_high is 'f32'}}
  %0 = ovir.FakeQuantize %x, %l, %m, %l, %l {levels = 256 : i64} : (tensor<4xf16>, tensor<f16>, tensor<f32>, tensor<f16>, tensor<f16>) -> tensor<4xf16>
  return
}
