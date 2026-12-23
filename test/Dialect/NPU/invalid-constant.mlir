// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @value_type_is_not_result_type() -> tensor<3xf32> {
  // expected-error @+1 {{'npu.constant' op expects the value's type to be the result type, but the value is 'tensor<2xf32>' and the result is 'tensor<3xf32>'}}
  %0 = "npu.constant"() <{value = dense<[1.0, 2.0]> : tensor<2xf32>}> : () -> tensor<3xf32>
  return %0 : tensor<3xf32>
}

// -----

func.func @dynamic_shape() -> tensor<?xf32> {
  // expected-error @+1 {{'npu.constant' op result #0 must be static shape tensor without encoding of 32-bit float or 16-bit float or 8-bit signless integer or 8-bit unsigned integer or 32-bit signless integer values, but got 'tensor<?xf32>'}}
  %0 = "npu.constant"() <{value = dense<[1.0, 2.0]> : tensor<2xf32>}> : () -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @encoded_tensor() -> tensor<2xf32, "enc"> {
  // expected-error @+1 {{'npu.constant' op result #0 must be static shape tensor without encoding of}}
  %0 = "npu.constant"() <{value = dense<[1.0, 2.0]> : tensor<2xf32>}> : () -> tensor<2xf32, "enc">
  return %0 : tensor<2xf32, "enc">
}

// -----

func.func @f64_is_not_an_npu_type() -> tensor<2xf64> {
  // expected-error @+1 {{'npu.constant' op result #0 must be static shape tensor without encoding of}}
  %0 = npu.constant dense<[1.0, 2.0]> : tensor<2xf64>
  return %0 : tensor<2xf64>
}
