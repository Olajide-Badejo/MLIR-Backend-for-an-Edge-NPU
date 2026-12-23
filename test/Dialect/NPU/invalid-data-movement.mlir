// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of reshape, transpose, concat and slice, with
// the expected text.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @reshape_element_count(%x: tensor<1x512x1x1xf32>) {
  // expected-error @+1 {{'npu.reshape' op expects the element count to be unchanged, but the input 'tensor<1x512x1x1xf32>' has 512 elements and the result 'tensor<1x256xf32>' has 256}}
  %0 = npu.reshape %x : tensor<1x512x1x1xf32> to tensor<1x256xf32>
  return
}

// -----

func.func @reshape_converts(%x: tensor<4xi8>) {
  // expected-error @+1 {{'npu.reshape' op expects its operands and result to share one element type, but input is 'i8' and result is 'ui8'}}
  %0 = npu.reshape %x : tensor<4xi8> to tensor<2x2xui8>
  return
}

// -----

func.func @reshape_f64(%x: tensor<4xf64>) {
  // expected-error @+1 {{'npu.reshape' op operand #0 must be static shape tensor without encoding of 32-bit float or 16-bit float or 8-bit signless integer or 8-bit unsigned integer or 32-bit signless integer values, but got 'tensor<4xf64>'}}
  %0 = "npu.reshape"(%x) : (tensor<4xf64>) -> tensor<2x2xf64>
  return
}

// -----

func.func @transpose_not_a_permutation(%x: tensor<2x3x4xf32>) {
  // expected-error @+1 {{'npu.transpose' op expects the permutation to hold every axis from 0 to rank - 1 exactly once, for rank 3, but it is [0, 0, 1]}}
  %0 = npu.transpose %x {permutation = array<i64: 0, 0, 1>} : (tensor<2x3x4xf32>) -> tensor<2x2x3xf32>
  return
}

// -----

func.func @transpose_result(%x: tensor<2x3x4xf32>) {
  // expected-error @+1 {{'npu.transpose' op expects the result shape derived from the operands, [4, 2, 3], but the result is 'tensor<2x3x4xf32>'}}
  %0 = npu.transpose %x {permutation = array<i64: 2, 0, 1>} : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
  return
}

// -----

func.func @concat_nothing() {
  // expected-error @+1 {{'npu.concat' op expects at least one input to concatenate, but got none}}
  %0 = "npu.concat"() <{axis = 0 : i64}> : () -> tensor<1xf32>
  return
}

// -----

func.func @concat_element_types(%a: tensor<1x4xf32>, %b: tensor<1x4xf16>) {
  // expected-error @+1 {{'npu.concat' op expects its operands and result to share one element type, but input 0 is 'f32' and input 1 is 'f16'}}
  %0 = npu.concat %a, %b {axis = 0 : i64} : (tensor<1x4xf32>, tensor<1x4xf16>) -> tensor<2x4xf32>
  return
}

// -----

func.func @concat_axis(%a: tensor<1x4xf32>) {
  // expected-error @+1 {{'npu.concat' op expects a concatenation axis in the range 0 to rank - 1 of the inputs, for rank 2, but the axis is -1}}
  %0 = npu.concat %a, %a {axis = -1 : i64} : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x8xf32>
  return
}

// -----

func.func @concat_rank(%a: tensor<1x4xf32>, %b: tensor<4xf32>) {
  // expected-error @+1 {{'npu.concat' op expects every input to have the rank of input 0, 2, but input 1 has rank 1}}
  %0 = npu.concat %a, %b {axis = 0 : i64} : (tensor<1x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return
}

// -----

func.func @concat_off_axis_extent(%a: tensor<1x4x8x8xf32>, %b: tensor<1x6x8x7xf32>) {
  // expected-error @+1 {{'npu.concat' op expects every input to match input 0 on every axis but the concatenation axis 1, but input 1 is [1, 6, 8, 7] and input 0 is [1, 4, 8, 8]}}
  %0 = npu.concat %a, %b {axis = 1 : i64} : (tensor<1x4x8x8xf32>, tensor<1x6x8x7xf32>) -> tensor<1x10x8x8xf32>
  return
}

// -----

func.func @concat_result(%a: tensor<1x4x8x8xf32>, %b: tensor<1x6x8x8xf32>) {
  // expected-error @+1 {{'npu.concat' op expects the result shape derived from the operands, [1, 10, 8, 8], but the result is 'tensor<1x12x8x8xf32>'}}
  %0 = npu.concat %a, %b {axis = 1 : i64} : (tensor<1x4x8x8xf32>, tensor<1x6x8x8xf32>) -> tensor<1x12x8x8xf32>
  return
}

// -----

func.func @slice_arity(%x: tensor<3x4xf32>) {
  // expected-error @+1 {{'npu.slice' op expects one offset and one size per input axis, 2, but got 1 offsets and 2 sizes}}
  %0 = npu.slice %x {offsets = array<i64: 0>, sizes = array<i64: 1, 4>} : (tensor<3x4xf32>) -> tensor<1x4xf32>
  return
}

// -----

func.func @slice_out_of_bounds(%x: tensor<3x4xf32>) {
  // expected-error @+1 {{'npu.slice' op expects the slice to lie inside the input with sizes of at least 1, but on axis 1 the offset is 2 and the size 3 against an extent of 4}}
  %0 = npu.slice %x {offsets = array<i64: 0, 2>, sizes = array<i64: 1, 3>} : (tensor<3x4xf32>) -> tensor<1x3xf32>
  return
}

// -----

func.func @slice_result(%x: tensor<3x4xf32>) {
  // expected-error @+1 {{'npu.slice' op expects the result shape derived from the operands, [1, 4], but the result is 'tensor<4xf32>'}}
  %0 = npu.slice %x {offsets = array<i64: 2, 0>, sizes = array<i64: 1, 4>} : (tensor<3x4xf32>) -> tensor<4xf32>
  return
}
