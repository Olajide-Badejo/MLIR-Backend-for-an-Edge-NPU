// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of Reshape, Transpose, Concat and Slice.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @reshape_shape_from_op(%x: tensor<2x4xf16>, %s: tensor<2xf32>) {
  %shape = ovir.Convert %s {destination_type = i64} : (tensor<2xf32>) -> tensor<2xi64>
  // expected-error @+1 {{'ovir.Reshape' op expects its shape or index operand shape to be produced by an ovir.Constant, so that the result shape is static, but it is produced by ovir.Convert}}
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<2x4xf16>, tensor<2xi64>) -> tensor<4x2xf16>
  return
}

// -----

func.func @reshape_entry_count(%x: tensor<2x4xf16>) {
  %shape = ovir.Constant dense<[8]> : tensor<1xi64>
  // expected-error @+1 {{'ovir.Reshape' op expects the target shape to have one entry per result axis, 2, but it is [8]}}
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<2x4xf16>, tensor<1xi64>) -> tensor<4x2xf16>
  return
}

// -----

func.func @reshape_entry_below_minus_one(%x: tensor<2x4xf16>) {
  %shape = ovir.Constant dense<[-2, 2]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Reshape' op expects target shape entries of -1 or more, but the target is [-2, 2]}}
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<2x4xf16>, tensor<2xi64>) -> tensor<4x2xf16>
  return
}

// -----

func.func @reshape_two_inferred(%x: tensor<2x4xf16>) {
  %shape = ovir.Constant dense<[-1, -1]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Reshape' op expects at most one -1 in the target shape, but it is [-1, -1]}}
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<2x4xf16>, tensor<2xi64>) -> tensor<4x2xf16>
  return
}

// -----

func.func @reshape_special_zero_beyond_input(%x: tensor<8xf16>) {
  %shape = ovir.Constant dense<[8, 0]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Reshape' op with special_zero, expects a 0 entry only on an axis the input has, but the target is [8, 0] and the input is 'tensor<8xf16>'}}
  %0 = ovir.Reshape %x, %shape {special_zero = true} : (tensor<8xf16>, tensor<2xi64>) -> tensor<8x1xf16>
  return
}

// -----

func.func @reshape_inferred_does_not_divide(%x: tensor<2x4xf16>) {
  %shape = ovir.Constant dense<[3, -1]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Reshape' op expects the other entries of the target shape to divide the element count, 8, so that the -1 can be inferred, but the target is [3, -1]}}
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<2x4xf16>, tensor<2xi64>) -> tensor<3x3xf16>
  return
}

// -----

func.func @reshape_count_changes(%x: tensor<2x4xf16>) {
  %shape = ovir.Constant dense<[3, 3]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Reshape' op expects the element count to be unchanged, but the input 'tensor<2x4xf16>' has 8 elements and the target shape [3, 3] has 9}}
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<2x4xf16>, tensor<2xi64>) -> tensor<3x3xf16>
  return
}

// -----

func.func @reshape_target_is_not_result(%x: tensor<2x4xf16>) {
  %shape = ovir.Constant dense<[4, 2]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Reshape' op expects the result shape OpenVINO's shape inference derives, [4, 2], but the result is 'tensor<8x1xf16>'}}
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<2x4xf16>, tensor<2xi64>) -> tensor<8x1xf16>
  return
}

// -----

func.func @reshape_types(%x: tensor<2x4xf16>) {
  %shape = ovir.Constant dense<[4, 2]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Reshape' op expects its operands and result to share one element type, but input is 'f16' and result is 'f32'}}
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<2x4xf16>, tensor<2xi64>) -> tensor<4x2xf32>
  return
}

// -----

func.func @transpose_not_a_permutation(%x: tensor<2x4xf16>) {
  %order = ovir.Constant dense<[0, 0]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Transpose' op expects input_order to hold every axis from 0 to rank - 1 exactly once, for rank 2, but it is [0, 0]}}
  %0 = ovir.Transpose %x, %order : (tensor<2x4xf16>, tensor<2xi64>) -> tensor<2x4xf16>
  return
}

// -----

func.func @concat_nothing() {
  // expected-error @+1 {{'ovir.Concat' op expects at least one input to concatenate, but got none}}
  %0 = "ovir.Concat"() <{axis = 0 : i64}> : () -> tensor<1xf16>
  return
}

// -----

func.func @concat_axis(%a: tensor<1x4xf16>) {
  // expected-error @+1 {{'ovir.Concat' op expects a concatenation axis in the range -rank to rank - 1, for rank 2, but the axis is -3}}
  %0 = ovir.Concat %a, %a {axis = -3 : i64} : (tensor<1x4xf16>, tensor<1x4xf16>) -> tensor<2x4xf16>
  return
}

// -----

func.func @concat_ranks(%a: tensor<1x4xf16>, %b: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.Concat' op expects every input to have the rank of input 0, 2, but input 1 has rank 1}}
  %0 = ovir.Concat %a, %b {axis = 0 : i64} : (tensor<1x4xf16>, tensor<4xf16>) -> tensor<2x4xf16>
  return
}

// -----

func.func @concat_extents(%a: tensor<1x4xf16>, %b: tensor<1x5xf16>) {
  // expected-error @+1 {{'ovir.Concat' op expects every input to match input 0 on every axis but the concatenation axis 0, but input 1 is [1, 5] and input 0 is [1, 4]}}
  %0 = ovir.Concat %a, %b {axis = 0 : i64} : (tensor<1x4xf16>, tensor<1x5xf16>) -> tensor<2x4xf16>
  return
}

// -----

func.func @slice_lengths(%x: tensor<4x4xf16>) {
  %a = ovir.Constant dense<[0, 0]> : tensor<2xi64>
  %b = ovir.Constant dense<[1]> : tensor<1xi64>
  // expected-error @+1 {{'ovir.Slice' op expects start, stop and step of one length, but they have 2, 1 and 2 entries}}
  %0 = ovir.Slice %x, %a, %b, %a : (tensor<4x4xf16>, tensor<2xi64>, tensor<1xi64>, tensor<2xi64>) -> tensor<1x4xf16>
  return
}

// -----

func.func @slice_too_many(%x: tensor<4xf16>) {
  %a = ovir.Constant dense<[0, 0]> : tensor<2xi64>
  %b = ovir.Constant dense<[1, 1]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.Slice' op expects at most one start, stop and step per input axis, 1, but got 2}}
  %0 = ovir.Slice %x, %a, %b, %b : (tensor<4xf16>, tensor<2xi64>, tensor<2xi64>, tensor<2xi64>) -> tensor<1xf16>
  return
}

// -----

func.func @slice_zero_step(%x: tensor<4xf16>) {
  %a = ovir.Constant dense<0> : tensor<1xi64>
  %b = ovir.Constant dense<2> : tensor<1xi64>
  // expected-error @+1 {{'ovir.Slice' op expects every step to be nonzero, but the step on axis 0 is 0}}
  %0 = ovir.Slice %x, %a, %b, %a : (tensor<4xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2xf16>
  return
}
