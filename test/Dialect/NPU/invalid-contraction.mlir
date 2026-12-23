// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of matmul, batch_norm, layer_norm and
// scaled_dot_product_attention, with the expected text.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @matmul_rank_one(%a: tensor<8xf32>, %b: tensor<8x4xf32>) {
  // expected-error @+1 {{'npu.matmul' op expects both operands to have rank 2 or more (ONNX MatMul without rank 1 promotion), but the lhs is [8] and the rhs is [8, 4]}}
  %0 = npu.matmul %a, %b : (tensor<8xf32>, tensor<8x4xf32>) -> tensor<4xf32>
  return
}

// -----

func.func @matmul_contraction(%a: tensor<2x8xf32>, %b: tensor<7x4xf32>) {
  // expected-error @+1 {{'npu.matmul' op expects the contracted extents, the lhs's last and the rhs's second to last, to agree, but they are 8 and 7}}
  %0 = npu.matmul %a, %b : (tensor<2x8xf32>, tensor<7x4xf32>) -> tensor<2x4xf32>
  return
}

// -----

func.func @matmul_batch(%a: tensor<2x2x8xf32>, %b: tensor<3x8x4xf32>) {
  // expected-error @+1 {{'npu.matmul' op expects the batch dimensions, all but the last two, to broadcast under numpy rules, but the lhs is [2, 2, 8] and the rhs is [3, 8, 4]}}
  %0 = npu.matmul %a, %b : (tensor<2x2x8xf32>, tensor<3x8x4xf32>) -> tensor<3x2x4xf32>
  return
}

// -----

func.func @matmul_result(%a: tensor<1x197x192xf32>, %b: tensor<192x576xf32>) {
  // expected-error @+1 {{'npu.matmul' op expects the result shape derived from the operands, [1, 197, 576], but the result is 'tensor<197x576xf32>'}}
  %0 = npu.matmul %a, %b : (tensor<1x197x192xf32>, tensor<192x576xf32>) -> tensor<197x576xf32>
  return
}

// -----

func.func @matmul_element_types(%a: tensor<2x8xf16>, %b: tensor<8x4xf32>) {
  // expected-error @+1 {{'npu.matmul' op expects its operands and result to share one element type, but lhs is 'f16' and rhs is 'f32'}}
  %0 = npu.matmul %a, %b : (tensor<2x8xf16>, tensor<8x4xf32>) -> tensor<2x4xf32>
  return
}

// -----

func.func @batch_norm_input_rank(%x: tensor<8x8x8xf32>, %p: tensor<8xf32>) {
  // expected-error @+1 {{'npu.batch_norm' op has an operand of the wrong rank: expects the input to have rank 4, but it is 'tensor<8x8x8xf32>'}}
  %0 = npu.batch_norm %x, %p, %p, %p, %p {epsilon = 1.0e-5 : f32} : (tensor<8x8x8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<8x8x8xf32>
  return
}

// -----

func.func @batch_norm_parameter_length(%x: tensor<1x8x4x4xf32>, %p: tensor<8xf32>, %v: tensor<4xf32>) {
  // expected-error @+1 {{'npu.batch_norm' op expects gamma, beta, mean and variance each to be rank 1 with one element per channel, 8, but variance is 'tensor<4xf32>'}}
  %0 = npu.batch_norm %x, %p, %p, %p, %v {epsilon = 1.0e-5 : f32} : (tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<4xf32>) -> tensor<1x8x4x4xf32>
  return
}

// -----

func.func @batch_norm_negative_epsilon(%x: tensor<1x8x4x4xf32>, %p: tensor<8xf32>) {
  // expected-error @+1 {{'npu.batch_norm' op expects a finite epsilon of at least 0, but epsilon is -1.000000e+00 : f32}}
  %0 = npu.batch_norm %x, %p, %p, %p, %p {epsilon = -1.0 : f32} : (tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x4x4xf32>
  return
}

// -----

func.func @batch_norm_result(%x: tensor<1x8x4x4xf32>, %p: tensor<8xf32>) {
  // expected-error @+1 {{'npu.batch_norm' op expects the result shape derived from the operands, [1, 8, 4, 4], but the result is 'tensor<1x8x2x2xf32>'}}
  %0 = npu.batch_norm %x, %p, %p, %p, %p {epsilon = 1.0e-5 : f32} : (tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x2x2xf32>
  return
}

// -----

func.func @layer_norm_rank_zero(%x: tensor<f32>, %s: tensor<1xf32>) {
  // expected-error @+1 {{'npu.layer_norm' op expects an input of rank 1 or more, to normalize over its last axis, but it is 'tensor<f32>'}}
  %0 = npu.layer_norm %x, %s, %s {epsilon = 1.0e-6 : f32} : (tensor<f32>, tensor<1xf32>, tensor<1xf32>) -> tensor<f32>
  return
}

// -----

func.func @layer_norm_scale_length(%x: tensor<1x197x192xf32>, %s: tensor<197xf32>, %b: tensor<192xf32>) {
  // expected-error @+1 {{'npu.layer_norm' op expects the scale and the bias each to be rank 1 with one element per position of the last axis, 192, but scale is 'tensor<197xf32>'}}
  %0 = npu.layer_norm %x, %s, %b {epsilon = 1.0e-6 : f32} : (tensor<1x197x192xf32>, tensor<197xf32>, tensor<192xf32>) -> tensor<1x197x192xf32>
  return
}

// -----

func.func @layer_norm_nan_epsilon(%x: tensor<1x4xf32>, %s: tensor<4xf32>) {
  // expected-error @+1 {{'npu.layer_norm' op expects a finite epsilon of at least 0, but epsilon is 0x7FC00000 : f32}}
  %0 = npu.layer_norm %x, %s, %s {epsilon = 0x7FC00000 : f32} : (tensor<1x4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<1x4xf32>
  return
}

// -----

func.func @layer_norm_element_type(%x: tensor<1x4xf32>, %s: tensor<4xf16>) {
  // expected-error @+1 {{'npu.layer_norm' op expects its operands and result to share one element type, but input is 'f32' and scale is 'f16'}}
  %0 = npu.layer_norm %x, %s, %s {epsilon = 1.0e-6 : f32} : (tensor<1x4xf32>, tensor<4xf16>, tensor<4xf16>) -> tensor<1x4xf32>
  return
}

// -----

func.func @attention_rank(%q: tensor<3x197x64xf32>) {
  // expected-error @+1 {{'npu.scaled_dot_product_attention' op has an operand of the wrong rank: expects the query to have rank 4, but it is 'tensor<3x197x64xf32>'}}
  %0 = npu.scaled_dot_product_attention %q, %q, %q : (tensor<3x197x64xf32>, tensor<3x197x64xf32>, tensor<3x197x64xf32>) -> tensor<3x197x64xf32>
  return
}

// -----

func.func @attention_heads(%q: tensor<1x3x5x8xf32>, %k: tensor<1x1x5x8xf32>) {
  // expected-error @+1 {{'npu.scaled_dot_product_attention' op expects query, key and value to agree on the batch and head extents, the first two, but query is [1, 3, 5, 8], key is [1, 1, 5, 8] and value is [1, 1, 5, 8]}}
  %0 = npu.scaled_dot_product_attention %q, %k, %k : (tensor<1x3x5x8xf32>, tensor<1x1x5x8xf32>, tensor<1x1x5x8xf32>) -> tensor<1x3x5x8xf32>
  return
}

// -----

func.func @attention_head_size(%q: tensor<1x3x5x8xf32>, %k: tensor<1x3x5x4xf32>) {
  // expected-error @+1 {{'npu.scaled_dot_product_attention' op expects the query and the key to have the same head size, the last extent, but they are 8 and 4}}
  %0 = npu.scaled_dot_product_attention %q, %k, %k : (tensor<1x3x5x8xf32>, tensor<1x3x5x4xf32>, tensor<1x3x5x4xf32>) -> tensor<1x3x5x4xf32>
  return
}

// -----

func.func @attention_sequence(%q: tensor<1x3x5x8xf32>, %k: tensor<1x3x6x8xf32>, %v: tensor<1x3x7x8xf32>) {
  // expected-error @+1 {{'npu.scaled_dot_product_attention' op expects the key and the value to have the same sequence length, the third extent, but they are 6 and 7}}
  %0 = npu.scaled_dot_product_attention %q, %k, %v : (tensor<1x3x5x8xf32>, tensor<1x3x6x8xf32>, tensor<1x3x7x8xf32>) -> tensor<1x3x5x8xf32>
  return
}

// -----

func.func @attention_result(%q: tensor<1x3x5x8xf32>, %v: tensor<1x3x5x16xf32>) {
  // expected-error @+1 {{'npu.scaled_dot_product_attention' op expects the result shape derived from the operands, [1, 3, 5, 16], but the result is 'tensor<1x3x5x8xf32>'}}
  %0 = npu.scaled_dot_product_attention %q, %q, %v : (tensor<1x3x5x8xf32>, tensor<1x3x5x8xf32>, tensor<1x3x5x16xf32>) -> tensor<1x3x5x8xf32>
  return
}
