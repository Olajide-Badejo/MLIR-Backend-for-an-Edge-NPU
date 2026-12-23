// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of MatMul, BatchNormInference, MVN and
// ScaledDotProductAttention.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @matmul_rank_one(%a: tensor<4xf16>, %b: tensor<4x2xf16>) {
  // expected-error @+1 {{'ovir.MatMul' op expects both operands to have rank 2 or more (the rank 1 promotion is not represented), but the lhs is [4] and the rhs is [4, 2]}}
  %0 = ovir.MatMul %a, %b : (tensor<4xf16>, tensor<4x2xf16>) -> tensor<2xf16>
  return
}

// -----

func.func @matmul_contraction(%a: tensor<3x4xf16>, %b: tensor<4x2xf16>) {
  // expected-error @+1 {{'ovir.MatMul' op expects the contracted extents to agree after the transposes, but they are 4 and 2}}
  %0 = ovir.MatMul %a, %b {transpose_b = true} : (tensor<3x4xf16>, tensor<4x2xf16>) -> tensor<3x4xf16>
  return
}

// -----

func.func @matmul_batch(%a: tensor<2x3x4xf16>, %b: tensor<3x4x2xf16>) {
  // expected-error @+1 {{'ovir.MatMul' op expects the batch axes, all but the last two, to broadcast under numpy rules, but the lhs is [2, 3, 4] and the rhs is [3, 4, 2]}}
  %0 = ovir.MatMul %a, %b : (tensor<2x3x4xf16>, tensor<3x4x2xf16>) -> tensor<2x3x2xf16>
  return
}

// -----

func.func @matmul_wrong_result(%a: tensor<3x4xf16>, %b: tensor<2x4xf16>) {
  // expected-error @+1 {{'ovir.MatMul' op expects the result shape OpenVINO's shape inference derives, [3, 2], but the result is 'tensor<3x4xf16>'}}
  %0 = ovir.MatMul %a, %b {transpose_b = true} : (tensor<3x4xf16>, tensor<2x4xf16>) -> tensor<3x4xf16>
  return
}

// -----

func.func @batch_norm_rank(%x: tensor<8xf16>, %c: tensor<8xf16>) {
  // expected-error @+1 {{'ovir.BatchNormInference' op expects an input of rank 2 or more, with the channels on axis 1, but it is 'tensor<8xf16>'}}
  %0 = ovir.BatchNormInference %x, %c, %c, %c, %c {epsilon = 1.0e-5 : f64} : (tensor<8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<8xf16>
  return
}

// -----

func.func @batch_norm_parameters(%x: tensor<1x8x4x4xf16>, %c: tensor<8xf16>, %d: tensor<4xf16>) {
  // expected-error @+1 {{'ovir.BatchNormInference' op expects gamma, beta, mean and variance each to be rank 1 with one element per channel, 8, but variance is 'tensor<4xf16>'}}
  %0 = ovir.BatchNormInference %x, %c, %c, %c, %d {epsilon = 1.0e-5 : f64} : (tensor<1x8x4x4xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<4xf16>) -> tensor<1x8x4x4xf16>
  return
}

// -----

func.func @batch_norm_epsilon(%x: tensor<1x8x4x4xf16>, %c: tensor<8xf16>) {
  // expected-error @+1 {{'ovir.BatchNormInference' op expects an epsilon of at least 0, as OpenVINO checks, but epsilon is -1.000000e+00 : f64}}
  %0 = ovir.BatchNormInference %x, %c, %c, %c, %c {epsilon = -1.0 : f64} : (tensor<1x8x4x4xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<1x8x4x4xf16>
  return
}

// -----

func.func @batch_norm_mixed(%x: tensor<1x8x4x4xf16>, %c: tensor<8xf16>, %d: tensor<8xf32>) {
  // expected-error @+1 {{'ovir.BatchNormInference' op expects its operands and result to share one element type, but input is 'f16' and mean is 'f32'}}
  %0 = ovir.BatchNormInference %x, %c, %c, %d, %c {epsilon = 1.0e-5 : f64} : (tensor<1x8x4x4xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf32>, tensor<8xf16>) -> tensor<1x8x4x4xf16>
  return
}

// -----

func.func @mvn_axes_from_argument(%x: tensor<2x8xf16>, %axes: tensor<1xi64>) {
  // expected-error @+1 {{'ovir.MVN' op expects its shape or index operand axes to be produced by an ovir.Constant, so that the result shape is static, but it is produced by a block argument}}
  %0 = ovir.MVN %x, %axes {eps = 1.0e-6 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<2x8xf16>, tensor<1xi64>) -> tensor<2x8xf16>
  return
}

// -----

func.func @mvn_axes_rank(%x: tensor<2x8xf16>) {
  %axes = ovir.Constant dense<-1> : tensor<1x1xi64>
  // expected-error @+1 {{'ovir.MVN' op expects a shape or index operand of rank 1, but axes is 'tensor<1x1xi64>'}}
  %0 = ovir.MVN %x, %axes {eps = 1.0e-6 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<2x8xf16>, tensor<1x1xi64>) -> tensor<2x8xf16>
  return
}

// -----

func.func @mvn_axis_range(%x: tensor<2x8xf16>) {
  %axes = ovir.Constant dense<2> : tensor<1xi64>
  // expected-error @+1 {{'ovir.MVN' op expects every axis in the range -rank to rank - 1, for rank 2, but the axes are [2]}}
  %0 = ovir.MVN %x, %axes {eps = 1.0e-6 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<2x8xf16>, tensor<1xi64>) -> tensor<2x8xf16>
  return
}

// -----

func.func @mvn_axis_repeated(%x: tensor<2x8xf16>) {
  %axes = ovir.Constant dense<[1, -1]> : tensor<2xi64>
  // expected-error @+1 {{'ovir.MVN' op expects no axis named twice, counting a negative axis as rank plus it, for rank 2, but the axes are [1, -1]}}
  %0 = ovir.MVN %x, %axes {eps = 1.0e-6 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<2x8xf16>, tensor<2xi64>) -> tensor<2x8xf16>
  return
}

// -----

func.func @mvn_eps(%x: tensor<2x8xf16>) {
  %axes = ovir.Constant dense<-1> : tensor<1xi64>
  // expected-error @+1 {{'ovir.MVN' op expects a positive, finite eps, as the specification states, but eps is 0.000000e+00 : f32}}
  %0 = ovir.MVN %x, %axes {eps = 0.0 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<2x8xf16>, tensor<1xi64>) -> tensor<2x8xf16>
  return
}

// -----

func.func @mvn_eps_mode(%x: tensor<2x8xf16>) {
  %axes = ovir.Constant dense<-1> : tensor<1xi64>
  // expected-error @+1 {{'ovir.MVN' op expects eps_mode to be "inside_sqrt" or "outside_sqrt", but it is "inside"}}
  %0 = ovir.MVN %x, %axes {eps = 1.0e-6 : f32, eps_mode = "inside", normalize_variance = true} : (tensor<2x8xf16>, tensor<1xi64>) -> tensor<2x8xf16>
  return
}

// -----

func.func @mvn_index_type(%x: tensor<2x8xf16>, %axes: tensor<1xi32>) {
  // expected-error @+1 {{'ovir.MVN' op operand #1 must be static shape tensor without encoding of 64-bit signless integer values, but got 'tensor<1xi32>'}}
  %0 = ovir.MVN %x, %axes {eps = 1.0e-6 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<2x8xf16>, tensor<1xi32>) -> tensor<2x8xf16>
  return
}

// -----

func.func @sdpa_rank(%q: tensor<4x8xf16>) {
  // expected-error @+1 {{'ovir.ScaledDotProductAttention' op expects query, key and value of rank 3 or more, but they are [4, 8], [4, 8] and [4, 8]}}
  %0 = ovir.ScaledDotProductAttention %q, %q, %q {causal = false} : (tensor<4x8xf16>, tensor<4x8xf16>, tensor<4x8xf16>) -> tensor<4x8xf16>
  return
}

// -----

func.func @sdpa_ranks_differ(%q: tensor<1x4x8xf16>, %k: tensor<1x1x4x8xf16>) {
  // expected-error @+1 {{'ovir.ScaledDotProductAttention' op expects query, key and value to have one rank, but they are [1, 4, 8], [1, 1, 4, 8] and [1, 4, 8]}}
  %0 = ovir.ScaledDotProductAttention %q, %k, %q {causal = false} : (tensor<1x4x8xf16>, tensor<1x1x4x8xf16>, tensor<1x4x8xf16>) -> tensor<1x4x8xf16>
  return
}

// -----

func.func @sdpa_leading(%q: tensor<1x3x4x8xf16>, %k: tensor<1x2x4x8xf16>) {
  // expected-error @+1 {{'ovir.ScaledDotProductAttention' op expects query, key and value to agree on every axis before the last two, but they are [1, 3, 4, 8], [1, 2, 4, 8] and [1, 3, 4, 8]}}
  %0 = ovir.ScaledDotProductAttention %q, %k, %q {causal = false} : (tensor<1x3x4x8xf16>, tensor<1x2x4x8xf16>, tensor<1x3x4x8xf16>) -> tensor<1x3x4x8xf16>
  return
}

// -----

func.func @sdpa_head_size(%q: tensor<1x4x8xf16>, %k: tensor<1x4x6xf16>) {
  // expected-error @+1 {{'ovir.ScaledDotProductAttention' op expects the query and the key to share the last extent, E, but they are 8 and 6}}
  %0 = ovir.ScaledDotProductAttention %q, %k, %q {causal = false} : (tensor<1x4x8xf16>, tensor<1x4x6xf16>, tensor<1x4x8xf16>) -> tensor<1x4x8xf16>
  return
}

// -----

func.func @sdpa_sequence(%q: tensor<1x4x8xf16>, %k: tensor<1x5x8xf16>, %v: tensor<1x4x8xf16>) {
  // expected-error @+1 {{'ovir.ScaledDotProductAttention' op expects the key and the value to share the second to last extent, S, but they are 5 and 4}}
  %0 = ovir.ScaledDotProductAttention %q, %k, %v {causal = false} : (tensor<1x4x8xf16>, tensor<1x5x8xf16>, tensor<1x4x8xf16>) -> tensor<1x4x8xf16>
  return
}
