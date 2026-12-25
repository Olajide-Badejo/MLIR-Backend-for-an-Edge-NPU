// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The folders the dialect has carried since P2: each is exact. The
// canonicalization patterns of -O1 (ADR 0056) have their own tests under
// test/Transforms/O1.

// RUN: npu-opt %s --canonicalize --split-input-file | FileCheck %s

// A reshape to its own type is its input.
// CHECK-LABEL: func.func @reshape_to_same_type
// CHECK-NOT: npu.reshape
// CHECK: return %arg0
func.func @reshape_to_same_type(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = npu.reshape %x : tensor<2x3xf32> to tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

// -----

// A reshape of a reshape is one reshape of the first input.
// CHECK-LABEL: func.func @reshape_of_reshape
// CHECK: %[[R:.*]] = npu.reshape %arg0 : tensor<1x512x1x1xf32> to tensor<1x512xf32>
// CHECK-NOT: npu.reshape
// CHECK: return %[[R]]
func.func @reshape_of_reshape(%x: tensor<1x512x1x1xf32>) -> tensor<1x512xf32> {
  %0 = npu.reshape %x : tensor<1x512x1x1xf32> to tensor<512xf32>
  %1 = npu.reshape %0 : tensor<512xf32> to tensor<1x512xf32>
  return %1 : tensor<1x512xf32>
}

// -----

// Back to the original shape: the two reshapes cancel.
// CHECK-LABEL: func.func @reshape_round_trip
// CHECK-NOT: npu.reshape
// CHECK: return %arg0
func.func @reshape_round_trip(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = npu.reshape %x : tensor<2x3xf32> to tensor<6xf32>
  %1 = npu.reshape %0 : tensor<6xf32> to tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}

// -----

// The identity permutation moves nothing; any other is kept.
// CHECK-LABEL: func.func @transposes
// CHECK: %[[T:.*]] = npu.transpose %arg0 {permutation = array<i64: 1, 0>}
// CHECK-NOT: npu.transpose
// CHECK: return %arg0, %[[T]]
func.func @transposes(%x: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<3x2xf32>) {
  %0 = npu.transpose %x {permutation = array<i64: 0, 1>} : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %1 = npu.transpose %x {permutation = array<i64: 1, 0>} : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %0, %1 : tensor<2x3xf32>, tensor<3x2xf32>
}

// -----

// Constants survive canonicalization: the folder returns the value and the
// dialect's materializer writes it back as npu.constant. An unused one is
// removed, because every npu op is pure.
// CHECK-LABEL: func.func @constants
// CHECK: %[[C:.*]] = npu.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// CHECK-NOT: npu.constant
// CHECK: return %[[C]]
func.func @constants() -> tensor<2xf32> {
  %0 = npu.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %1 = npu.constant dense<[3.0, 4.0]> : tensor<2xf32>
  return %0 : tensor<2xf32>
}
