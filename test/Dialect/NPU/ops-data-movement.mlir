// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// reshape, transpose, concat and slice on the suite's shapes: each custom
// form round trips and the generic form parses back. They move any element
// type of the dialect, quantized storage included.

// RUN: npu-opt %s | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

// CHECK-LABEL: func.func @reshape
// CHECK: npu.reshape %{{.*}} : tensor<1x512x1x1xf32> to tensor<1x512xf32>
// CHECK: npu.reshape %{{.*}} : tensor<1x1x3x197x64xi8> to tensor<1x3x197x64xi8>
// GENERIC: "npu.reshape"(%{{.*}}) : (tensor<1x512x1x1xf32>) -> tensor<1x512xf32>
func.func @reshape(%x: tensor<1x512x1x1xf32>, %q: tensor<1x1x3x197x64xi8>) {
  %0 = npu.reshape %x : tensor<1x512x1x1xf32> to tensor<1x512xf32>
  %1 = npu.reshape %q : tensor<1x1x3x197x64xi8> to tensor<1x3x197x64xi8>
  return
}

// CHECK-LABEL: func.func @transpose
// CHECK: npu.transpose %{{.*}} {permutation = array<i64: 2, 0, 3, 1, 4>} : (tensor<1x197x3x3x64xf32>) -> tensor<3x1x3x197x64xf32>
// CHECK: npu.transpose %{{.*}} {permutation = array<i64: 0, 2, 3, 1>} : (tensor<1x5x3x6xf16>) -> tensor<1x3x6x5xf16>
// GENERIC: "npu.transpose"(%{{.*}}) <{permutation = array<i64: 2, 0, 3, 1, 4>}> : (tensor<1x197x3x3x64xf32>) -> tensor<3x1x3x197x64xf32>
func.func @transpose(%x: tensor<1x197x3x3x64xf32>, %y: tensor<1x5x3x6xf16>) {
  %0 = npu.transpose %x {permutation = array<i64: 2, 0, 3, 1, 4>} : (tensor<1x197x3x3x64xf32>) -> tensor<3x1x3x197x64xf32>
  %1 = npu.transpose %y {permutation = array<i64: 0, 2, 3, 1>} : (tensor<1x5x3x6xf16>) -> tensor<1x3x6x5xf16>
  return
}

// CHECK-LABEL: func.func @concat
// CHECK: npu.concat %{{.*}}, %{{.*}}, %{{.*}} {axis = 1 : i64} : (tensor<1x4x8x8xf32>, tensor<1x6x8x8xf32>, tensor<1x2x8x8xf32>) -> tensor<1x12x8x8xf32>
// CHECK: npu.concat %{{.*}}, %{{.*}} {axis = 1 : i64} : (tensor<1x1x192xf32>, tensor<1x196x192xf32>) -> tensor<1x197x192xf32>
// GENERIC: "npu.concat"(%{{.*}}, %{{.*}}, %{{.*}}) <{axis = 1 : i64}> : (tensor<1x4x8x8xf32>, tensor<1x6x8x8xf32>, tensor<1x2x8x8xf32>) -> tensor<1x12x8x8xf32>
func.func @concat(%a: tensor<1x4x8x8xf32>, %b: tensor<1x6x8x8xf32>, %c: tensor<1x2x8x8xf32>,
                  %cls: tensor<1x1x192xf32>, %patches: tensor<1x196x192xf32>) {
  %0 = npu.concat %a, %b, %c {axis = 1 : i64} : (tensor<1x4x8x8xf32>, tensor<1x6x8x8xf32>, tensor<1x2x8x8xf32>) -> tensor<1x12x8x8xf32>
  %1 = npu.concat %cls, %patches {axis = 1 : i64} : (tensor<1x1x192xf32>, tensor<1x196x192xf32>) -> tensor<1x197x192xf32>
  return
}

// CHECK-LABEL: func.func @slice
// CHECK: npu.slice %{{.*}} {offsets = array<i64: 2, 0, 0, 0, 0>, sizes = array<i64: 1, 1, 3, 197, 64>} : (tensor<3x1x3x197x64xf32>) -> tensor<1x1x3x197x64xf32>
// CHECK: npu.slice %{{.*}} {offsets = array<i64: 0, 0, 0>, sizes = array<i64: 1, 1, 192>} : (tensor<1x197x192xf32>) -> tensor<1x1x192xf32>
// GENERIC: "npu.slice"(%{{.*}}) <{offsets = array<i64: 2, 0, 0, 0, 0>, sizes = array<i64: 1, 1, 3, 197, 64>}> : (tensor<3x1x3x197x64xf32>) -> tensor<1x1x3x197x64xf32>
func.func @slice(%qkv: tensor<3x1x3x197x64xf32>, %seq: tensor<1x197x192xf32>) {
  %0 = npu.slice %qkv {offsets = array<i64: 2, 0, 0, 0, 0>, sizes = array<i64: 1, 1, 3, 197, 64>} : (tensor<3x1x3x197x64xf32>) -> tensor<1x1x3x197x64xf32>
  %1 = npu.slice %seq {offsets = array<i64: 0, 0, 0>, sizes = array<i64: 1, 1, 192>} : (tensor<1x197x192xf32>) -> tensor<1x1x192xf32>
  return
}
