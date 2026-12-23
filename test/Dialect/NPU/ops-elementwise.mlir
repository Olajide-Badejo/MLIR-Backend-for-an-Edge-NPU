// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The elementwise ops: each custom form round trips, and the generic form
// parses back to the same ops. The shapes are the suite's (op_census.json).

// RUN: npu-opt %s | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

// CHECK-LABEL: func.func @binary
// CHECK: npu.add %{{.*}}, %{{.*}} : (tensor<1x64x56x56xf32>, tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// CHECK: npu.add %{{.*}}, %{{.*}} : (tensor<1x197x192xf32>, tensor<192xf32>) -> tensor<1x197x192xf32>
// CHECK: npu.mul %{{.*}}, %{{.*}} : (tensor<1x64x1x1xf32>, tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// CHECK: npu.mul %{{.*}}, %{{.*}} : (tensor<4x1xf16>, tensor<1x5xf16>) -> tensor<4x5xf16>
// GENERIC: "npu.add"(%{{.*}}, %{{.*}}) : (tensor<1x64x56x56xf32>, tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// GENERIC: "npu.mul"(%{{.*}}, %{{.*}}) : (tensor<1x64x1x1xf32>, tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
func.func @binary(%x: tensor<1x64x56x56xf32>, %seq: tensor<1x197x192xf32>,
                  %bias: tensor<192xf32>, %scale: tensor<1x64x1x1xf32>,
                  %a: tensor<4x1xf16>, %b: tensor<1x5xf16>) {
  %0 = npu.add %x, %x : (tensor<1x64x56x56xf32>, tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  %1 = npu.add %seq, %bias : (tensor<1x197x192xf32>, tensor<192xf32>) -> tensor<1x197x192xf32>
  %2 = npu.mul %scale, %x : (tensor<1x64x1x1xf32>, tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  %3 = npu.mul %a, %b : (tensor<4x1xf16>, tensor<1x5xf16>) -> tensor<4x5xf16>
  return
}

// CHECK-LABEL: func.func @unary
// CHECK: npu.relu %{{.*}} : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// CHECK: npu.clamp %{{.*}} {max = 6.000000e+00 : f32, min = 0.000000e+00 : f32} : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// CHECK: npu.sigmoid %{{.*}} : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// CHECK: npu.hard_sigmoid %{{.*}} {alpha = 0.166666672 : f32, beta = 5.000000e-01 : f32} : (tensor<1x64x1x1xf32>) -> tensor<1x64x1x1xf32>
// CHECK: npu.hard_swish %{{.*}} : (tensor<1x1024xf16>) -> tensor<1x1024xf16>
// CHECK: npu.gelu %{{.*}} : (tensor<1x197x192xf32>) -> tensor<1x197x192xf32>
// GENERIC: "npu.relu"(%{{.*}}) : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// GENERIC: "npu.clamp"(%{{.*}}) <{max = 6.000000e+00 : f32, min = 0.000000e+00 : f32}> : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// GENERIC: "npu.sigmoid"(%{{.*}}) : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
// GENERIC: "npu.hard_sigmoid"(%{{.*}}) <{alpha = 0.166666672 : f32, beta = 5.000000e-01 : f32}>
// GENERIC: "npu.hard_swish"(%{{.*}}) : (tensor<1x1024xf16>) -> tensor<1x1024xf16>
// GENERIC: "npu.gelu"(%{{.*}}) : (tensor<1x197x192xf32>) -> tensor<1x197x192xf32>
func.func @unary(%x: tensor<1x64x56x56xf32>, %s: tensor<1x64x1x1xf32>,
                 %h: tensor<1x1024xf16>, %seq: tensor<1x197x192xf32>) {
  %0 = npu.relu %x : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  %1 = npu.clamp %x {min = 0.0 : f32, max = 6.0 : f32} : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  %2 = npu.sigmoid %x : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xf32>
  %3 = npu.hard_sigmoid %s {alpha = 0.166666672 : f32, beta = 0.5 : f32} : (tensor<1x64x1x1xf32>) -> tensor<1x64x1x1xf32>
  %4 = npu.hard_swish %h : (tensor<1x1024xf16>) -> tensor<1x1024xf16>
  %5 = npu.gelu %seq : (tensor<1x197x192xf32>) -> tensor<1x197x192xf32>
  return
}
