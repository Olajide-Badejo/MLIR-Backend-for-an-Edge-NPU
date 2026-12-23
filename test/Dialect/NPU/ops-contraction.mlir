// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// matmul, batch_norm, layer_norm and scaled_dot_product_attention on the
// suite's shapes: each custom form round trips and the generic form parses
// back.

// RUN: npu-opt %s | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

// CHECK-LABEL: func.func @matmul
// CHECK: npu.matmul %{{.*}}, %{{.*}} : (tensor<1x197x192xf32>, tensor<192x576xf32>) -> tensor<1x197x576xf32>
// CHECK: npu.matmul %{{.*}}, %{{.*}} : (tensor<1x512xf16>, tensor<512x1000xf16>) -> tensor<1x1000xf16>
// CHECK: npu.matmul %{{.*}}, %{{.*}} : (tensor<2x1x4x8xf32>, tensor<3x8x5xf32>) -> tensor<2x3x4x5xf32>
// GENERIC: "npu.matmul"(%{{.*}}, %{{.*}}) : (tensor<1x197x192xf32>, tensor<192x576xf32>) -> tensor<1x197x576xf32>
func.func @matmul(%seq: tensor<1x197x192xf32>, %w: tensor<192x576xf32>,
                  %x: tensor<1x512xf16>, %fc: tensor<512x1000xf16>,
                  %a: tensor<2x1x4x8xf32>, %b: tensor<3x8x5xf32>) {
  %0 = npu.matmul %seq, %w : (tensor<1x197x192xf32>, tensor<192x576xf32>) -> tensor<1x197x576xf32>
  %1 = npu.matmul %x, %fc : (tensor<1x512xf16>, tensor<512x1000xf16>) -> tensor<1x1000xf16>
  %2 = npu.matmul %a, %b : (tensor<2x1x4x8xf32>, tensor<3x8x5xf32>) -> tensor<2x3x4x5xf32>
  return
}

// CHECK-LABEL: func.func @norms
// CHECK: npu.batch_norm %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {epsilon = 9.99999974E-6 : f32} : (tensor<1x8x8x8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x8x8xf32>
// CHECK: npu.layer_norm %{{.*}}, %{{.*}}, %{{.*}} {epsilon = 9.99999997E-7 : f32} : (tensor<1x197x192xf32>, tensor<192xf32>, tensor<192xf32>) -> tensor<1x197x192xf32>
// GENERIC: "npu.batch_norm"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{epsilon = 9.99999974E-6 : f32}>
// GENERIC: "npu.layer_norm"(%{{.*}}, %{{.*}}, %{{.*}}) <{epsilon = 9.99999997E-7 : f32}>
func.func @norms(%x: tensor<1x8x8x8xf32>, %p: tensor<8xf32>,
                 %seq: tensor<1x197x192xf32>, %s: tensor<192xf32>) {
  %0 = npu.batch_norm %x, %p, %p, %p, %p {epsilon = 1.0e-5 : f32} : (tensor<1x8x8x8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x8x8xf32>
  %1 = npu.layer_norm %seq, %s, %s {epsilon = 1.0e-6 : f32} : (tensor<1x197x192xf32>, tensor<192xf32>, tensor<192xf32>) -> tensor<1x197x192xf32>
  return
}

// CHECK-LABEL: func.func @attention
// CHECK: npu.scaled_dot_product_attention %{{.*}}, %{{.*}}, %{{.*}} : (tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>) -> tensor<1x3x197x64xf32>
// CHECK: npu.scaled_dot_product_attention %{{.*}}, %{{.*}}, %{{.*}} : (tensor<2x4x5x8xf16>, tensor<2x4x7x8xf16>, tensor<2x4x7x16xf16>) -> tensor<2x4x5x16xf16>
// GENERIC: "npu.scaled_dot_product_attention"(%{{.*}}, %{{.*}}, %{{.*}}) : (tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>) -> tensor<1x3x197x64xf32>
func.func @attention(%q: tensor<1x3x197x64xf32>,
                     %a: tensor<2x4x5x8xf16>, %b: tensor<2x4x7x8xf16>, %c: tensor<2x4x7x16xf16>) {
  %0 = npu.scaled_dot_product_attention %q, %q, %q : (tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>) -> tensor<1x3x197x64xf32>
  %1 = npu.scaled_dot_product_attention %a, %b, %c : (tensor<2x4x5x8xf16>, tensor<2x4x7x8xf16>, tensor<2x4x7x16xf16>) -> tensor<2x4x5x16xf16>
  return
}
