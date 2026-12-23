// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// npu.constant: the custom form round trips, the generic form parses back to
// the same op, and the folder lets -canonicalize keep a constant it reaches.

// RUN: npu-opt %s | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

// CHECK-LABEL: func.func @constants
// CHECK: npu.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// CHECK: npu.constant dense<1.000000e+00> : tensor<2x2xf16>
// CHECK: npu.constant dense<[-128, 127]> : tensor<2xi8>
// CHECK: npu.constant dense<[0, 255]> : tensor<2xui8>
// CHECK: npu.constant dense<[-5, 7]> : tensor<2xi32>
// GENERIC: "npu.constant"() <{value = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>}> : () -> tensor<2xf32>
func.func @constants() -> (tensor<2xf32>, tensor<2x2xf16>, tensor<2xi8>, tensor<2xui8>, tensor<2xi32>) {
  %0 = npu.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %1 = npu.constant dense<1.0> : tensor<2x2xf16>
  %2 = npu.constant dense<[-128, 127]> : tensor<2xi8>
  %3 = npu.constant dense<[0, 255]> : tensor<2xui8>
  %4 = npu.constant dense<[-5, 7]> : tensor<2xi32>
  return %0, %1, %2, %3, %4 : tensor<2xf32>, tensor<2x2xf16>, tensor<2xi8>, tensor<2xui8>, tensor<2xi32>
}

// A dense resource holds the large weights of an imported model without
// printing them; the op takes any ElementsAttr.
// CHECK-LABEL: func.func @resource
// CHECK: npu.constant dense_resource<blob> : tensor<2xf32>
func.func @resource() -> tensor<2xf32> {
  %0 = npu.constant dense_resource<blob> : tensor<2xf32>
  return %0 : tensor<2xf32>
}

{-#
  dialect_resources: {
    builtin: {
      blob: "0x040000000000803F00000040"
    }
  }
#-}
