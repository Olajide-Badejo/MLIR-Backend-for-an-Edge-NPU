// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The -O0 precision policy (ADR 0033): compute in f16, a Convert at each f32
// argument and result so the model keeps its imported interface, f32 weights
// rounded once to f16 constants, f16 and integer values untouched. The
// compute-precision=f32 option keeps f32 throughout and adds no Convert.

// RUN: npu-opt %s --split-input-file --npu-o0 | FileCheck %s
// RUN: npu-opt %s --split-input-file --convert-npu-to-ovir="compute-precision=f32" | FileCheck %s --check-prefix=F32
// RUN: npu-opt %s --split-input-file --npu-o0 --mlir-print-debuginfo | FileCheck %s --check-prefix=LOC

// The signature stays f32; the body is f16 between one Convert per argument
// and one per result.
// CHECK-LABEL: func.func @edges(%arg0: tensor<1x8xf32>, %arg1: tensor<1x8xf32>) -> (tensor<1x8xf32>, tensor<1x8xf32>)
// CHECK-NEXT: %[[A:.*]] = ovir.Convert %arg0 {destination_type = f16} : (tensor<1x8xf32>) -> tensor<1x8xf16>
// CHECK-NEXT: %[[B:.*]] = ovir.Convert %arg1 {destination_type = f16} : (tensor<1x8xf32>) -> tensor<1x8xf16>
// CHECK-NEXT: %[[S:.*]] = ovir.Add %[[A]], %[[B]] : (tensor<1x8xf16>, tensor<1x8xf16>) -> tensor<1x8xf16>
// CHECK-NEXT: %[[R:.*]] = ovir.Relu %[[S]] : (tensor<1x8xf16>) -> tensor<1x8xf16>
// CHECK-NEXT: %[[O0:.*]] = ovir.Convert %[[S]] {destination_type = f32} : (tensor<1x8xf16>) -> tensor<1x8xf32>
// CHECK-NEXT: %[[O1:.*]] = ovir.Convert %[[R]] {destination_type = f32} : (tensor<1x8xf16>) -> tensor<1x8xf32>
// CHECK-NEXT: return %[[O0]], %[[O1]] : tensor<1x8xf32>, tensor<1x8xf32>
// F32-LABEL: func.func @edges
// F32-NOT: ovir.Convert
// F32: %[[S:.*]] = ovir.Add %arg0, %arg1 : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xf32>
// F32-NOT: ovir.Convert
// F32: return
// LOC-LABEL: func.func @edges
// LOC: ovir.Convert %arg0 {destination_type = f16} : (tensor<1x8xf32>) -> tensor<1x8xf16> loc(#[[IN0:loc[0-9]*]])
// LOC: ovir.Add {{.*}} loc(#[[SUM:loc[0-9]*]])
// LOC: ovir.Convert {{.*}} {destination_type = f32} : (tensor<1x8xf16>) -> tensor<1x8xf32> loc(#[[OUT0:loc[0-9]*]])
// LOC-DAG: #[[IN0]] = loc("input0/to_f16")
// LOC-DAG: #[[SUM]] = loc("sum")
// LOC-DAG: #[[OUT0]] = loc("output0/to_f32")
func.func @edges(%x: tensor<1x8xf32>, %y: tensor<1x8xf32>) -> (tensor<1x8xf32>, tensor<1x8xf32>) {
  %0 = npu.add %x, %y : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xf32> loc("sum")
  %1 = npu.relu %0 : (tensor<1x8xf32>) -> tensor<1x8xf32>
  return %0, %1 : tensor<1x8xf32>, tensor<1x8xf32>
}

// -----

// An f16 model needs no Convert at all.
// CHECK-LABEL: func.func @already_f16
// CHECK-NOT: ovir.Convert
// CHECK: %[[R:.*]] = ovir.Relu %arg0 : (tensor<4xf16>) -> tensor<4xf16>
// CHECK-NEXT: return %[[R]] : tensor<4xf16>
func.func @already_f16(%x: tensor<4xf16>) -> tensor<4xf16> {
  %0 = npu.relu %x : (tensor<4xf16>) -> tensor<4xf16>
  return %0 : tensor<4xf16>
}

// -----

// A weight is rounded once, to nearest with ties to even: 0.1 is the f16
// 0x2E66 (0.0999755859375, printed 9.997550e-02), 1/3 is 0x3555 (printed
// 3.332520e-01), 65504 is f16's largest finite value, and 1e-8 is below
// f16's smallest subnormal and rounds to 0.
// CHECK-LABEL: func.func @weights
// CHECK: ovir.Constant dense<[9.997550e-02, 3.332520e-01, 6.550400e+04, 0.000000e+00]> : tensor<4xf16>
// F32-LABEL: func.func @weights
// F32: ovir.Constant dense<[1.000000e-01, 0.333333343, 6.550400e+04, 9.99999993E-9]> : tensor<4xf32>
func.func @weights(%x: tensor<4xf32>) -> tensor<4xf32> {
  %w = npu.constant dense<[0.1, 0.333333343, 65504.0, 1.0e-8]> : tensor<4xf32>
  %0 = npu.mul %x, %w : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// An integer argument and an integer result are not compute values: they
// keep their types and get no Convert.
// CHECK-LABEL: func.func @integers(%arg0: tensor<4xi8>) -> tensor<4xi8>
// CHECK-NOT: ovir.Convert
// CHECK: return %arg0 : tensor<4xi8>
func.func @integers(%x: tensor<4xi8>) -> tensor<4xi8> {
  return %x : tensor<4xi8>
}
