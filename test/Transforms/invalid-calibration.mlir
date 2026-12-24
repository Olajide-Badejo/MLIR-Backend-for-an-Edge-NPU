// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The quantization pass refuses a calibration file that does not fit the
// module, or whose parameters are malformed, naming the value (ADR 0049).
// Each input under Inputs/ is base.json broken in one way; base.json itself
// passes (the first RUN line), so every refusal below is that one change.

// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/base.json config=minmax-symmetric" | FileCheck %s --check-prefix=OK
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/absent.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=ABSENT
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/base.json config=median-symmetric" 2>&1 | FileCheck %s --check-prefix=CONFIG
// RUN: not npu-opt %s --npu-quantize="config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=NOFILE
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/not-json.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=NOTJSON
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/bad-schema.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=SCHEMA
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/op-count.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=OPCOUNT
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/no-values.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=NOVALUES
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/value-not-object.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=NOTOBJECT
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/no-key.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=NOKEY
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/arg-out-of-range.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=ARGRANGE
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/op-out-of-range.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=OPRANGE
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/bad-key.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=BADKEY
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/producer.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=PRODUCER
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/shape.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=SHAPE
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/element-type.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=ELEMENT
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/no-config.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=NOCONFIG
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/scale-zero.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=SCALEZERO
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/scale-negative.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=SCALENEG
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/scale-f32-overflow.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=SCALEBIG
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/storage.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=STORAGE
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/zero-point-i8.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=ZPI8
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/zero-point-ui8.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=ZPUI8
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/missing-value.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/extra-value.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=EXTRA
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/tiny-scale.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=BIAS

// OK: npu.quantize %arg0
// OK: npu.constant dense<{{.*}}> : tensor<2x2x1x1xi8>
// OK: npu.constant dense<[127, -127]> : tensor<2xi32>
// ABSENT: error: cannot read the calibration file '{{.*}}absent.json'
// CONFIG: error: npu-quantize needs config=<method>-<symmetry>, one of minmax, percentile, mse or entropy and symmetric or asymmetric, not 'median-symmetric'
// NOFILE: error: npu-quantize needs calibration=<statistics file>
// NOTJSON: error: {{.*}}' is not JSON:
// SCHEMA: error: {{.*}}' is not npu-calibration/1
// OPCOUNT: error: {{.*}}the calibration file was written for a module of 4 ops and 1 arguments, and this one has 3 and 1
// NOVALUES: error: {{.*}}the calibration file has no values
// NOTOBJECT: error: {{.*}}a calibration value is not an object
// NOKEY: error: {{.*}}a calibration value has no key
// ARGRANGE: error: {{.*}}the calibration key arg1 names no argument of the function
// OPRANGE: error: {{.*}}the calibration key op:7 names no op result of the function
// BADKEY: error: {{.*}}the calibration key value7 is neither arg<N> nor op:<I>
// PRODUCER: error: {{.*}}the calibration value arg0 was produced by 'npu.relu' when calibrated, and here by 'argument'
// SHAPE: error: {{.*}}the calibration value arg0 has another type than 'tensor<1x2x4x4xf32>'
// ELEMENT: error: {{.*}}the calibration value arg0 has another type than 'tensor<1x2x4x4xf32>'
// NOCONFIG: error: {{.*}}the calibration value arg0 has no parameters for minmax-symmetric
// SCALEZERO: error: {{.*}}the calibration value arg0 has a scale that is not finite and positive for minmax-symmetric
// SCALENEG: error: {{.*}}the calibration value arg0 has a scale that is not finite and positive for minmax-symmetric
// SCALEBIG: error: {{.*}}the calibration value arg0 has a scale that is not finite and positive for minmax-symmetric
// STORAGE: error: {{.*}}the calibration value arg0 has a storage type other than i8 or ui8
// ZPI8: error: {{.*}}the calibration value arg0 has a zero point outside i8
// ZPUI8: error: {{.*}}the calibration value arg0 has a zero point outside ui8
// MISSING: error: {{.*}}reads the value arg0, which the calibration file has no statistics for
// EXTRA: error: {{.*}}the calibration file names op:2, which the INT8 policy does not quantize
// BIAS: error: {{.*}}has a bias of 5.000000e-01 in channel 0, which does not fit an i32 at scale

func.func @main(%x: tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32> {
  %w = npu.constant dense<[[[[1.0]], [[0.25]]], [[[-0.5]], [[0.5]]]]> : tensor<2x2x1x1xf32>
  %b = npu.constant dense<[0.5, -0.25]> : tensor<2xf32>
  %y = npu.conv2d %x, %w, %b {dilations = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x4x4xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>) -> tensor<1x2x4x4xf32>
  return %y : tensor<1x2x4x4xf32>
}
