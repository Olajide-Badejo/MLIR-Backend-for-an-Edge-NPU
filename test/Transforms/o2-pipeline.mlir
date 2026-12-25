// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The -O2 pipeline (ADR 0059) and its leave one out switches, on a squeeze
// and excitation gate (a convolution, a hard sigmoid, a multiply) feeding a
// second convolution. With a calibration file it quantizes both
// convolutions; `quantize=false`, or no file, leaves the module float;
// `keep-float` keeps the named op float; `fold-hard-sigmoid=false` keeps
// the hard sigmoid. The fold runs before quantization, so the calibration
// file written for the module as imported applies unchanged (op:4 is the
// multiply in both). Every variant is lowered to ovir.

// RUN: npu-opt %s --npu-o2="calibration=%S/Inputs/o2.json config=minmax-symmetric" | FileCheck %s --check-prefix=O2
// RUN: npu-opt %s --npu-o2="calibration=%S/Inputs/o2.json config=minmax-symmetric quantize=false" | FileCheck %s --check-prefix=NOQ
// RUN: npu-opt %s --npu-o2 | FileCheck %s --check-prefix=NOQ
// RUN: npu-opt %s --npu-o2="calibration=%S/Inputs/o2.json config=minmax-symmetric keep-float=head" | FileCheck %s --check-prefix=KEEP
// RUN: npu-opt %s --npu-o2="calibration=%S/Inputs/o2.json config=minmax-symmetric fold-hard-sigmoid=false" | FileCheck %s --check-prefix=NOFOLD

// O2: ovir.FakeQuantize
// O2-NOT: ovir.HSigmoid
// O2: ovir.Clamp
// NOQ-NOT: ovir.FakeQuantize
// NOQ: ovir.Clamp
// KEEP-COUNT-1: ovir.FakeQuantize
// KEEP-NOT: ovir.FakeQuantize
// NOFOLD: ovir.HSigmoid
func.func @main(%x: tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32> {
  %w = npu.constant dense<[[[[2.0]], [[1.0]]], [[[-4.0]], [[0.5]]]]> : tensor<2x2x1x1xf32>
  %b = npu.constant dense<[1.0, -2.0]> : tensor<2xf32>
  %c = npu.conv2d %x, %w, %b {dilations = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x1x1xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>) -> tensor<1x2x1x1xf32> loc("gate")
  %h = npu.hard_sigmoid %c {alpha = 0.166666672 : f32, beta = 0.5 : f32} : (tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  %y = npu.mul %h, %x : (tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  %w2 = npu.constant dense<[[[[1.0]], [[1.0]]], [[[0.5]], [[0.25]]]]> : tensor<2x2x1x1xf32>
  %b2 = npu.constant dense<[0.0, 1.0]> : tensor<2xf32>
  %z = npu.conv2d %y, %w2, %b2 {dilations = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x1x1xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>) -> tensor<1x2x1x1xf32> loc("head")
  return %z : tensor<1x2x1x1xf32>
}
