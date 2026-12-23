// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// Every ovir op: the custom form round trips, and the generic form parses
// back to the same ops. Shapes are the suite's where the op serves one.

// RUN: npu-opt %s | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

// CHECK-LABEL: func.func @infrastructure
// CHECK: ovir.Constant dense<1.000000e+00> : tensor<8x3x3x3xf16>
// CHECK: ovir.Constant dense<[1, -1]> : tensor<2xi64>
// CHECK: ovir.Convert %{{.*}} {destination_type = f16} : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf16>
// CHECK: ovir.Convert %{{.*}} {destination_type = f16} : (tensor<2x3xi8>) -> tensor<2x3xf16>
// GENERIC: "ovir.Constant"() <{value = dense<1.000000e+00> : tensor<8x3x3x3xf16>}> : () -> tensor<8x3x3x3xf16>
// GENERIC: "ovir.Convert"(%{{.*}}) <{destination_type = f16}> : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf16>
func.func @infrastructure(%x: tensor<1x3x8x8xf32>, %q: tensor<2x3xi8>) {
  %w = ovir.Constant dense<1.0> : tensor<8x3x3x3xf16>
  %s = ovir.Constant dense<[1, -1]> : tensor<2xi64>
  %h = ovir.Convert %x {destination_type = f16} : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf16>
  %d = ovir.Convert %q {destination_type = f16} : (tensor<2x3xi8>) -> tensor<2x3xf16>
  return
}

// CHECK-LABEL: func.func @elementwise
// CHECK: ovir.Add %{{.*}}, %{{.*}} : (tensor<1x197x192xf16>, tensor<192xf16>) -> tensor<1x197x192xf16>
// CHECK: ovir.Add %{{.*}}, %{{.*}} {auto_broadcast = "none"} : (tensor<192xf16>, tensor<192xf16>) -> tensor<192xf16>
// CHECK: ovir.Multiply %{{.*}}, %{{.*}} : (tensor<1x96x1x1xf16>, tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
// CHECK: ovir.Subtract %{{.*}}, %{{.*}} : (tensor<1x96x14x14xf16>, tensor<1x96x1x1xf16>) -> tensor<1x96x14x14xf16>
// CHECK: ovir.Relu %{{.*}} : (tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
// CHECK: ovir.Sigmoid %{{.*}} : (tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
// CHECK: ovir.HSwish %{{.*}} : (tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
// CHECK: ovir.HSigmoid %{{.*}} : (tensor<1x96x1x1xf16>) -> tensor<1x96x1x1xf16>
// CHECK: ovir.Gelu %{{.*}} : (tensor<1x197x192xf16>) -> tensor<1x197x192xf16>
// CHECK: ovir.Gelu %{{.*}} {approximation_mode = "TANH"} : (tensor<1x197x192xf16>) -> tensor<1x197x192xf16>
// CHECK: ovir.Clamp %{{.*}} {max = 6.000000e+00 : f64, min = 0.000000e+00 : f64} : (tensor<1x96x14x14xf32>) -> tensor<1x96x14x14xf32>
// GENERIC: "ovir.Add"(%{{.*}}, %{{.*}}) <{auto_broadcast = "numpy"}> : (tensor<1x197x192xf16>, tensor<192xf16>) -> tensor<1x197x192xf16>
// GENERIC: "ovir.Multiply"(%{{.*}}, %{{.*}}) <{auto_broadcast = "numpy"}>
// GENERIC: "ovir.Subtract"(%{{.*}}, %{{.*}}) <{auto_broadcast = "numpy"}>
// GENERIC: "ovir.Relu"(%{{.*}}) : (tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
// GENERIC: "ovir.Sigmoid"(%{{.*}})
// GENERIC: "ovir.HSwish"(%{{.*}})
// GENERIC: "ovir.HSigmoid"(%{{.*}})
// GENERIC: "ovir.Gelu"(%{{.*}}) <{approximation_mode = "ERF"}>
// GENERIC: "ovir.Clamp"(%{{.*}}) <{max = 6.000000e+00 : f64, min = 0.000000e+00 : f64}>
func.func @elementwise(%seq: tensor<1x197x192xf16>, %bias: tensor<192xf16>,
                       %scale: tensor<1x96x1x1xf16>, %x: tensor<1x96x14x14xf16>,
                       %x32: tensor<1x96x14x14xf32>) {
  %0 = ovir.Add %seq, %bias : (tensor<1x197x192xf16>, tensor<192xf16>) -> tensor<1x197x192xf16>
  %1 = ovir.Add %bias, %bias {auto_broadcast = "none"} : (tensor<192xf16>, tensor<192xf16>) -> tensor<192xf16>
  %2 = ovir.Multiply %scale, %x : (tensor<1x96x1x1xf16>, tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
  %3 = ovir.Subtract %x, %scale : (tensor<1x96x14x14xf16>, tensor<1x96x1x1xf16>) -> tensor<1x96x14x14xf16>
  %4 = ovir.Relu %x : (tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
  %5 = ovir.Sigmoid %x : (tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
  %6 = ovir.HSwish %x : (tensor<1x96x14x14xf16>) -> tensor<1x96x14x14xf16>
  %7 = ovir.HSigmoid %scale : (tensor<1x96x1x1xf16>) -> tensor<1x96x1x1xf16>
  %8 = ovir.Gelu %seq : (tensor<1x197x192xf16>) -> tensor<1x197x192xf16>
  %9 = ovir.Gelu %seq {approximation_mode = "TANH"} : (tensor<1x197x192xf16>) -> tensor<1x197x192xf16>
  %10 = ovir.Clamp %x32 {min = 0.0 : f64, max = 6.0 : f64} : (tensor<1x96x14x14xf32>) -> tensor<1x96x14x14xf32>
  return
}

// CHECK-LABEL: func.func @windowed
// CHECK: ovir.Convolution %{{.*}}, %{{.*}} {dilations = array<i64: 1, 1>, pads_begin = array<i64: 3, 3>, pads_end = array<i64: 3, 3>, strides = array<i64: 2, 2>} : (tensor<1x3x224x224xf16>, tensor<64x3x7x7xf16>) -> tensor<1x64x112x112xf16>
// CHECK: ovir.Convolution %{{.*}}, %{{.*}} {dilations = array<i64: 2, 3>, pads_begin = array<i64: 0, 1>, pads_end = array<i64: 2, 0>, strides = array<i64: 1, 1>} : (tensor<1x8x16x16xf16>, tensor<4x8x3x3xf16>) -> tensor<1x4x14x11xf16>
// CHECK: ovir.GroupConvolution %{{.*}}, %{{.*}} {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x144x56x56xf16>, tensor<144x1x1x3x3xf16>) -> tensor<1x144x28x28xf16>
// CHECK: ovir.MaxPool %{{.*}} {kernel = array<i64: 3, 3>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x64x112x112xf16>) -> tensor<1x64x56x56xf16>
// CHECK: ovir.AvgPool %{{.*}} {exclude_pad = true, kernel = array<i64: 7, 7>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x512x7x7xf16>) -> tensor<1x512x1x1xf16>
// GENERIC: "ovir.Convolution"(%{{.*}}, %{{.*}}) <{auto_pad = "explicit", dilations = array<i64: 1, 1>
// GENERIC: "ovir.GroupConvolution"(%{{.*}}, %{{.*}}) <{auto_pad = "explicit"
// GENERIC: "ovir.MaxPool"(%{{.*}}) <{auto_pad = "explicit", kernel = array<i64: 3, 3>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, rounding_type = "floor", strides = array<i64: 2, 2>}>
// GENERIC: "ovir.AvgPool"(%{{.*}}) <{auto_pad = "explicit", exclude_pad = true
func.func @windowed(%img: tensor<1x3x224x224xf16>, %w7: tensor<64x3x7x7xf16>,
                    %x: tensor<1x8x16x16xf16>, %w3: tensor<4x8x3x3xf16>,
                    %dw: tensor<1x144x56x56xf16>, %wd: tensor<144x1x1x3x3xf16>,
                    %p: tensor<1x64x112x112xf16>, %g: tensor<1x512x7x7xf16>) {
  %0 = ovir.Convolution %img, %w7 {dilations = array<i64: 1, 1>, pads_begin = array<i64: 3, 3>, pads_end = array<i64: 3, 3>, strides = array<i64: 2, 2>} : (tensor<1x3x224x224xf16>, tensor<64x3x7x7xf16>) -> tensor<1x64x112x112xf16>
  %1 = ovir.Convolution %x, %w3 {dilations = array<i64: 2, 3>, pads_begin = array<i64: 0, 1>, pads_end = array<i64: 2, 0>, strides = array<i64: 1, 1>} : (tensor<1x8x16x16xf16>, tensor<4x8x3x3xf16>) -> tensor<1x4x14x11xf16>
  %2 = ovir.GroupConvolution %dw, %wd {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x144x56x56xf16>, tensor<144x1x1x3x3xf16>) -> tensor<1x144x28x28xf16>
  %3 = ovir.MaxPool %p {kernel = array<i64: 3, 3>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x64x112x112xf16>) -> tensor<1x64x56x56xf16>
  %4 = ovir.AvgPool %g {exclude_pad = true, kernel = array<i64: 7, 7>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x512x7x7xf16>) -> tensor<1x512x1x1xf16>
  return
}

// CHECK-LABEL: func.func @contractions
// CHECK: ovir.MatMul %{{.*}}, %{{.*}} : (tensor<1x197x192xf16>, tensor<192x576xf16>) -> tensor<1x197x576xf16>
// CHECK: ovir.MatMul %{{.*}}, %{{.*}} {transpose_b = true} : (tensor<1x197x192xf16>, tensor<576x192xf16>) -> tensor<1x197x576xf16>
// CHECK: ovir.BatchNormInference %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {epsilon = 9.9999997473787516E-6 : f64} : (tensor<1x8x8x8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<1x8x8x8xf16>
// CHECK: ovir.MVN %{{.*}}, %{{.*}} {eps = 9.99999997E-7 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<1x197x192xf16>, tensor<1xi64>) -> tensor<1x197x192xf16>
// CHECK: ovir.ScaledDotProductAttention %{{.*}}, %{{.*}}, %{{.*}} {causal = false} : (tensor<1x3x197x64xf16>, tensor<1x3x197x64xf16>, tensor<1x3x197x32xf16>) -> tensor<1x3x197x32xf16>
// GENERIC: "ovir.MatMul"(%{{.*}}, %{{.*}}) <{transpose_a = false, transpose_b = false}>
// GENERIC: "ovir.BatchNormInference"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{epsilon = 9.9999997473787516E-6 : f64}>
// GENERIC: "ovir.MVN"(%{{.*}}, %{{.*}}) <{eps = 9.99999997E-7 : f32, eps_mode = "inside_sqrt", normalize_variance = true}>
// GENERIC: "ovir.ScaledDotProductAttention"(%{{.*}}, %{{.*}}, %{{.*}}) <{causal = false}>
func.func @contractions(%x: tensor<1x197x192xf16>, %w: tensor<192x576xf16>,
                        %wt: tensor<576x192xf16>, %b: tensor<1x8x8x8xf16>,
                        %c: tensor<8xf16>, %q: tensor<1x3x197x64xf16>,
                        %v: tensor<1x3x197x32xf16>) {
  %0 = ovir.MatMul %x, %w : (tensor<1x197x192xf16>, tensor<192x576xf16>) -> tensor<1x197x576xf16>
  %1 = ovir.MatMul %x, %wt {transpose_b = true} : (tensor<1x197x192xf16>, tensor<576x192xf16>) -> tensor<1x197x576xf16>
  %2 = ovir.BatchNormInference %b, %c, %c, %c, %c {epsilon = 9.9999997473787516E-6 : f64} : (tensor<1x8x8x8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<1x8x8x8xf16>
  %axes = ovir.Constant dense<-1> : tensor<1xi64>
  %3 = ovir.MVN %x, %axes {eps = 9.99999997E-7 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<1x197x192xf16>, tensor<1xi64>) -> tensor<1x197x192xf16>
  %4 = ovir.ScaledDotProductAttention %q, %q, %v {causal = false} : (tensor<1x3x197x64xf16>, tensor<1x3x197x64xf16>, tensor<1x3x197x32xf16>) -> tensor<1x3x197x32xf16>
  return
}

// CHECK-LABEL: func.func @data_movement
// CHECK: ovir.Reshape %{{.*}}, %{{.*}} {special_zero = false} : (tensor<1x512x1x1xf16>, tensor<2xi64>) -> tensor<1x512xf16>
// CHECK: ovir.Reshape %{{.*}}, %{{.*}} {special_zero = true} : (tensor<1x512x1x1xf16>, tensor<2xi64>) -> tensor<1x512xf16>
// CHECK: ovir.Transpose %{{.*}}, %{{.*}} : (tensor<1x8x4x2xf16>, tensor<4xi64>) -> tensor<1x4x2x8xf16>
// CHECK: ovir.Transpose %{{.*}}, %{{.*}} : (tensor<1x8x4x2xf16>, tensor<0xi64>) -> tensor<2x4x8x1xf16>
// CHECK: ovir.Concat %{{.*}}, %{{.*}} {axis = 1 : i64} : (tensor<1x4x8x8xf16>, tensor<1x6x8x8xf16>) -> tensor<1x10x8x8xf16>
// CHECK: ovir.Concat %{{.*}}, %{{.*}} {axis = -3 : i64} : (tensor<1x4x8x8xf16>, tensor<1x6x8x8xf16>) -> tensor<1x10x8x8xf16>
// CHECK: ovir.Slice %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<3x197x64xi8>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1x197x64xi8>
// CHECK: ovir.Slice %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<10x5xf16>, tensor<2xi64>, tensor<2xi64>, tensor<2xi64>) -> tensor<5x3xf16>
// CHECK: ovir.Slice %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<10x5xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1x5xf16>
// GENERIC: "ovir.Reshape"(%{{.*}}, %{{.*}}) <{special_zero = false}>
// GENERIC: "ovir.Transpose"(%{{.*}}, %{{.*}}) : (tensor<1x8x4x2xf16>, tensor<4xi64>) -> tensor<1x4x2x8xf16>
// GENERIC: "ovir.Concat"(%{{.*}}, %{{.*}}) <{axis = 1 : i64}>
// GENERIC: "ovir.Slice"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (tensor<3x197x64xi8>
func.func @data_movement(%x: tensor<1x512x1x1xf16>, %t: tensor<1x8x4x2xf16>,
                         %a: tensor<1x4x8x8xf16>, %b: tensor<1x6x8x8xf16>,
                         %s: tensor<3x197x64xi8>, %r: tensor<10x5xf16>) {
  %shape = ovir.Constant dense<[1, 512]> : tensor<2xi64>
  %0 = ovir.Reshape %x, %shape {special_zero = false} : (tensor<1x512x1x1xf16>, tensor<2xi64>) -> tensor<1x512xf16>
  %zero = ovir.Constant dense<[0, -1]> : tensor<2xi64>
  %1 = ovir.Reshape %x, %zero {special_zero = true} : (tensor<1x512x1x1xf16>, tensor<2xi64>) -> tensor<1x512xf16>
  %order = ovir.Constant dense<[0, 2, 3, 1]> : tensor<4xi64>
  %2 = ovir.Transpose %t, %order : (tensor<1x8x4x2xf16>, tensor<4xi64>) -> tensor<1x4x2x8xf16>
  %empty = ovir.Constant dense<> : tensor<0xi64>
  %3 = ovir.Transpose %t, %empty : (tensor<1x8x4x2xf16>, tensor<0xi64>) -> tensor<2x4x8x1xf16>
  %4 = ovir.Concat %a, %b {axis = 1 : i64} : (tensor<1x4x8x8xf16>, tensor<1x6x8x8xf16>) -> tensor<1x10x8x8xf16>
  %5 = ovir.Concat %a, %b {axis = -3 : i64} : (tensor<1x4x8x8xf16>, tensor<1x6x8x8xf16>) -> tensor<1x10x8x8xf16>
  %start = ovir.Constant dense<2> : tensor<1xi64>
  %stop = ovir.Constant dense<3> : tensor<1xi64>
  %step = ovir.Constant dense<1> : tensor<1xi64>
  %6 = ovir.Slice %s, %start, %stop, %step : (tensor<3x197x64xi8>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1x197x64xi8>
  // data[8:-100:-2, 100:-6:-2] on 10x5: rows 8, 6, 4, 2 and 0, columns 4, 2
  // and 0, in ONNX's slicing as in Python's.
  %rs = ovir.Constant dense<[8, 100]> : tensor<2xi64>
  %re = ovir.Constant dense<[-100, -6]> : tensor<2xi64>
  %rst = ovir.Constant dense<[-2, -2]> : tensor<2xi64>
  %7 = ovir.Slice %r, %rs, %re, %rst : (tensor<10x5xf16>, tensor<2xi64>, tensor<2xi64>, tensor<2xi64>) -> tensor<5x3xf16>
  // Where the two differ: data[-12:-13:-1], a negative step with a start
  // before the first row. ONNX and OpenVINO clamp the start to row 0, so the
  // slice is row 0; Python's is empty.
  %bs = ovir.Constant dense<-12> : tensor<1xi64>
  %be = ovir.Constant dense<-13> : tensor<1xi64>
  %bst = ovir.Constant dense<-1> : tensor<1xi64>
  %8 = ovir.Slice %r, %bs, %be, %bst : (tensor<10x5xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1x5xf16>
  return
}

// CHECK-LABEL: func.func @quantization
// CHECK: ovir.FakeQuantize %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {levels = 256 : i64} : (tensor<1x64x56x56xf16>, tensor<f16>, tensor<f16>, tensor<f16>, tensor<f16>) -> tensor<1x64x56x56xf16>
// CHECK: ovir.FakeQuantize %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {levels = 256 : i64} : (tensor<1x64x56x56xf16>, tensor<1x64x1x1xf16>, tensor<1x64x1x1xf16>, tensor<1x64x1x1xf16>, tensor<1x64x1x1xf16>) -> tensor<1x64x56x56xf16>
// GENERIC: "ovir.FakeQuantize"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{auto_broadcast = "numpy", levels = 256 : i64}>
func.func @quantization(%x: tensor<1x64x56x56xf16>, %l: tensor<f16>, %h: tensor<f16>,
                        %lc: tensor<1x64x1x1xf16>, %hc: tensor<1x64x1x1xf16>) {
  %0 = ovir.FakeQuantize %x, %l, %h, %l, %h {levels = 256 : i64} : (tensor<1x64x56x56xf16>, tensor<f16>, tensor<f16>, tensor<f16>, tensor<f16>) -> tensor<1x64x56x56xf16>
  %1 = ovir.FakeQuantize %x, %lc, %hc, %lc, %hc {levels = 256 : i64} : (tensor<1x64x56x56xf16>, tensor<1x64x1x1xf16>, tensor<1x64x1x1xf16>, tensor<1x64x1x1xf16>, tensor<1x64x1x1xf16>) -> tensor<1x64x56x56xf16>
  return
}
