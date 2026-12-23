// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The shape of the OpenVINO IR the serializer writes (ADR 0035): IR version
// 11, Parameters first, then the ops in program order, then one Result per
// returned value, then the edges; layer names from the ops' name locations;
// tensor names from `ovir.name` or input<i> and output<i>; constants as
// `Const` layers whose bytes go to the weights file in layer order.

// RUN: npu-translate %s --split-input-file --ovir-to-ir --ir-weights=%t.bin | FileCheck %s

// CHECK: <?xml version="1.0"?>
// CHECK-NEXT: <net name="small" version="11">
// CHECK-NEXT: <layers>
// CHECK-NEXT: <layer id="0" name="data" type="Parameter" version="opset1">
// CHECK-NEXT: <data shape="1,4" element_type="f32" />
// CHECK-NEXT: <output>
// CHECK-NEXT: <port id="0" precision="FP32" names="data">
// CHECK-NEXT: <dim>1</dim>
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </output>
// CHECK-NEXT: </layer>
// CHECK-NEXT: <layer id="1" name="data/to_f16" type="Convert" version="opset1">
// CHECK-NEXT: <data destination_type="f16" />
// CHECK-NEXT: <input>
// CHECK-NEXT: <port id="0" precision="FP32">
// CHECK-NEXT: <dim>1</dim>
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </input>
// CHECK-NEXT: <output>
// CHECK-NEXT: <port id="1" precision="FP16">
// CHECK-NEXT: <dim>1</dim>
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </output>
// CHECK-NEXT: </layer>
// CHECK-NEXT: <layer id="2" name="bias" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="f16" shape="4" offset="0" size="8" />
// CHECK-NEXT: <output>
// CHECK-NEXT: <port id="0" precision="FP16">
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </output>
// CHECK-NEXT: </layer>
// CHECK-NEXT: <layer id="3" name="add" type="Add" version="opset1">
// CHECK-NEXT: <data auto_broadcast="numpy" />
// CHECK-NEXT: <input>
// CHECK-NEXT: <port id="0" precision="FP16">
// CHECK-NEXT: <dim>1</dim>
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: <port id="1" precision="FP16">
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </input>
// CHECK-NEXT: <output>
// CHECK-NEXT: <port id="2" precision="FP16">
// CHECK-NEXT: <dim>1</dim>
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </output>
// CHECK-NEXT: </layer>
// CHECK-NEXT: <layer id="4" name="prob/to_f32" type="Convert" version="opset1">
// CHECK-NEXT: <data destination_type="f32" />
// CHECK-NEXT: <input>
// CHECK-NEXT: <port id="0" precision="FP16">
// CHECK-NEXT: <dim>1</dim>
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </input>
// CHECK-NEXT: <output>
// CHECK-NEXT: <port id="1" precision="FP32" names="prob">
// CHECK-NEXT: <dim>1</dim>
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </output>
// CHECK-NEXT: </layer>
// CHECK-NEXT: <layer id="5" name="prob/result" type="Result" version="opset1" output_names="prob">
// CHECK-NEXT: <input>
// CHECK-NEXT: <port id="0" precision="FP32">
// CHECK-NEXT: <dim>1</dim>
// CHECK-NEXT: <dim>4</dim>
// CHECK-NEXT: </port>
// CHECK-NEXT: </input>
// CHECK-NEXT: </layer>
// CHECK-NEXT: </layers>
// CHECK-NEXT: <edges>
// CHECK-NEXT: <edge from-layer="0" from-port="0" to-layer="1" to-port="0" />
// CHECK-NEXT: <edge from-layer="1" from-port="1" to-layer="3" to-port="0" />
// CHECK-NEXT: <edge from-layer="2" from-port="0" to-layer="3" to-port="1" />
// CHECK-NEXT: <edge from-layer="3" from-port="2" to-layer="4" to-port="0" />
// CHECK-NEXT: <edge from-layer="4" from-port="1" to-layer="5" to-port="0" />
// CHECK-NEXT: </edges>
// CHECK-NEXT: </net>
func.func @small(%x: tensor<1x4xf32> {ovir.name = "data"}) -> (tensor<1x4xf32> {ovir.name = "prob"}) {
  %h = ovir.Convert %x {destination_type = f16} : (tensor<1x4xf32>) -> tensor<1x4xf16> loc("data/to_f16")
  %b = ovir.Constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf16> loc("bias")
  %s = ovir.Add %h, %b : (tensor<1x4xf16>, tensor<4xf16>) -> tensor<1x4xf16> loc("add")
  %o = ovir.Convert %s {destination_type = f32} : (tensor<1x4xf16>) -> tensor<1x4xf32> loc("prob/to_f32")
  return %o : tensor<1x4xf32>
}

// -----

// Without names: input<i> and output<i> for the tensors, <Type>_<id> for a
// layer with no name location, and a repeated name made unique with _<id>.
// A rank 0 port has no dims. A value returned twice carries both names; an
// argument returned as it is carries its own name and the output's. Names
// are XML escaped.
// CHECK: <net name="names" version="11">
// CHECK: <layer id="0" name="input0" type="Parameter" version="opset1">
// CHECK-NEXT: <data shape="" element_type="f32" />
// CHECK-NEXT: <output>
// CHECK-NEXT: <port id="0" precision="FP32" names="input0" />
// CHECK: <layer id="1" name="input1" type="Parameter" version="opset1">
// CHECK-NEXT: <data shape="2" element_type="i64" />
// CHECK-NEXT: <output>
// CHECK-NEXT: <port id="0" precision="I64" names="input1,output2">
// CHECK: <layer id="2" name="Relu_2" type="Relu" version="opset1">
// CHECK: <port id="1" precision="FP32" names="output0,output1" />
// CHECK: <layer id="3" name="a&amp;b&lt;c&gt;" type="Sigmoid" version="opset1">
// CHECK: <layer id="4" name="a&amp;b&lt;c&gt;_4" type="Sigmoid" version="opset1">
// CHECK: <port id="1" precision="FP32" names="output3" />
// CHECK: <layer id="5" name="output0/result" type="Result" version="opset1" output_names="output0">
// CHECK: <layer id="6" name="output1/result" type="Result" version="opset1" output_names="output1">
// CHECK: <layer id="7" name="output2/result" type="Result" version="opset1" output_names="output2">
// CHECK: <layer id="8" name="output3/result" type="Result" version="opset1" output_names="output3">
// CHECK: <edges>
// CHECK-NEXT: <edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
// CHECK-NEXT: <edge from-layer="2" from-port="1" to-layer="3" to-port="0" />
// CHECK-NEXT: <edge from-layer="3" from-port="1" to-layer="4" to-port="0" />
// CHECK-NEXT: <edge from-layer="2" from-port="1" to-layer="5" to-port="0" />
// CHECK-NEXT: <edge from-layer="2" from-port="1" to-layer="6" to-port="0" />
// CHECK-NEXT: <edge from-layer="1" from-port="0" to-layer="7" to-port="0" />
// CHECK-NEXT: <edge from-layer="4" from-port="1" to-layer="8" to-port="0" />
// CHECK-NEXT: </edges>
func.func @names(%x: tensor<f32>, %y: tensor<2xi64>) -> (tensor<f32>, tensor<f32>, tensor<2xi64>, tensor<f32>) {
  %r = ovir.Relu %x : (tensor<f32>) -> tensor<f32>
  %a = ovir.Sigmoid %r : (tensor<f32>) -> tensor<f32> loc("a&b<c>")
  %b = ovir.Sigmoid %a : (tensor<f32>) -> tensor<f32> loc("a&b<c>")
  return %r, %r, %y, %b : tensor<f32>, tensor<f32>, tensor<2xi64>, tensor<f32>
}

// -----

// Constants: each one's bytes follow the last one's, a splat is written out
// in full, and an integer constant is written as its own element type.
// CHECK: <net name="constants" version="11">
// CHECK: <layer id="1" name="splat" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="f16" shape="2, 3" offset="0" size="12" />
// CHECK: <layer id="3" name="q" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="i8" shape="2, 3" offset="12" size="6" />
// CHECK: <layer id="4" name="u" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="u8" shape="3" offset="18" size="3" />
// CHECK: <layer id="5" name="i32" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="i32" shape="2" offset="21" size="8" />
// CHECK: <layer id="6" name="f32" type="Const" version="opset1">
// CHECK-NEXT: <data element_type="f32" shape="" offset="29" size="4" />
// CHECK-NEXT: <output>
// CHECK-NEXT: <port id="0" precision="FP32" names="output2" />
func.func @constants(%x: tensor<2x3xf16>) -> (tensor<2x3xf16>, tensor<2x3xf16>, tensor<f32>, tensor<3xui8>, tensor<2xi32>) {
  %s = ovir.Constant dense<0.5> : tensor<2x3xf16> loc("splat")
  %0 = ovir.Add %x, %s : (tensor<2x3xf16>, tensor<2x3xf16>) -> tensor<2x3xf16> loc("add")
  %q = ovir.Constant dense<[[1, 2, 3], [-1, -2, -3]]> : tensor<2x3xi8> loc("q")
  %u = ovir.Constant dense<[0, 128, 255]> : tensor<3xui8> loc("u")
  %i = ovir.Constant dense<[70000, -1]> : tensor<2xi32> loc("i32")
  %f = ovir.Constant dense<1.0> : tensor<f32> loc("f32")
  %1 = ovir.Convert %q {destination_type = f16} : (tensor<2x3xi8>) -> tensor<2x3xf16> loc("convert")
  return %0, %1, %f, %u, %i : tensor<2x3xf16>, tensor<2x3xf16>, tensor<f32>, tensor<3xui8>, tensor<2xi32>
}
