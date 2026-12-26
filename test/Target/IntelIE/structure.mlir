// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The shape of the IE module the emitter writes (N2, ADR 0065): module
// @main with one net.NetworkInfo op, then the function. The DataInfo names
// are what Intel's importer reads from the OpenVINO IR the serializer
// writes for the same module: an input is named after its Parameter layer,
// an output after the layer that produces it, with the Result layer as
// friendlyName and the port's tensor names sorted. Layer names follow the
// serializer exactly, which the second RUN line checks on the XML.

// RUN: npu-translate %s --split-input-file --ovir-to-intel-ie | FileCheck %s
// RUN: npu-translate %s --split-input-file --ovir-to-ir --ir-weights=%t.bin | FileCheck %s --check-prefix=XML

// CHECK-LABEL: module @main {
// CHECK-NEXT:   net.NetworkInfo entryPoint : @main inputsInfo : {
// CHECK-NEXT:     DataInfo "data" tensorNames = ["data"] : tensor<1x4xf32> loc(fused<{name = "data", type = "Parameter"}>["data"])
// CHECK-NEXT:   } outputsInfo : {
// CHECK-NEXT:     DataInfo "data/to_f32" friendlyName = "out/result" tensorNames = ["out"] : tensor<1x4xf32> loc(fused<{name = "out/result", type = "Result"}>["out/result"])
// CHECK-NEXT:   } loc(unknown)
// CHECK-NEXT:   func.func @main(%arg0: tensor<1x4xf32> loc(fused<{name = "data", type = "Parameter"}>["data"])) -> tensor<1x4xf32> {
// CHECK-NEXT:     %0 = IE.Convert(%arg0) {dstElemType = f16} : tensor<1x4xf32> -> tensor<1x4xf16> loc(fused<{name = "data/to_f16", type = "Convert"}>["data/to_f16"])
// CHECK-NEXT:     %cst = const.Declare tensor<4xf16> = dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00]> : tensor<4xf16> loc(fused<{name = "bias", type = "Constant"}>["bias"])
// CHECK-NEXT:     %1 = IE.Add(%0, %cst) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x4xf16>, tensor<4xf16> -> tensor<1x4xf16> loc(fused<{name = "add", type = "Add"}>["add"])
// CHECK-NEXT:     %2 = IE.Convert(%1) {dstElemType = f32} : tensor<1x4xf16> -> tensor<1x4xf32> loc(fused<{name = "data/to_f32", type = "Convert"}>["data/to_f32"])
// CHECK-NEXT:     return %2 : tensor<1x4xf32> loc(fused<{name = "out", type = "Output"}>["out"])
// CHECK-NEXT:   } loc(fused<{name = "main", type = "Func"}>["main"])
// CHECK-NEXT: } loc(fused<{name = "module", type = "Module"}>["module"])
// XML: <layer id="0" name="data" type="Parameter"
// XML: <layer id="1" name="data/to_f16" type="Convert"
// XML: <layer id="2" name="bias" type="Const"
// XML: <layer id="3" name="add" type="Add"
// XML: <layer id="4" name="data/to_f32" type="Convert"
// XML: <layer id="5" name="out/result" type="Result" version="opset1" output_names="out">
func.func @main(%x: tensor<1x4xf32> {ovir.name = "data"}) -> (tensor<1x4xf32> {ovir.name = "out"}) {
  %h = ovir.Convert %x {destination_type = f16} : (tensor<1x4xf32>) -> tensor<1x4xf16> loc("data/to_f16")
  %b = ovir.Constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf16> loc("bias")
  %y = ovir.Add %h, %b : (tensor<1x4xf16>, tensor<4xf16>) -> tensor<1x4xf16> loc("add")
  %f = ovir.Convert %y {destination_type = f32} : (tensor<1x4xf16>) -> tensor<1x4xf32> loc("data/to_f32")
  return %f : tensor<1x4xf32>
}

// -----

// Names on a clash, and without a location: the serializer's suffix
// `_<id>` and `<type>_<id>`. Without ovir.name the tensors are input<i> and
// output<i>. Two results: one DataInfo each, a parenthesised result list.
// CHECK-LABEL: module @main {
// CHECK:     DataInfo "input0" tensorNames = ["input0"] : tensor<2xf16>
// CHECK:     DataInfo "input1" tensorNames = ["input1"] : tensor<2xf16>
// CHECK:   } outputsInfo : {
// CHECK-NEXT:     DataInfo "same" friendlyName = "output0/result" tensorNames = ["output0"] : tensor<2xf16>
// CHECK-NEXT:     DataInfo "same_3" friendlyName = "output1/result" tensorNames = ["output1"] : tensor<2xf16>
// CHECK:   func.func @main(%arg0: tensor<2xf16> {{.*}}, %arg1: tensor<2xf16> {{.*}}) -> (tensor<2xf16>, tensor<2xf16>) {
// CHECK-NEXT:     %0 = IE.ReLU(%arg0) : tensor<2xf16> -> tensor<2xf16> loc(fused<{name = "same", type = "Relu"}>["same"])
// CHECK-NEXT:     %1 = IE.ReLU(%arg1) : tensor<2xf16> -> tensor<2xf16> loc(fused<{name = "same_3", type = "Relu"}>["same_3"])
// CHECK-NEXT:     %2 = IE.Add(%0, %1) {{.*}} loc(fused<{name = "Add_4", type = "Add"}>["Add_4"])
// CHECK-NEXT:     return %0, %1 : tensor<2xf16>, tensor<2xf16>
// XML: <layer id="2" name="same" type="Relu"
// XML: <layer id="3" name="same_3" type="Relu"
// XML: <layer id="4" name="Add_4" type="Add"
func.func @main(%a: tensor<2xf16>, %b: tensor<2xf16>) -> (tensor<2xf16>, tensor<2xf16>) {
  %x = ovir.Relu %a : (tensor<2xf16>) -> tensor<2xf16> loc("same")
  %y = ovir.Relu %b : (tensor<2xf16>) -> tensor<2xf16> loc("same")
  %z = ovir.Add %x, %y : (tensor<2xf16>, tensor<2xf16>) -> tensor<2xf16> loc(unknown)
  return %x, %y : tensor<2xf16>, tensor<2xf16>
}

// -----

// An argument returned as it is: its port holds both tensor names, sorted,
// and the output is named after the Parameter. A value returned twice has
// both result names on its port. Names with a quote are escaped as MLIR
// escapes them.
// CHECK-LABEL: module @main {
// CHECK:     DataInfo "in" tensorNames = ["in", "z_out"] : tensor<2xf16>
// CHECK:   } outputsInfo : {
// CHECK-NEXT:     DataInfo "in" friendlyName = "z_out/result" tensorNames = ["in", "z_out"] : tensor<2xf16>
// CHECK-NEXT:     DataInfo "r\22q" friendlyName = "a/result" tensorNames = ["a", "b"] : tensor<2xf16>
// CHECK-NEXT:     DataInfo "r\22q" friendlyName = "b/result" tensorNames = ["a", "b"] : tensor<2xf16>
// CHECK:     return %arg0, %0, %0 : tensor<2xf16>, tensor<2xf16>, tensor<2xf16>
func.func @main(%x: tensor<2xf16> {ovir.name = "in"}) -> (tensor<2xf16> {ovir.name = "z_out"}, tensor<2xf16> {ovir.name = "a"}, tensor<2xf16> {ovir.name = "b"}) {
  %r = ovir.Relu %x : (tensor<2xf16>) -> tensor<2xf16> loc("r\"q")
  return %x, %r, %r : tensor<2xf16>, tensor<2xf16>, tensor<2xf16>
}

// -----

// A Reshape's target is not written; the other constants are, in program
// order, and the SSA names stay dense.
// CHECK-LABEL: module @main {
// CHECK-NOT: tensor<1xi64>
// CHECK: %cst = const.Declare tensor<2xf16> = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf16>
// CHECK: %0 = IE.Reshape(%arg0) {shape_value = [2]} : tensor<1x2xf16> -> tensor<2xf16>
// CHECK: %1 = IE.Add(%0, %cst)
func.func @main(%x: tensor<1x2xf16>) -> tensor<2xf16> {
  %s = ovir.Constant dense<[2]> : tensor<1xi64> loc("shape")
  %c = ovir.Constant dense<[1.0, 2.0]> : tensor<2xf16> loc("c")
  %r = ovir.Reshape %x, %s {special_zero = false} : (tensor<1x2xf16>, tensor<1xi64>) -> tensor<2xf16> loc("flat")
  %y = ovir.Add %r, %c : (tensor<2xf16>, tensor<2xf16>) -> tensor<2xf16> loc("add")
  return %y : tensor<2xf16>
}
