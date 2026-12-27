// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The native emitter (N3, ADR 0066) on the one layer it covers: an FP16
// convolution with an f16 constant filter and a bias add, on one tile. The
// blob is read back by npu-objdump --decode, whose field tables are the
// ones the emitter writes with, and by the native ELF reader's round trip.
// The trace lists every value the emitter set with the rule it follows.

// RUN: npu-translate %s --ovir-to-native -o %t.blob
// RUN: npu-objdump --decode %t.blob | FileCheck %s
// RUN: npu-objdump --round-trip=%t.rt.blob %t.blob | FileCheck %s --check-prefix=ROUND
// RUN: npu-translate %s --ovir-to-native-trace | FileCheck %s --check-prefix=TRACE

// The plan for 1x16x8x8 into 16 channels, 3x3, pad 1: the input at CMX
// 98304, the permuted input after it, the fused weight table and weights
// at the top of the plan, and the metadata CMX of the 5010's runtime.
// CHECK:      decode (field tables: npu_compiler 2504676 NPUReg50XX, docs/HARDWARE_NOTES.md):
// CHECK:      cmx layout:
// CHECK-NEXT:   program.metadata.cmx     -       type 0x8aaaaaac {{.*}} symbol value 0x40203c00 size 82944
// CHECK-NEXT:   buffer.CMX_NN.0          tile 0  type 0x8aaaaaad {{.*}} symbol value 0x40200000 size 1571840
// CHECK-NOT:    buffer.CMX_NN.1
// CHECK:      symbols:
// CHECK:        'entry' value 0x00000000 size 0 type 10 bind 0 section 'program.mapped_inference'
// CHECK:      relocations:
// CHECK:        rela.task.dma.0.0.symtab: task.dma.0.0+0 (descriptor 0, dma_link_address) R_VPU_64 'elfsym.task.dma.0.0'
// CHECK:        io.NetworkInput
// CHECK:        io.NetworkOutput
// CHECK:        rela.program.mapped_inference.symtab: program.mapped_inference+88 (descriptor 0, taskReferenceAddr_DMA_DDR_0) R_VPU_64 'elfsym.task.dma.0.0' + 0

// ROUND: round trip: {{[0-9]+}} ELF bytes, {{[0-9]+}} bytes after the ELF: identical

// TRACE: {{.*}}	0x{{[0-9A-F]+}}	{{.+}}

#loc_w = loc("weight")
#loc_c = loc("conv")
#loc_b = loc("conv/bias")
#loc_a = loc("conv/add_bias")
module {
  func.func @main(%arg0: tensor<1x16x8x8xf16> {ovir.name = "input"}) -> (tensor<1x16x8x8xf16> {ovir.name = "output"}) {
    %0 = ovir.Constant dense<1.250000e-01> : tensor<16x16x3x3xf16> loc(#loc_w)
    %1 = ovir.Convolution %arg0, %0 {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x3x3xf16>) -> tensor<1x16x8x8xf16> loc(#loc_c)
    %2 = ovir.Constant dense<5.000000e-01> : tensor<1x16x1x1xf16> loc(#loc_b)
    %3 = ovir.Add %1, %2 : (tensor<1x16x8x8xf16>, tensor<1x16x1x1xf16>) -> tensor<1x16x8x8xf16> loc(#loc_a)
    return %3 : tensor<1x16x8x8xf16>
  }
}
