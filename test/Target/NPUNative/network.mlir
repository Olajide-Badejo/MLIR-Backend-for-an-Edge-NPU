// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// N4's program writer (ADR 0067) on a residual block of the shape of the
// suite's resnet_block: an f32 input converted to f16, a 3x3 convolution
// with a bias and a ReLU, a 3x3 convolution with a bias and a channel
// scale, the residual add of the input with a ReLU, and an f32 output. On
// one tile and on three, split over height (PLAN-20). The blobs are read
// back by npu-objdump --decode and by the native ELF reader's round trip,
// and the trace lists every value with the rule it follows.

// RUN: npu-translate %s --ovir-to-native --native-tiles=1 -o %t.1.blob
// RUN: npu-objdump --decode %t.1.blob | FileCheck %s --check-prefixes=COMMON,ONE
// RUN: npu-objdump --round-trip=%t.1.rt.blob %t.1.blob | FileCheck %s --check-prefix=ROUND
// RUN: npu-translate %s --ovir-to-native --native-tiles=3 -o %t.3.blob
// RUN: npu-objdump --decode %t.3.blob | FileCheck %s --check-prefixes=COMMON,THREE
// RUN: npu-objdump --decode %t.3.blob | FileCheck %s --check-prefix=IDU
// RUN: npu-objdump --round-trip=%t.3.rt.blob %t.3.blob | FileCheck %s --check-prefix=ROUND
// RUN: npu-translate %s --ovir-to-native-trace --native-tiles=3 | FileCheck %s --check-prefix=TRACE

// One tile: the 36 sections of the one-tile reference, four DPU tasks (the
// NCE permute, two convolutions, the elementwise add) and eight barriers
// (start, converted, the tile's input, one per DPU task, final).
// ONE:        36 sections
// ONE:        compatibility: compiler=8.5;npu=5010;t=1;elf=2.0.0;mi=11.13.0
// ONE:          0      4 (1408 B)         4 (896 B)
// ONE:        barriers: 8 (192 B)
// ONE-NOT:    buffer.CMX_NN.1

// Three tiles: a section of DPU tasks and of CMX per tile, the barriers of
// every tile (2 + 1 + 3 * 5 = 18).
// THREE:      44 sections
// THREE:      compatibility: compiler=8.5;npu=5010;t=3;elf=2.0.0;mi=11.13.0
// THREE:        0      4 (1408 B)         4 (896 B)
// THREE:        1      4 (1408 B)         4 (896 B)
// THREE:        2      4 (1408 B)         4 (896 B)
// THREE:      barriers: 18 (432 B)
// THREE:      buffer.CMX_NN.2          tile 2

// Per tile: the permute (permutation 2), the first convolution, the
// second (NCHW, permutation 5, super-dense), then the add writing FP32
// with no FP16 conversion, a field of zero the decode does not print
// (PLAN-15).
// COMMON:     task.dpu.invariant.0.0 #0 (offset 0): dpu_invariant
// COMMON:       odu_cfg.permutation = 0x2
// COMMON:     task.dpu.invariant.0.0 #2 (offset 704): dpu_invariant
// COMMON:       odu_cfg.mode = 0x1
// COMMON:       odu_cfg.permutation = 0x5
// COMMON:     task.dpu.invariant.0.0 #3 (offset 1056): dpu_invariant
// COMMON:       odu_cfg.dtype = 0x5
// The input's conversion from FP32 by a DMA (PLAN-16).
// COMMON:       dma_cfg_fields.dma_cfg_fields_conversion_cfg = 0x3
// The mapped inference: the DPUs used, one bit per tile, the stacks per
// tile, and the final barrier.
// ONE:          MMI_final_barrier.MMI_final_barrier = 0x7
// ONE:          MMI_dpu_used.MMI_dpu_used = 0x1
// THREE:        MiNNRTCfg_stack_5.MiNNRTCfg_stack_5 = 0x40003800
// THREE:        MMI_final_barrier.MMI_final_barrier = 0x11
// THREE:        MMI_dpu_used.MMI_dpu_used = 0x7

// The IDU workload is the input a variant reads (D-0113): tile 1's band of
// output rows 2 and 3 uses no pad, so its second convolution reads four
// rows for its two (te_end_y 1) and its first six for its four (te_end_y
// 3). N4-C lost the device on a blob that wrote the output's rows.
// IDU:        task.dpu.variant.1.0 #1 (offset 224): dpu_variant
// IDU-NEXT:     invar_ptr.invar_ptr
// IDU-NEXT:     invar_ptr.var_tag
// IDU-NEXT:     workload_size0.workload_size_x = 0x8
// IDU-NEXT:     workload_size0.workload_size_y = 0x6
// IDU:          te_end0.te_end_y = 0x3
// IDU:        task.dpu.variant.1.0 #2 (offset 448): dpu_variant
// IDU-NEXT:     invar_ptr.invar_ptr
// IDU-NEXT:     invar_ptr.var_tag
// IDU-NEXT:     workload_size0.workload_size_x = 0x8
// IDU-NEXT:     workload_size0.workload_size_y = 0x4
// IDU:          te_end0.te_end_y = 0x1

// ROUND: round trip: {{[0-9]+}} ELF bytes, {{[0-9]+}} bytes after the ELF: identical

// TRACE:      task.dpu.invariant.0.0[0]
// TRACE:      workload_size1.pad_count_up{{.*}}PLAN-20
// TRACE:      odu_cfg.dtype{{.*}}0x5{{.*}}PLAN-15
// TRACE:      task.dpu.variant.1.0[1] workload_size0.workload_size_y{{.*}}0x6{{.*}}D-0113

func.func @main(%arg0: tensor<1x8x8x8xf32> {ovir.name = "input"}) -> (tensor<1x8x8x8xf32> {ovir.name = "output"}) {
  %0 = ovir.Convert %arg0 {destination_type = f16} : (tensor<1x8x8x8xf32>) -> tensor<1x8x8x8xf16>
  %w1 = ovir.Constant dense<0.125> : tensor<8x8x3x3xf16>
  %c1 = ovir.Convolution %0, %w1 {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x8x8x8xf16>, tensor<8x8x3x3xf16>) -> tensor<1x8x8x8xf16>
  %b1 = ovir.Constant dense<0.5> : tensor<1x8x1x1xf16>
  %a1 = ovir.Add %c1, %b1 : (tensor<1x8x8x8xf16>, tensor<1x8x1x1xf16>) -> tensor<1x8x8x8xf16>
  %r1 = ovir.Relu %a1 : (tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  %w2 = ovir.Constant dense<-0.125> : tensor<8x8x3x3xf16>
  %c2 = ovir.Convolution %r1, %w2 {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x8x8x8xf16>, tensor<8x8x3x3xf16>) -> tensor<1x8x8x8xf16>
  %b2 = ovir.Constant dense<0.25> : tensor<1x8x1x1xf16>
  %a2 = ovir.Add %c2, %b2 : (tensor<1x8x8x8xf16>, tensor<1x8x1x1xf16>) -> tensor<1x8x8x8xf16>
  %s2 = ovir.Constant dense<2.0> : tensor<1x8x1x1xf16>
  %m2 = ovir.Multiply %a2, %s2 : (tensor<1x8x8x8xf16>, tensor<1x8x1x1xf16>) -> tensor<1x8x8x8xf16>
  %sum = ovir.Add %0, %m2 : (tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  %r = ovir.Relu %sum : (tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  %out = ovir.Convert %r {destination_type = f32} : (tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf32>
  return %out : tensor<1x8x8x8xf32>
}
