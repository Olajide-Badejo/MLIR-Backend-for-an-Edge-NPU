// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// N3's one convolution asked for more than one tile goes to N4's program
// writer (ADR 0067), which splits it over height (PLAN-20): 16 output rows
// as Intel's segmented split gives them, 6, 6 and 4 on three tiles and 8
// and 8 on two. Each tile's input band is widened by the 3x3 kernel's
// halo, so the pads are the layer's only at the tensor's edges.

// RUN: npu-translate %s --ovir-to-native --native-tiles=2 -o %t.2.blob
// RUN: npu-objdump --decode %t.2.blob | FileCheck %s --check-prefix=TWO
// RUN: npu-translate %s --ovir-to-native --native-tiles=3 -o %t.3.blob
// RUN: npu-objdump --decode %t.3.blob | FileCheck %s --check-prefix=THREE
// RUN: npu-objdump --round-trip=%t.3.rt.blob %t.3.blob | FileCheck %s --check-prefix=ROUND

// TWO:        42 sections
// TWO:        compatibility: compiler=8.5;npu=5010;t=2;elf=2.0.0;mi=11.13.0
// TWO:          0      2 (704 B)          2 (448 B)
// TWO:          1      2 (704 B)          2 (448 B)
// TWO:        barriers: 8 (192 B)
// TWO:          MMI_dpu_used.MMI_dpu_used = 0x3

// THREE:      45 sections
// THREE:      compatibility: compiler=8.5;npu=5010;t=3;elf=2.0.0;mi=11.13.0
// THREE:      barriers: 11 (264 B)
// THREE:      task.dpu.invariant.0.0 #1 (offset 352): dpu_invariant
// THREE:        tensor_size0.tensor_size_y = 0x7
// THREE:        te_dim0.te_dim_y = 0x5
// THREE:      task.dpu.invariant.1.0 #1 (offset 352): dpu_invariant
// THREE:        tensor_size0.tensor_size_y = 0x8
// THREE:        te_dim0.te_dim_y = 0x5
// THREE:      task.dpu.invariant.2.0 #1 (offset 352): dpu_invariant
// THREE:        tensor_size0.tensor_size_y = 0x5
// THREE:        te_dim0.te_dim_y = 0x3
// THREE:      task.dpu.variant.0.0 #1 (offset 224): dpu_variant
// THREE:        workload_size1.pad_count_up = 0x1
// THREE-NOT:    pad_count_down
// THREE:      task.dpu.variant.1.0 #1 (offset 224): dpu_variant
// THREE-NOT:    pad_count_up
// THREE-NOT:    pad_count_down
// THREE:      task.dpu.variant.2.0 #1 (offset 224): dpu_variant
// THREE-NOT:    pad_count_up
// THREE:        workload_size1.pad_count_down = 0x1
// THREE:        MMI_dpu_used.MMI_dpu_used = 0x7

// ROUND: round trip: {{[0-9]+}} ELF bytes, {{[0-9]+}} bytes after the ELF: identical

func.func @main(%x: tensor<1x16x16x16xf16>) -> tensor<1x32x16x16xf16> {
  %w = ovir.Constant dense<0.0625> : tensor<32x16x3x3xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x16x16x16xf16>, tensor<32x16x3x3xf16>) -> tensor<1x32x16x16xf16>
  %b = ovir.Constant dense<0.5> : tensor<1x32x1x1xf16>
  %1 = ovir.Add %0, %b : (tensor<1x32x16x16xf16>, tensor<1x32x1x1xf16>) -> tensor<1x32x16x16xf16>
  return %1 : tensor<1x32x16x16xf16>
}
