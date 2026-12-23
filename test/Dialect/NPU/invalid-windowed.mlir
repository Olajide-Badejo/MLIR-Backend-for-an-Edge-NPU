// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per verifier rule of conv2d and the pools, with the expected text.

// RUN: npu-opt %s --split-input-file --verify-diagnostics

func.func @conv_mixed_element_types(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf16>) {
  // expected-error @+1 {{'npu.conv2d' op expects its operands and result to share one element type, but input is 'f32' and filter is 'f16'}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf16>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_input_rank(%x: tensor<3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op has an operand of the wrong rank: expects the input to have rank 4, but it is 'tensor<3x8x8xf32>'}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>} : (tensor<3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_group_zero(%x: tensor<1x4x8x8xf32>, %w: tensor<4x4x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects a group count of at least 1, but group is 0}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>, group = 0 : i64} : (tensor<1x4x8x8xf32>, tensor<4x4x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_group_does_not_divide_input(%x: tensor<1x6x8x8xf32>, %w: tensor<8x1x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects the group count to divide the input channels, but group is 4 and the input has 6 channels}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>, group = 4 : i64} : (tensor<1x6x8x8xf32>, tensor<8x1x3x3xf32>) -> tensor<1x8x8x8xf32>
  return
}

// -----

func.func @conv_group_does_not_divide_output(%x: tensor<1x8x8x8xf32>, %w: tensor<6x2x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects the group count to divide the output channels, but group is 4 and the filter has 6 output channels}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>, group = 4 : i64} : (tensor<1x8x8x8xf32>, tensor<6x2x3x3xf32>) -> tensor<1x6x8x8xf32>
  return
}

// -----

func.func @conv_filter_channels(%x: tensor<1x8x8x8xf32>, %w: tensor<8x8x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects the filter's second dimension to be the input channels divided by group, 8 / 8 = 1, but it is 8}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>, group = 8 : i64} : (tensor<1x8x8x8xf32>, tensor<8x8x3x3xf32>) -> tensor<1x8x8x8xf32>
  return
}

// -----

func.func @conv_bias_length(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>, %b: tensor<3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects the bias to be rank 1 with one element per output channel, 4, but it is 'tensor<3xf32>'}}
  %0 = npu.conv2d %x, %w, %b {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_window_arity(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects a two dimensional window: 2 kernel extents, 2 strides, 2 dilations and 4 pads (top, left, bottom, right), but got 2, 2, 2 and 2}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, 1>, dilations = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_zero_stride(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects strides of at least 1, but the stride on the width axis is 0}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 0>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_zero_dilation(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects dilations of at least 1, but the dilation on the height axis is 0}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 0, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_empty_kernel(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x0x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects kernel extents of at least 1, but the kernel on the height axis is 0}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, dilations = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x0x3xf32>) -> tensor<1x4x8x6xf32>
  return
}

// -----

func.func @conv_negative_pad(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects pads of at least 0, but the pads on the width axis are -1 and 1}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 1, -1, 1, 1>, dilations = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @pool_pad_not_smaller_than_kernel(%x: tensor<1x4x8x8xf32>) {
  // expected-error @+1 {{'npu.avg_pool2d' op expects each pad to be smaller than the kernel extent, so that no window lies wholly in the padding, but on the height axis the kernel is 2 and the pads are 2 and 0}}
  %0 = npu.avg_pool2d %x {kernel = array<i64: 2, 2>, strides = array<i64: 2, 2>, pads = array<i64: 2, 0, 0, 0>} : (tensor<1x4x8x8xf32>) -> tensor<1x4x5x4xf32>
  return
}

// -----

func.func @conv_window_does_not_fit(%x: tensor<1x3x2x8xf32>, %w: tensor<4x3x5x3xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects the window to fit the padded input at least once, but on the height axis input 2 with pads 0 and 0, kernel 5, dilation 1 and stride 1 gives an output extent of -2}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 1, 1>, pads = array<i64: 0, 1, 0, 1>, dilations = array<i64: 1, 1>} : (tensor<1x3x2x8xf32>, tensor<4x3x5x3xf32>) -> tensor<1x4x1x8xf32>
  return
}

// -----

func.func @conv_wrong_result_shape(%x: tensor<1x3x224x224xf32>, %w: tensor<64x3x7x7xf32>) {
  // expected-error @+1 {{'npu.conv2d' op expects the result shape derived from the operands, [1, 64, 112, 112], but the result is 'tensor<1x64x111x111xf32>'}}
  %0 = npu.conv2d %x, %w {strides = array<i64: 2, 2>, pads = array<i64: 3, 3, 3, 3>, dilations = array<i64: 1, 1>} : (tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>) -> tensor<1x64x111x111xf32>
  return
}

// -----

func.func @max_pool_input_rank(%x: tensor<64x112x112xf32>) {
  // expected-error @+1 {{'npu.max_pool2d' op has an operand of the wrong rank: expects the input to have rank 4, but it is 'tensor<64x112x112xf32>'}}
  %0 = npu.max_pool2d %x {kernel = array<i64: 3, 3>, strides = array<i64: 2, 2>, pads = array<i64: 1, 1, 1, 1>} : (tensor<64x112x112xf32>) -> tensor<1x64x56x56xf32>
  return
}

// -----

func.func @max_pool_kernel_arity(%x: tensor<1x64x112x112xf32>) {
  // expected-error @+1 {{'npu.max_pool2d' op expects a two dimensional window: 2 kernel extents, 2 strides, 2 dilations and 4 pads (top, left, bottom, right), but got 1, 2, 2 and 4}}
  %0 = npu.max_pool2d %x {kernel = array<i64: 3>, strides = array<i64: 2, 2>, pads = array<i64: 1, 1, 1, 1>} : (tensor<1x64x112x112xf32>) -> tensor<1x64x56x56xf32>
  return
}

// -----

func.func @max_pool_changes_channels(%x: tensor<1x64x112x112xf32>) {
  // expected-error @+1 {{'npu.max_pool2d' op expects the result shape derived from the operands, [1, 64, 56, 56], but the result is 'tensor<1x32x56x56xf32>'}}
  %0 = npu.max_pool2d %x {kernel = array<i64: 3, 3>, strides = array<i64: 2, 2>, pads = array<i64: 1, 1, 1, 1>} : (tensor<1x64x112x112xf32>) -> tensor<1x32x56x56xf32>
  return
}

// -----

func.func @avg_pool_changes_element_type(%x: tensor<1x512x7x7xf32>) {
  // expected-error @+1 {{'npu.avg_pool2d' op expects its operands and result to share one element type, but input is 'f32' and result is 'f16'}}
  %0 = npu.avg_pool2d %x {kernel = array<i64: 7, 7>, strides = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>} : (tensor<1x512x7x7xf32>) -> tensor<1x512x1x1xf16>
  return
}
